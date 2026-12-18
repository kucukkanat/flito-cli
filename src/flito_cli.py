"""
flito: one picture in, one 3D model (.glb) out.

A thin, headless wrapper around the image-to-3D pipeline of Apple's ml-flito demo
(https://github.com/apple-aiml-research/ml-flito). Run it through ./flito, which sets up the environment;
this file only needs the standard library until it starts the model, so `--help` works before setup.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time

__version__ = "0.1.0"

QUALITIES = {
    # name: (released checkpoint, what it is)
    "fast": ("flito_1step", "FLiTo 1-step: quickest"),
    "default": ("flito_4step_dmdinit", "FLiTo 4-step: the balance"),
    "best": ("flito_teacher_fm", "LiTo teacher, 25 steps: best, and much slower"),
}

# ---------------------------------------------------------------------------------------------------------------
# Terminal output
# ---------------------------------------------------------------------------------------------------------------

_tty = sys.stderr.isatty() and not os.environ.get("NO_COLOR")
PINK, DIM, BOLD, RED, GREEN, OFF = (
    ("\033[38;5;205m", "\033[2m", "\033[1m", "\033[31m", "\033[32m", "\033[0m") if _tty else ("",) * 6
)


class Out:
    def __init__(self, quiet: bool, as_json: bool):
        self.quiet = quiet or as_json
        self.t0 = time.time()
        self._line_open = False

    def step(self, msg: str) -> None:
        if not self.quiet:
            self._close()
            print(f"{PINK}◆{OFF} {msg}", file=sys.stderr, flush=True)

    def status(self, msg: str) -> None:
        """A line that the next one replaces, on a terminal."""
        if self.quiet:
            return
        if _tty:
            print(f"\r\033[K  {DIM}{msg}{OFF}", end="", file=sys.stderr, flush=True)
            self._line_open = True
        else:
            print(f"  {msg}", file=sys.stderr, flush=True)

    def done(self, msg: str) -> None:
        if not self.quiet:
            self._close()
            print(f"  {GREEN}✓{OFF} {msg}", file=sys.stderr, flush=True)

    def _close(self) -> None:
        if self._line_open:
            print("\r\033[K", end="", file=sys.stderr, flush=True)
            self._line_open = False


def fail(msg: str, hint: str | None = None, code: int = 1) -> "NoReturn":  # noqa: F821
    print(f"{RED}✖ {msg}{OFF}", file=sys.stderr)
    if hint:
        print(f"  {DIM}{hint}{OFF}", file=sys.stderr)
    sys.exit(code)


@contextlib.contextmanager
def hushed(verbose: bool):
    """Silence the demo's own prints (they are written for its web server) unless --verbose."""
    if verbose:
        yield
        return
    buf_out, buf_err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            yield
    except BaseException:
        sys.stderr.write(buf_out.getvalue()[-4000:])
        sys.stderr.write(buf_err.getvalue()[-4000:])
        raise


# ---------------------------------------------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------------------------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="flito",
        description="Turn one picture of an object or character into a 3D model (.glb), on an Apple-silicon Mac or on "
                    "Linux (or Windows through WSL2) with an NVIDIA GPU.",
        epilog=(
            "examples:\n"
            "  ./flito chick.jpg                     # → chick.glb next to the image\n"
            "  ./flito chick.jpg -o out/chick.glb  # choose where it goes\n"
            "  ./flito chick.jpg --fast --splat      # quicker, and also write chick.spz\n"
            "  ./flito chick.jpg --json              # machine-readable result on stdout\n"
            "  ./flito pics/*.png -o models/         # a batch: the models load once for all of them\n"
            "\n"
            "other commands:\n"
            "  ./flito setup       install everything now (the first run does this anyway)\n"
            "  ./flito doctor      check this machine and the install\n"
            "  ./flito uninstall   remove everything flito downloaded\n"
            "\n"
            "Best input: one object, whole and centred, on a plain background, seen from the front."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("images", nargs="+", metavar="IMAGE",
                   help="input picture(s) (PNG, JPEG, WebP...). A transparent PNG skips background removal. "
                        "Several pictures run as one batch: the models load once")
    p.add_argument("-o", "--output", metavar="PATH",
                   help="output .glb path (default: next to the image); with several pictures, a folder")
    q = p.add_mutually_exclusive_group()
    q.add_argument("--fast", dest="quality", action="store_const", const="fast", help="1-step model: quicker")
    q.add_argument("--best", dest="quality", action="store_const", const="best", help="25-step teacher: best, slow")
    q.add_argument("--quality", choices=list(QUALITIES), help="fast | default | best")
    p.add_argument("--splat", action="store_true", help="also write the Gaussian splat as .spz next to the .glb")
    p.add_argument("--faces", type=int, default=200_000, metavar="N",
                   help="simplify the mesh to about N triangles (default 200000; 0 keeps all, about a million)")
    p.add_argument("--smooth", type=int, default=10, metavar="N",
                   help="Taubin smoothing iterations (default 10; 0 turns it off)")
    p.add_argument("--texture", type=int, default=2048, metavar="SIZE",
                   help="colour texture size in pixels (default 2048; 0 stores colours on the vertices instead)")
    p.add_argument("--tries", type=int, default=None, metavar="N",
                   help="generate N times and keep the most consistent one (default 3, or 1 with --best; "
                        "each try is ~30 s, ~10 min with --best)")
    p.add_argument("--no-normal-map", action="store_true", help="don't bake the fine surface relief into a normal map")
    p.add_argument("--center", action="store_true",
                   help="centre the object in the frame instead of keeping the photo's centre (for an object far off-centre)")
    p.add_argument("--no-photo", action="store_true",
                   help="colour the texture from the model alone, without painting the picture onto the front")
    p.add_argument("--raw", action="store_true", help="the decoder's mesh as is: same as --faces 0 --smooth 0 --texture 0")
    p.add_argument("--no-color-mesh", action="store_true", help="geometry only, no vertex colours (a bit faster)")
    p.add_argument("--cells", choices=["finetuned", "original"], default=None,
                   help="mesh cells: the fine-tuned voxel decoder's (default) or the tokenizer's own")
    p.add_argument("--keep-background", action="store_true", help="don't remove the background")
    p.add_argument("--json", action="store_true", help="print the result as JSON on stdout")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress output")
    p.add_argument("-v", "--verbose", action="store_true", help="show the model's own logs")
    p.add_argument("-f", "--force", action="store_true", help="overwrite an existing output file")
    p.add_argument("--skip-memory-check", action="store_true",
                   help="start even when little memory is free (the safety stop during the run stays on)")
    p.add_argument("-V", "--version", action="version", version=f"flito {__version__}")
    p.add_argument("--_stage", choices=["generate", "mesh"], help=argparse.SUPPRESS)
    p.add_argument("--_work", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    args.quality = args.quality or "default"
    if args.texture and not 256 <= args.texture <= 8192:
        p.error("--texture: give a size from 256 to 8192, or 0 for vertex colours")
    if args.no_color_mesh:
        args.texture = 0
    args.tries_default = args.tries is None  # only the default may stop early (see AGREE_DISTANCE)
    if args.tries is None:
        args.tries = 1 if args.quality == "best" else 3
    if not 1 <= args.tries <= 8:
        p.error("--tries: give 1 to 8")
    if args.raw:
        args.faces, args.smooth, args.texture = 0, 0, 0
    return args


# ---------------------------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------
# Memory safety
#
# On Apple silicon the GPU's memory is locked in RAM: macOS can't swap it out. If PyTorch and MLX together hold
# too much of it, macOS can't even run its own watchdog and the Mac kernel-panics and reboots. So flito caps both
# libraries, checks free memory before it starts, and watches it while it runs, stopping itself cleanly first.
# On Linux the GPU has its own memory, but the mesh stage loads the whole checkpoint into RAM, and under WSL2 the
# RAM is a slice of the Windows machine's: the same checks watch it there.
# ---------------------------------------------------------------------------------------------------------------

STOP_BELOW_PERCENT = int(os.environ.get("FLITO_STOP_BELOW_PERCENT", 10))  # macOS's "memory free" level to stop at
LOWEST_FREE = {"percent": None}
STAGE = {"name": "starting"}
LOWEST_BY_STEP: dict[str, int] = {}
MIN_FREE_GB_TO_START = 7.0
#: Resolution of the input crop kept for painting the texture (the model itself sees 518 x 518).
PHOTO_PX = 1536
#: The model's own input sizes: 518 px for the FLiTo models, 1036 for the 1B flow-matching one. The prepare stage
#: makes both, since it runs before the model is loaded.
COND_PX = (518, 1036)
#: With the default three tries, stop after two when they are this close in 3D (symmetric chamfer distance between
#: their shapes, in model units: the model spans about 2). The third try could then only be kept if it matched the
#: picture better by more than pick_try's 0.02 margin, which no measured run came near: within a run the tries'
#: picture scores differ by 0.005-0.013. Measured pairs: 0.04-0.07 on a chick or a chest, 0.08-0.22 on a dragon or
#: a spellbook, where all three still run.
AGREE_DISTANCE = 0.06


def _sysctl_int(name: str) -> int | None:
    import ctypes
    import ctypes.util

    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    for ctype in (ctypes.c_uint64, ctypes.c_uint32):
        value = ctype(0)
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0) == 0:
            return int(value.value)
    return None


def _meminfo_kb(name: str) -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(name + ":"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def total_memory_bytes() -> int:
    if sys.platform == "darwin":
        return _sysctl_int("hw.memsize") or 16 * 2**30
    kb = _meminfo_kb("MemTotal")
    return kb * 1024 if kb else 16 * 2**30


def free_memory_percent() -> int | None:
    """How much memory is free, 0-100: macOS's own estimate (what Activity Monitor's memory pressure is based on), or
    Linux's MemAvailable (what can be had without swapping)."""
    if sys.platform == "darwin":
        return _sysctl_int("kern.memorystatus_level")
    total, available = _meminfo_kb("MemTotal"), _meminfo_kb("MemAvailable")
    if not total or available is None:
        return None
    return int(100 * available / total)


def check_memory_before_start(skip: bool) -> None:
    level = free_memory_percent()
    if level is None or skip:
        return
    free_gb = total_memory_bytes() * level / 100 / 2**30
    if free_gb < MIN_FREE_GB_TO_START:
        fail(f"Only about {free_gb:.0f} GB of memory is free; flito needs about {MIN_FREE_GB_TO_START:.0f} GB.",
             "Close other apps (browsers above all) and try again, or pass --skip-memory-check.")


def start_memory_guard() -> None:
    """A thread that ends the run before memory runs out, rather than let macOS freeze."""
    import threading

    def watch() -> None:
        while True:
            level = free_memory_percent()
            if level is not None and (LOWEST_FREE["percent"] is None or level < LOWEST_FREE["percent"]):
                LOWEST_FREE["percent"] = level
            if level is not None and level < LOWEST_BY_STEP.get(STAGE["name"], 101):
                LOWEST_BY_STEP[STAGE["name"]] = level
            if level is not None and level <= STOP_BELOW_PERCENT:
                sys.__stderr__.write(
                    f"\n{RED}✖ Stopped: memory nearly full ({level}% free, during {STAGE['name']}). "
                    f"Stopping before the {'Mac' if sys.platform == 'darwin' else 'machine'} freezes.{OFF}\n"
                    f"  {DIM}Close other apps, or try --fast.{OFF}\n")
                sys.__stderr__.flush()
                os._exit(75)
            time.sleep(0.25)

    threading.Thread(target=watch, name="flito-memory-guard", daemon=True).start()


def limit_mlx_memory() -> None:
    """MLX keeps freed buffers in a cache that can grow to gigabytes; keep it small, and cap what MLX may hold."""
    try:
        import mlx.core as mx
    except ImportError:
        return
    total = total_memory_bytes()
    mx.set_cache_limit(512 * 2**20)
    if os.environ.get("FLITO_MLX_LIMIT", "1") != "0":
        mx.set_memory_limit(int(total * 0.55))


def release_memory() -> None:
    """Hand cached GPU buffers back between stages."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:  # noqa: BLE001
        pass


def gpu_memory_gb() -> tuple[float, float]:
    """(held by the driver, in use by tensors), in GB, for the debugging output."""
    import torch

    if torch.cuda.is_available():
        return torch.cuda.memory_reserved() / 2**30, torch.cuda.memory_allocated() / 2**30
    return torch.mps.driver_allocated_memory() / 2**30, torch.mps.current_allocated_memory() / 2**30


def offload_unused_denoisers(slot) -> None:
    """On a Mac, sampling runs on MLX, from a half-precision MLX copy of the denoiser that is built from one set of the
    PyTorch weights on first use: the averaged (EMA) weights, or for some modes the live ones. The PyTorch model keeps
    both sets in full precision: free the set that is never used ("meta" holds no data) and keep the other on the CPU
    only until the MLX copy is built."""
    if getattr(slot.device, "type", None) != "mps":
        return
    model = getattr(slot.model, "_orig_mod", slot.model)
    mode = slot.default_inference_mode
    if mode == "meanflow_noema":
        use_ema = False
    elif mode == "flow_matching":
        use_ema = (slot.sampling_recipe or {}).get("use_ema")
        use_ema = True if use_ema is None else bool(use_ema)
    else:
        use_ema = True
    needed, unused = ("velocity_estimator_ema", "velocity_estimator") if use_ema else \
        ("velocity_estimator", "velocity_estimator_ema")
    if getattr(model, unused, None) is not None:
        getattr(model, unused).to("meta")
    if getattr(model, needed, None) is not None:
        getattr(model, needed).to("cpu")
    release_memory()

    # Once MLX has built its copy, the PyTorch one isn't read again in this process: free it too.
    build = getattr(model, "_get_or_build_mlx_model", None)
    if build is not None:
        def build_then_free(*a, **kw):
            mlx_model = build(*a, **kw)
            source = getattr(model, needed, None)
            if source is not None:
                source.to("meta")
            release_memory()
            return mlx_model

        model._get_or_build_mlx_model = build_then_free


def resolve_jobs(args: argparse.Namespace) -> list[dict]:
    """One job per picture: where it comes from and where its .glb (and .spz) go."""
    images = [os.path.abspath(os.path.expanduser(i)) for i in args.images]
    for given, path in zip(args.images, images):
        if not os.path.isfile(path):
            fail(f"No such file: {given}")
    several = len(images) > 1
    folder = None
    if args.output and several:
        folder = os.path.abspath(os.path.expanduser(args.output))
        if folder.lower().endswith(".glb"):
            fail("With several pictures, -o takes a folder", f"got {args.output}")
    jobs = []
    for path in images:
        stem = os.path.splitext(os.path.basename(path))[0]
        if folder:
            glb = os.path.join(folder, stem + ".glb")
        elif args.output:
            glb = os.path.abspath(os.path.expanduser(args.output))
        else:
            glb = os.path.splitext(path)[0] + ".glb"
        if not glb.lower().endswith(".glb"):
            fail("The output must end in .glb", f"got {args.output}")
        jobs.append(dict(image=path, name=os.path.basename(path), glb=glb,
                         spz=os.path.splitext(glb)[0] + ".spz" if args.splat else None))
    seen = {}
    for job in jobs:
        if job["glb"] in seen:
            fail(f"{seen[job['glb']]} and {job['name']} would both be written to {shorten(job['glb'])}",
                 "rename one, or give -o a folder")
        seen[job["glb"]] = job["name"]
    return jobs


def load_jobs(args: argparse.Namespace) -> list[dict]:
    with open(os.path.join(args._work, "jobs.json")) as f:
        return json.load(f)


def run(args: argparse.Namespace) -> dict:
    """The orchestrator. It never imports PyTorch. Two child processes do the work, one after the other:

    - generate: loads the model, cuts every picture out (then frees the background remover), generates each one.
    - mesh: starts after generate has exited, so it begins with all of the GPU's memory back (a process's GPU memory
      is only really returned to macOS when it exits). It builds every mesh, frees the GPU, then cleans and
      textures them.

    With several pictures each process loads its models once for all of them."""
    import subprocess

    out = Out(args.quiet, args.json)
    jobs = resolve_jobs(args)
    for job in jobs:
        if os.path.exists(job["glb"]) and not args.force:
            fail(f"{shorten(job['glb'])} already exists", "pass -f to overwrite, or -o to pick another name")
    for job in jobs:
        os.makedirs(os.path.dirname(job["glb"]), exist_ok=True)
    mlflito = os.environ.get("FLITO_MLFLITO_DIR")
    if not mlflito or not os.path.isdir(mlflito):
        fail("Run flito through ./flito, which sets up its environment.")
    check_memory_before_start(args.skip_memory_check)
    if len(jobs) > 1 and not out.quiet:
        print(f"{PINK}◆{OFF} {BOLD}{len(jobs)} pictures{OFF}: the models load once for all of them", file=sys.stderr)

    work = tempfile.mkdtemp(prefix="flito-")
    try:
        for k, job in enumerate(jobs):
            job["work"] = os.path.join(work, str(k))
            os.makedirs(job["work"])
        with open(os.path.join(work, "jobs.json"), "w") as f:
            json.dump(jobs, f)

        def stage(name):
            return [sys.executable, "-u", os.path.abspath(__file__), *sys.argv[1:], "--_stage", name, "--_work", work]

        code = subprocess.call(stage("generate"))
        if code == 0:
            code = subprocess.call(stage("mesh"))
        if code != 0:
            done = [j for j in jobs if os.path.exists(os.path.join(j["work"], "mesh.json"))]
            if done and not out.quiet:
                print(f"  {DIM}finished before the error: {', '.join(shorten(j['glb']) for j in done)}{OFF}",
                      file=sys.stderr)
            sys.exit(code)
        states = []
        for job in jobs:
            state = {}
            for name in ("prepare", "generate", "mesh"):
                with open(os.path.join(job["work"], f"{name}.json")) as f:
                    state[name] = json.load(f)
            states.append(state)
        with open(os.path.join(work, "batch.json")) as f:
            shared = json.load(f)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    total = time.time() - out.t0
    models = []
    for job, state in zip(jobs, states):
        lowest = [s["lowest_free_memory_percent"] for s in state.values()
                  if s.get("lowest_free_memory_percent") is not None]
        models.append({
            "image": job["image"],
            "glb": job["glb"],
            "spz": job["spz"],
            "quality": args.quality,
            "model": QUALITIES[args.quality][0],
            "faces": state["mesh"]["faces"],
            "glb_bytes": os.path.getsize(job["glb"]),
            "seconds": {k: round(v, 1) for k, v in {**state["prepare"]["seconds"], **state["generate"]["seconds"],
                                                    **state["mesh"]["seconds"]}.items()},
            "lowest_free_memory_percent": min(lowest) if lowest else None,
            "lowest_free_memory_percent_by_stage": {k: v.get("lowest_free_memory_percent") for k, v in state.items()},
            "bake": state["mesh"].get("bake") or {},
            "generation": state["generate"].get("tries") or {},
        })
    shared_seconds = {k: round(v, 1) for k, v in {**shared, "total": total}.items()}
    if len(models) == 1:
        result = models[0]
        result["seconds"] = {**shared_seconds, **result["seconds"], "total": round(total, 1)}
    else:
        result = {"models": models, "seconds": shared_seconds}
    if not args.quiet and not args.json:
        print(file=sys.stderr)
        for m in models:
            print(f"{PINK}◆{OFF} {BOLD}{shorten(m['glb'])}{OFF}  {DIM}{m['glb_bytes'] / 1e6:.1f} MB{OFF}",
                  file=sys.stderr)
            if m["spz"]:
                print(f"  {DIM}+ {shorten(m['spz'])}{OFF}", file=sys.stderr)
        per = f", {total / len(models):.0f}s per picture" if len(models) > 1 else ""
        if sys.platform == "darwin":
            how = f"open -a Preview {shorten(models[0]['glb'])}   (or drop it on gltf-viewer.donmccurdy.com)"
        else:
            how = "drop it on gltf-viewer.donmccurdy.com, or open it in Blender"
        print(f"  {DIM}{total:.0f}s in all{per}. Open one: {how}{OFF}", file=sys.stderr)
    return result


def import_demo(args: argparse.Namespace):
    """Import the FLiTo demo (in a stage's process), pointed at the stage's work folder."""
    mlflito = os.environ["FLITO_MLFLITO_DIR"]
    os.chdir(mlflito)  # the demo keeps checkpoints under ./artifacts/checkpoints
    sys.path.insert(0, os.path.join(mlflito, "demos", "flito"))
    sys.argv = ["flito"]
    with hushed(args.verbose):
        import fastapi_flito_demo as demo

        limit_mlx_memory()
    return demo


def use_job_dirs(demo, job: dict) -> None:
    """Point the demo's result and asset folders at one picture's work folder."""
    demo.RESULTS_DIR = os.path.join(job["work"], "results")
    demo.ASSETS_DIR = os.path.join(job["work"], "assets")
    os.makedirs(demo.RESULTS_DIR, exist_ok=True)
    os.makedirs(demo.ASSETS_DIR, exist_ok=True)


def load_slot(args: argparse.Namespace, demo, device):
    import model_menu

    with hushed(args.verbose):
        return demo.load_model_slot(
            model_id="a",
            checkpoint_url=model_menu.resolve_checkpoint(QUALITIES[args.quality][0]),
            device=device,
            gs_decoder_backend_arg="auto",
            dino_backend_arg="auto",
            download_dir_root=os.path.abspath(os.path.join("artifacts", "checkpoints")),
            multi_sampler=None,
            name=None,
        )


def chunked_sparse_convs() -> None:
    """The mesh decoder's sparse convolutions, when Metal FlexGEMM isn't installed, run in PyTorch over every active
    voxel at once: at the final 256^3 grid that is millions of rows, and each of the 27 kernel offsets makes several
    full-size temporaries, about 13 GB in all. The same sums, a block of output rows at a time, need a few hundred MB."""
    import torch
    from lito.models import sparse_mesh_head

    def conv(feats, coords, weight, bias):
        co, k = weight.shape[0], weight.shape[1]
        r = k // 2
        c = coords.long()
        span = int(c[:, 1:].max()) + 2 * r + 2
        shift = c[:, 1:] + r + 1

        def key(b, xyz):
            return ((b * span + xyz[:, 0]) * span + xyz[:, 1]) * span + xyz[:, 2]

        keys = key(c[:, 0], shift)
        order = torch.argsort(keys)
        sorted_keys = keys[order]
        del keys
        n = len(feats)
        out = torch.zeros(n, co, dtype=feats.dtype, device=feats.device)
        rows = max(4096, (64 * 2**20) // (4 * max(co, feats.shape[1])))  # ~64 MB per temporary
        offsets = [torch.tensor([kx - r, ky - r, kz - r], device=c.device)
                   for kx in range(k) for ky in range(k) for kz in range(k)]
        for i in range(0, n, rows):
            j = min(n, i + rows)
            b_i, s_i = c[i:j, 0], shift[i:j]
            acc = torch.zeros(j - i, co, dtype=feats.dtype, device=feats.device)
            for idx, off in enumerate(offsets):
                kx, ky, kz = idx // (k * k), (idx // k) % k, idx % k
                query = key(b_i, s_i + off)
                pos = torch.clamp(torch.searchsorted(sorted_keys, query), max=n - 1)
                found = sorted_keys[pos] == query
                acc[found] += feats[order[pos[found]]] @ weight[:, kx, ky, kz, :].t()
            out[i:j] = acc
        return out if bias is None else out + bias

    sparse_mesh_head.submanifold_conv3d_reference = conv


def chunked_attention() -> None:
    """In the mesh decoder, ~15k occupied cells attend to all of the shape tokens at once; on a Mac's GPU PyTorch
    materializes that whole attention matrix (over 10 GB). Each query row's attention is independent of the others,
    so the same attention, a block of query rows at a time, gives the same result in a few hundred MB."""
    import math

    import torch

    original = torch.nn.functional.scaled_dot_product_attention
    budget = 256 * 2**20  # bytes of attention weights (as float32) per block

    def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
        rows, keys = query.shape[-2], key.shape[-2]
        heads = math.prod(query.shape[:-2])
        block = max(1, budget // (4 * keys * max(1, heads)))
        if is_causal or rows <= block:
            return original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                            scale=scale, **kwargs)
        outs = []
        for i in range(0, rows, block):
            mask = attn_mask
            if mask is not None and mask.dim() >= 2 and mask.shape[-2] != 1:
                mask = mask[..., i:i + block, :]
            outs.append(original(query[..., i:i + block, :], key, value, attn_mask=mask, dropout_p=dropout_p,
                                 scale=scale, **kwargs))
        return torch.cat(outs, dim=-2)

    torch.nn.functional.scaled_dot_product_attention = sdpa


def write_state(work: str, stage: str, **state) -> None:
    with open(os.path.join(work, f"{stage}.json"), "w") as f:
        json.dump({**state, "lowest_free_memory_percent": LOWEST_FREE["percent"],
                   "lowest_free_memory_percent_by_step": LOWEST_BY_STEP}, f)


def prepare_pictures(args: argparse.Namespace, demo, jobs: list[dict]) -> None:
    """Cut every picture out (background removal) and save the crops the later stages need, then free the
    background remover. It runs after the model has loaded: run alongside the load (in its own process) the two
    slowed each other down so much that it saved nothing (measured: load 35 s -> 57-67 s, cut-out 22 s -> 29-37 s)."""
    import numpy as np
    from PIL import Image

    for job in jobs:
        t = time.time()
        try:
            pil = Image.open(job["image"])
            pil.load()
        except Exception as e:  # noqa: BLE001
            fail(f"Can't read {job['name']} as an image ({e})")
        has_alpha = pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info)
        if pil.mode not in ("RGB", "RGBA"):
            pil = pil.convert("RGBA" if has_alpha else "RGB")
        remove_bg = not args.keep_background and not (pil.mode == "RGBA" and np.asarray(pil)[..., 3].min() < 250)
        with hushed(args.verbose):
            by_px = demo.preprocess_image_at(pil, img_resolutions=[*COND_PX, PHOTO_PX], crop=True,
                                             remove_bg=remove_bg, keep_optical_axis=not args.center)
        for px in COND_PX:  # what the model sees, exactly as preprocess made it
            np.save(os.path.join(job["work"], f"cond{px}.npy"), by_px[px]["rgba"].numpy())
        # the same crop at a higher resolution, to paint the texture from (see flito_texture.photo_layer)
        np.save(os.path.join(job["work"], "photo.npy"),
                (by_px[PHOTO_PX]["rgba"].numpy() * 255).round().astype(np.uint8))
        write_state(job["work"], "prepare", seconds={"prepare": time.time() - t}, removed_background=remove_bg)
    demo._rembg_session = None  # the background remover holds GPU memory the generator needs
    release_memory()


def stage_generate(args: argparse.Namespace) -> None:
    out = Out(args.quiet, args.json)
    jobs = load_jobs(args)
    several = len(jobs) > 1
    ckpt_desc = QUALITIES[args.quality][1]
    shared: dict[str, float] = {}
    start_memory_guard()

    # ---- load -----------------------------------------------------------------------------------------------
    STAGE["name"] = "loading the model"
    out.step(f"Loading {BOLD}{ckpt_desc}{OFF}")
    out.status("starting PyTorch and MLX (the first run also downloads the weights, a few GB)")
    t = time.time()
    demo = import_demo(args)
    import numpy as np
    import torch

    device = demo._auto_device()
    if device.type == "cpu":
        fail("No GPU found: PyTorch sees neither an Apple GPU (MPS) nor an NVIDIA one (CUDA).",
             "flito needs an Apple-silicon Mac, or an NVIDIA GPU on Linux or WSL2. ./flito doctor checks the machine.")
    slot = load_slot(args, demo, device)
    demo.model_slots["a"] = slot
    offload_unused_denoisers(slot)
    shared["load"] = time.time() - t
    out.done(f"model ready in {shared['load']:.0f}s")

    # ---- cut the pictures out ------------------------------------------------------------------------------
    STAGE["name"] = "preparing the picture"
    out.step("Preparing the picture" + ("s" if several else ""))
    out.status("removing the background")
    t = time.time()
    prepare_pictures(args, demo, jobs)
    shared["prepare"] = time.time() - t
    prepared = []
    for job in jobs:
        with open(os.path.join(job["work"], "prepare.json")) as f:
            prepared.append(json.load(f))
    cut = sum(p["removed_background"] for p in prepared)
    what = (f"{len(jobs)} pictures ready ({cut} cut out)" if several else
            "background removed" if cut else "picture ready (its own transparency)")
    out.done(f"{what} in {shared['prepare']:.0f}s")
    if slot.cond_px not in COND_PX:
        fail(f"This model takes {slot.cond_px} px pictures, which flito doesn't prepare.")

    # ---- generate, picture by picture --------------------------------------------------------------------------
    import flito_view
    from lito.models.sdf_mesh import gaussian_colours

    captured: dict = {}
    decode = demo.decode_gaussians

    def decode_and_keep(**kw):
        gs = decode(**kw)
        captured["gs"] = gs
        return gs

    demo.decode_gaussians = decode_and_keep
    steps = f"{slot.default_sampling_steps} step{'s' if slot.default_sampling_steps != 1 else ''}"
    for n, job in enumerate(jobs):
        STAGE["name"] = "generating"
        use_job_dirs(demo, job)
        tag = f"[{n + 1}/{len(jobs)}] {job['name']}: " if several else ""
        out.step(f"{tag}Generating 3D ({steps}" + (f", best of {args.tries})" if args.tries > 1 else ")"))
        t = time.time()
        cond = np.load(os.path.join(job["work"], f"cond{slot.cond_px}.npy"))
        cond_rgba = torch.from_numpy(cond)
        tries, shapes, results = [], [], []
        best, agreement = None, None
        for attempt in range(args.tries):
            captured.clear()
            result_id, spz_tmp = generate_once(args, demo, slot, cond_rgba, job["spz"], out, attempt)
            if args.tries == 1:
                best = (result_id, spz_tmp, 0)
                break
            out.status(f"try {attempt + 1}/{args.tries}: comparing with the picture…")
            gs = gaussian_colours(captured["gs"])
            tries.append(flito_view.score_gaussians(gs, cond))
            shapes.append(flito_view.sample_shape(gs))
            results.append((result_id, spz_tmp))
            if os.environ.get("FLITO_KEEP_TRIES"):  # debugging: keep every try's tokens
                torch.save(demo.stored_result(result_id), os.path.join(job["work"], f"try{attempt + 1}.pt"))
            captured.clear()
            release_memory()
            if os.environ.get("FLITO_PROFILE_MEMORY"):
                driver_gb, alloc_gb = gpu_memory_gb()
                line = f"[try {attempt + 1}] free {free_memory_percent()}%  torch driver {driver_gb:.1f} GB  alloc {alloc_gb:.1f} GB"
                try:
                    import mlx.core as mx

                    line += (f"  mlx active {mx.get_active_memory() / 2**30:.1f} GB "
                             f"cache {mx.get_cache_memory() / 2**30:.1f} GB")
                except ImportError:
                    pass
                sys.__stderr__.write(f"{line}  lowest so far {LOWEST_FREE['percent']}%\n")
            if attempt == 1 and args.tries_default and args.tries > 2:
                agreement = flito_view.shape_distance(shapes[0], shapes[1])
                if agreement < AGREE_DISTANCE and not os.environ.get("FLITO_NO_EARLY_STOP"):
                    break
        consensus = []
        if args.tries > 1:
            kept, consensus = flito_view.pick_try(tries, shapes)
            best = (*results[kept], kept)
        result_id, spz_tmp = best[0], best[1]
        if job["spz"] and spz_tmp:
            shutil.copyfile(spz_tmp, job["spz"])
        torch.save(demo.stored_result(result_id), os.path.join(job["work"], "tokens.pt"))
        with demo.mesh_tokens["lock"]:  # the demo keeps up to 32 generations' tokens; this picture's are saved
            demo.mesh_tokens["results"].clear()
        release_memory()
        seconds = time.time() - t
        ran = len(results) if args.tries > 1 else 1
        early = args.tries > 1 and ran < args.tries
        picked = (f", kept try {best[2] + 1} of {ran}" + (" (the first two agreed)" if early else "")
                  if args.tries > 1 else "")
        out.done(f"3D generated in {seconds:.0f}s{picked}")
        write_state(job["work"], "generate", seconds={"generate": seconds},
                    tries=dict(scores=tries, distance_to_others=consensus, kept=best[2] + 1, ran=ran,
                               first_two_distance=None if agreement is None else round(float(agreement), 4),
                               stopped_early=early) if args.tries > 1 else {})
    demo.decode_gaussians = decode
    with open(os.path.join(args._work, "batch.json"), "w") as f:
        json.dump(shared, f)


def generate_once(args, demo, slot, cond_rgba, spz_path, out, attempt: int):
    """One generation; returns its result id and the path of its .spz (or None)."""
    from contextlib import redirect_stderr

    result_id, spz_tmp = None, None
    labels = {"sampling": "sampling shape tokens", "decoding": "decoding Gaussians", "saving": "saving splat"}
    with hushed(args.verbose):
        for u in demo.generate_3d_with_progress(
            slot=slot,
            sampling_steps=slot.default_sampling_steps,
            cfg_scale=slot.default_cfg_scale,
            cond_rgba=cond_rgba,
            compress_spz=bool(spz_path),
            inference_mode=slot.default_inference_mode,
            ode_sampling_method=slot.default_ode_sampling_method,
        ):
            kind = u.get("type")
            if kind == "progress" and u.get("progress") == 0 and u.get("step") in labels:
                with redirect_stderr(sys.__stderr__):
                    out.status((f"try {attempt + 1}/{args.tries}: " if args.tries > 1 else "") + labels[u["step"]] + "…")
            elif kind == "error":
                fail(f"Generation failed: {u.get('message')}", memory_hint(u.get("message", "")))
            elif kind == "complete":
                result_id = u["result_id"]
                if spz_path and u.get("has_spz"):
                    spz_tmp = os.path.join(demo.ASSETS_DIR, u["spz_filename"])
            if kind == "ply_ready":
                break  # the PLY is written; nothing else comes
    if result_id is None:
        fail("Generation ended without a result (run with -v to see the model's logs).")
    return result_id, spz_tmp


def stage_mesh(args: argparse.Namespace) -> None:
    out = Out(args.quiet, args.json)
    jobs = load_jobs(args)
    several = len(jobs) > 1
    start_memory_guard()

    STAGE["name"] = "loading the mesh decoder"
    out.step("Building the mesh" + ("es" if several else ""))
    out.status("loading the tokenizer and mesh decoder")
    t = time.time()
    demo = import_demo(args)
    import torch

    gpu = demo._auto_device()
    if gpu.type == "mps":
        # Workarounds for the Mac's GPU, where PyTorch has no fused attention or sparse-convolution kernels. On CUDA
        # the demo uses flash attention and spconv, which don't build the huge temporaries these avoid.
        chunked_sparse_convs()
        chunked_attention()

        # PyTorch keeps freed GPU blocks cached for reuse, and they still count against macOS: hand them back
        # whenever more than 1.5 GB sits idle.
        def trim_cache(module, inputs, output):
            if torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() > 1.5 * 2**30:
                torch.mps.empty_cache()

        torch.nn.modules.module.register_module_forward_hook(trim_cache)
    if os.environ.get("FLITO_PROFILE_MEMORY"):
        last = {"gb": 0.0}

        def hook(module, inputs, output):
            gb, alloc_gb = gpu_memory_gb()
            if abs(gb - last["gb"]) > 0.25:
                sys.__stderr__.write(f"[mem] {type(module).__name__:28s} driver {gb:5.1f} GB  "
                                     f"alloc {alloc_gb:5.1f} GB  "
                                     f"free {free_memory_percent()}%\n")
                last["gb"] = gb

        torch.nn.modules.module.register_module_forward_hook(hook)

        def pre(module, inputs):
            shapes = [tuple(x.shape) for x in inputs if hasattr(x, "shape")][:3]
            if type(module).__name__ not in ("Linear", "LayerNorm", "SiLU", "GELU", "Dropout", "Identity", "RMSNorm"):
                sys.__stderr__.write(f"[pre] {type(module).__name__:28s} {shapes} free {free_memory_percent()}%\n")

        torch.nn.modules.module.register_module_forward_pre_hook(pre)
    # The checkpoint holds the whole generator; the mesh only needs its tokenizer. Load it all on the CPU, drop the
    # rest (to "meta", which holds no data), and put only the tokenizer on the GPU.
    slot = load_slot(args, demo, torch.device("cpu"))
    model = getattr(slot.model, "_orig_mod", slot.model)
    st_model = slot.st_model
    for name, child in model.named_children():
        if child is not st_model:
            child.to("meta")
    st_model.to(gpu)
    slot.device = gpu
    slot.gs_decoder_backend = demo._resolve_gs_decoder_backend("auto", gpu)
    demo.model_slots["a"] = slot
    release_memory()
    with hushed(args.verbose):
        demo.setup_sdf_mesh(
            argparse.Namespace(
                sdf_mesh="auto",
                voxel_decoder_checkpoint_url=demo.FINETUNED_VOXEL_DECODER_URL,
                sdf_mesh_conv_backend="auto",
                sdf_mesh_flexicubes_device=None,
            )
        )
    mesh_load = time.time() - t
    out.done(f"mesh decoder ready in {mesh_load:.0f}s")
    if args.verbose:
        driver_gb, alloc_gb = gpu_memory_gb()
        sys.stderr.write(f"{DIM}GPU before the mesh: PyTorch {alloc_gb:.1f} GB "
                         f"(driver {driver_gb:.1f} GB), "
                         f"free {free_memory_percent()}%{OFF}\n")

    # ---- every mesh, on the GPU ----------------------------------------------------------------------------
    built = []
    for n, job in enumerate(jobs):
        use_job_dirs(demo, job)
        tag = f"[{n + 1}/{len(jobs)}] {job['name']}: " if several else ""
        timings: dict[str, float] = {"mesh_load": mesh_load} if n == 0 else {}
        t = time.time()
        tokens = torch.load(os.path.join(job["work"], "tokens.pt"), map_location="cpu")
        result_id = f"flito{n}"
        with demo.mesh_tokens["lock"]:
            demo.mesh_tokens["results"][result_id] = tokens
        stats = {}
        raw_glb = None
        with hushed(args.verbose):
            for u in demo.decode_sdf_mesh_with_progress(
                result_id=result_id, model_id="a", cells=args.cells,
                colour="none" if args.no_color_mesh else "gaussians"
            ):
                kind = u.get("type")
                if kind == "progress" and u.get("progress") == 0:
                    STAGE["name"] = f"mesh: {u.get('step', 'decoding')}"
                    if args.verbose:
                        sys.__stderr__.write(f"{DIM}[{STAGE['name']}] free {free_memory_percent()}%, "
                                             f"lowest so far {LOWEST_FREE['percent']}%{OFF}\n")
                    with contextlib.redirect_stderr(sys.__stderr__):
                        out.status(f"{tag}{u.get('step', 'decoding')}…")
                elif kind == "error":
                    fail(f"Mesh failed: {u.get('message')}", memory_hint(u.get("message", "")))
                elif kind == "complete":
                    raw_glb = os.path.join(demo.ASSETS_DIR, u["glb_filename"])
                    stats = u.get("stats", {})
        if not stats or raw_glb is None:
            fail("The mesh step ended without a file (run with -v to see the model's logs).")
        decoder = demo.sdf.get("decoder")
        if args.texture:
            import numpy as np

            cached = getattr(decoder, "_cache", None) or []
            gaussians = cached[-1][1].get("gaussians") if cached else None
            if gaussians is None:
                fail("No Gaussian colours to bake a texture from.", "pass --texture 0 to keep vertex colours")
            np.savez(os.path.join(job["work"], "gaussians.npz"), **gaussians)
            del gaussians, cached
        if decoder is not None and hasattr(decoder, "_cache"):
            decoder._cache = []  # this picture's mesh and Gaussians are saved; don't carry them into the next
        with demo.mesh_tokens["lock"]:
            demo.mesh_tokens["results"].clear()
        del tokens
        release_memory()
        timings["mesh"] = time.time() - t
        out.done(f"{tag}mesh built in {timings['mesh']:.0f}s ({stats.get('num_faces', 0):,} faces)")
        built.append((job, raw_glb, stats.get("num_faces"), timings))

    # ---- clean up and texture each one, on the CPU, with the GPU's memory handed back -----------------------
    demo.model_slots.clear()
    del slot, model, st_model
    release_memory()
    for n, (job, raw_glb, faces, timings) in enumerate(built):
        tag = f"[{n + 1}/{len(jobs)}] {job['name']}: " if several else ""
        bake_stats: dict = {}
        if args.texture or args.smooth or (args.faces and (faces or 0) > args.faces):
            STAGE["name"] = "cleaning up the mesh"
            out.step(f"{tag}Cleaning up the mesh")
            out.status(f"smoothing ({args.smooth} iterations) and simplifying to ~{args.faces:,} faces"
                       + (f", baking a {args.texture}x{args.texture} texture" if args.texture else ""))
            t = time.time()
            gaussians = None
            if args.texture:
                import numpy as np

                with np.load(os.path.join(job["work"], "gaussians.npz")) as z:
                    gaussians = {k: z[k] for k in z.files}
            faces = clean_mesh(raw_glb, job["glb"], smooth=args.smooth, target_faces=args.faces,
                               texture=args.texture, gaussians=gaussians,
                               photo=None if args.no_photo else os.path.join(job["work"], "photo.npy"),
                               stats=bake_stats, normal_map=not args.no_normal_map)
            del gaussians
            timings["cleanup"] = time.time() - t
            out.done(f"{faces:,} faces in {timings['cleanup']:.0f}s")
        else:
            shutil.copyfile(raw_glb, job["glb"])
        face_front(job["glb"])
        write_state(job["work"], "mesh", seconds=timings, faces=faces, bake=bake_stats)


def read_glb(path: str):
    """Positions, triangles and vertex colours of the one mesh in a GLB the LiTo decoder wrote."""
    import struct

    import numpy as np

    data = open(path, "rb").read()
    json_len = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + json_len])
    bin_start = 20 + json_len + 8
    dtypes = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    widths = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}

    def accessor(i):
        a = gltf["accessors"][i]
        view = gltf["bufferViews"][a["bufferView"]]
        dt, n = np.dtype(dtypes[a["componentType"]]), widths[a["type"]]
        start = bin_start + view.get("byteOffset", 0) + a.get("byteOffset", 0)
        arr = np.frombuffer(data, dt, a["count"] * n, start)
        arr = arr.reshape(a["count"], n) if n > 1 else arr
        return arr / np.iinfo(dt).max if a.get("normalized") and dt != np.float32 else arr

    prim = gltf["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    colours = accessor(attrs["COLOR_0"])[:, :3] if "COLOR_0" in attrs else None
    return accessor(attrs["POSITION"]), accessor(prim["indices"]).reshape(-1, 3), colours


def remove_hidden_parts(mesh, views: int = 48, px: int = 256) -> int:
    """Drop the disconnected pieces of the mesh that no view from outside can see: crumbs sealed inside the model
    by the decoder. They are invisible, but take triangles and texture space. Visible pieces stay, however small
    (a dragon's claws are separate pieces). Returns how many triangles went."""
    import numpy as np
    import open3d as o3d

    labels, _, _ = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    if labels.max() == 0:
        return 0
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    v = np.asarray(mesh.vertices)
    centre = (v.min(axis=0) + v.max(axis=0)) / 2
    radius = float(np.linalg.norm(v - centre, axis=1).max()) * 1.05
    # directions spread evenly over the sphere (Fibonacci)
    i = np.arange(views) + 0.5
    z = 1 - 2 * i / views
    phi = np.pi * (1 + 5 ** 0.5) * i
    dirs = np.stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z], axis=1)
    grid = np.linspace(-radius, radius, px)
    gx, gy = np.meshgrid(grid, grid)
    seen = np.zeros(labels.max() + 1, bool)
    for d in dirs:
        a = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        origins = centre + gx[..., None] * a + gy[..., None] * b + 2 * radius * d
        rays = np.concatenate([origins.reshape(-1, 3), np.broadcast_to(-d, (px * px, 3))], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["primitive_ids"].numpy()
        seen[labels[hit[hit != scene.INVALID_ID]]] = True
    hidden = ~seen[labels]
    if hidden.any():
        mesh.remove_triangles_by_mask(hidden)
        mesh.remove_unreferenced_vertices()
    return int(hidden.sum())


def remove_floaters(mesh, min_gap: float = 0.10, max_share: float = 0.10) -> int:
    """Drop pieces that float well away from the model: more than `min_gap` of the model's size (bounding-box
    diagonal) from the largest piece, and under `max_share` of its surface. A second copy of a beak hovering beside
    a head, a stray crumb. Pieces that belong sit close: a dragon's wings and claws are within 6%.
    Returns how many triangles went."""
    import numpy as np
    from scipy.spatial import cKDTree

    labels, _, areas = mesh.cluster_connected_triangles()
    labels, areas = np.asarray(labels), np.asarray(areas)
    if len(areas) < 2:
        return 0
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    size = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    main = int(np.argmax(areas))
    tree = cKDTree(v[np.unique(f[labels == main])])
    drop = np.zeros(len(areas), bool)
    for c in np.where(areas < max_share * areas.sum())[0]:
        if c != main and tree.query(v[np.unique(f[labels == c])])[0].min() > min_gap * size:
            drop[c] = True
    gone = drop[labels]
    if gone.any():
        mesh.remove_triangles_by_mask(gone)
        mesh.remove_unreferenced_vertices()
    return int(gone.sum())


def input_camera(mesh, alpha, size: int = 256):
    """Fit the input picture's camera to the mesh (flito_view.fit_camera), on a 20k-triangle copy at 256 px."""
    import cv2
    import numpy as np
    import flito_view

    small = mesh.simplify_quadric_decimation(target_number_of_triangles=20000) if len(mesh.triangles) > 20000 else mesh
    v, f = np.asarray(small.vertices), np.asarray(small.triangles)
    target = cv2.resize(alpha.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) > 0.5
    return flito_view.fit_camera(lambda cam: np.isfinite(flito_view.zbuffer(v, f, cam)[0]), target,
                                 float(np.linalg.norm(v, axis=1).max()))


def clean_mesh(src: str, dst: str, smooth: int, target_faces: int, texture: int = 0, gaussians=None,
               photo: str | None = None, stats: dict | None = None, normal_map: bool = False) -> int:
    """
    Lightly smooth, then simplify, and write a GLB with vertex colours, normals and a matte material.
    Taubin smoothing keeps the volume (plain Laplacian shrinks it). It runs before the simplification: on a
    simplified mesh it can produce non-finite vertices.
    """
    import numpy as np
    import open3d as o3d
    import trimesh

    v, f, c = read_glb(src)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v.astype(np.float64)),
                                  o3d.utility.Vector3iVector(f.astype(np.int32)))
    if c is not None:
        m.vertex_colors = o3d.utility.Vector3dVector(np.asarray(c, np.float64))
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    t = time.time()
    hidden = remove_hidden_parts(m)
    floating = remove_floaters(m)
    if stats is not None:
        stats.update(hidden_triangles_removed=hidden, floating_triangles_removed=floating,
                     part_check_seconds=round(time.time() - t, 1))
    detail = None
    if texture and normal_map and gaussians is not None:
        d = o3d.geometry.TriangleMesh(m)
        d.compute_vertex_normals()
        detail = (np.asarray(d.vertices).copy(), np.asarray(d.triangles).copy(), np.asarray(d.vertex_normals).copy())
    if smooth:
        m = m.filter_smooth_taubin(number_of_iterations=smooth)
    if target_faces and len(m.triangles) > target_faces:
        m = m.simplify_quadric_decimation(target_number_of_triangles=target_faces)
    bad = ~np.isfinite(np.asarray(m.vertices)).all(axis=1)
    if bad.any():
        m.remove_vertices_by_mask(bad)
    m.remove_degenerate_triangles()
    m.remove_unreferenced_vertices()
    m.compute_vertex_normals()
    if texture and gaussians is not None:
        import flito_texture

        vertices, triangles = np.asarray(m.vertices), np.asarray(m.triangles)
        rgba, camera = None, None
        if photo and os.path.exists(photo):
            rgba = np.load(photo).astype(np.float32) / 255
            camera, fit = input_camera(m, rgba[..., 3])
            if stats is not None:
                stats.update(camera=camera.as_dict(), camera_fit_iou=round(fit, 4))
            if fit < 0.85:  # the model doesn't match the picture's outline well enough to paint from it
                rgba, camera = None, None
        v2, f2, n2, uv, image, nmap, tangents = flito_texture.bake(
            vertices, triangles, np.asarray(m.vertex_normals), gaussians, size=texture, photo=rgba, camera=camera,
            stats=stats, detail=detail)
        flito_texture.write_textured_glb(dst, v2, f2, n2, uv, image, normal_map=nmap, tangents=tangents)
        return len(f2)
    mesh = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.triangles),
                           vertex_normals=np.asarray(m.vertex_normals), process=False)
    if m.has_vertex_colors():
        rgb = (np.nan_to_num(np.asarray(m.vertex_colors)) * 255).clip(0, 255).astype(np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.c_[rgb, np.full(len(rgb), 255, np.uint8)])
    mesh.export(dst)
    set_matte_material(dst)
    return len(mesh.faces)


def face_front(path: str) -> None:
    """Stand the model up the glTF way: +Y up, front facing +Z. LiTo's frame is +Z up with the input picture's
    camera on +X, so without this every viewer showed the model lying on its back. The turn (x->z, y->x, z->y) is
    written into the vertex data itself (positions, normals, tangents), not into a node, so viewers that ignore node
    transforms show it upright too. Marks the file so a second call does nothing."""
    import struct

    import numpy as np

    with open(path, "rb") as f:
        data = f.read()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    json_len, json_type = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + json_len])
    bin_at = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", data, bin_at)
    binary = bytearray(data[bin_at + 8:bin_at + 8 + bin_len])
    extras = doc.setdefault("asset", {}).setdefault("extras", {})
    if extras.get("flito_y_up"):
        return
    nodes = doc.get("nodes", [])
    for k, n in enumerate(nodes):  # an earlier flito turned the model with a wrapper node: unwrap it, then bake
        if n.get("name") == "flito_front":
            for sc in doc["scenes"]:
                sc["nodes"] = [c for j in sc["nodes"] for c in (n["children"] if j == k else [j])]
            del nodes[k]
            for m in nodes:
                if "children" in m:
                    m["children"] = [c - (c > k) for c in m["children"]]
            for sc in doc["scenes"]:
                sc["nodes"] = [c - (c > k) for c in sc["nodes"]]
            break
    perm = [1, 2, 0]  # new (x, y, z) = old (y, z, x)
    done = set()
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            for name in ("POSITION", "NORMAL", "TANGENT"):
                i = prim["attributes"].get(name)
                if i is None or i in done:
                    continue
                done.add(i)
                acc = doc["accessors"][i]
                if acc["componentType"] != 5126 or acc.get("sparse"):
                    raise ValueError(f"{path}: {name} is not plain float32")
                width = 4 if acc["type"] == "VEC4" else 3
                view = doc["bufferViews"][acc["bufferView"]]
                start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
                stride = view.get("byteStride", width * 4) // 4
                count = acc["count"]
                arr = np.frombuffer(binary, np.float32, count=(count - 1) * stride + width, offset=start).copy()
                rows = np.lib.stride_tricks.as_strided(arr, (count, width), (stride * 4, 4))
                rows[:, :3] = rows[:, :3][:, perm]
                binary[start:start + arr.nbytes] = arr.tobytes()
                if "min" in acc:
                    acc["min"] = [acc["min"][k] for k in perm] + acc["min"][3:]
                    acc["max"] = [acc["max"][k] for k in perm] + acc["max"][3:]
    extras["flito_y_up"] = True
    chunk = json.dumps(doc, separators=(",", ":")).encode()
    chunk += b" " * (-len(chunk) % 4)
    rest = struct.pack("<II", bin_len, bin_type) + bytes(binary) + data[bin_at + 8 + bin_len:]
    out = struct.pack("<III", magic, version, 12 + 8 + len(chunk) + len(rest)) + \
        struct.pack("<II", len(chunk), json_type) + chunk + rest
    with open(path, "wb") as f:
        f.write(out)


def set_matte_material(path: str) -> None:
    """Give every primitive the decoder's own material: matte (metallic 0, roughness 0.8), double-sided, white base
    so the vertex colours show as they are. trimesh writes vertex colours with no material, and glTF's default
    material is fully metallic, which renders the model dark and over-saturated."""
    import struct

    with open(path, "rb") as f:
        data = f.read()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    json_len, json_type = struct.unpack_from("<II", data, 12)
    doc = json.loads(data[20:20 + json_len])
    rest = data[20 + json_len:]
    doc["materials"] = [{
        "name": "vertex_colour",
        "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0,
                                 "roughnessFactor": 0.8},
        "doubleSided": True,
    }]
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            prim["material"] = 0
    chunk = json.dumps(doc, separators=(",", ":")).encode()
    chunk += b" " * (-len(chunk) % 4)
    out = struct.pack("<III", magic, version, 12 + 8 + len(chunk) + len(rest)) + \
        struct.pack("<II", len(chunk), json_type) + chunk + rest
    with open(path, "wb") as f:
        f.write(out)


def memory_hint(message: str) -> str | None:
    if "out of memory" in message.lower():
        if "cuda" in message.lower():
            return "The GPU ran out of memory: close other programs using it, or try --fast."
        return "Close other apps, or try --fast. 16 GB is the practical minimum."
    return None


def shorten(path: str) -> str:
    rel = os.path.relpath(path, os.environ.get("FLITO_CALLER_CWD", os.getcwd()))
    return rel if not rel.startswith("../..") else path.replace(os.path.expanduser("~"), "~")


def main() -> None:
    args = parse_args(sys.argv[1:])
    try:
        if args._stage == "generate":
            stage_generate(args)
            return
        if args._stage == "mesh":
            stage_mesh(args)
            return
        result = run(args)
    except KeyboardInterrupt:
        fail("Stopped.", code=130)
    except MemoryError:
        fail("Out of memory.", "Close other apps, or try --fast.")
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            if args.verbose:
                sys.stderr.write(f"{DIM}{e}{OFF}\n")
            fail("The GPU ran out of memory.", memory_hint(str(e)))
        raise
    if args.json:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
