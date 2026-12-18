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
        description="Turn one picture of an object or character into a 3D model (.glb), on an Apple-silicon Mac.",
        epilog=(
            "examples:\n"
            "  ./flito chick.jpg                     # → chick.glb next to the image\n"
            "  ./flito chick.jpg -o out/chick.glb  # choose where it goes\n"
            "  ./flito chick.jpg --fast --splat      # quicker, and also write chick.spz\n"
            "  ./flito chick.jpg --json              # machine-readable result on stdout\n"
            "\n"
            "other commands:\n"
            "  ./flito setup       install everything now (the first run does this anyway)\n"
            "  ./flito doctor      check this Mac and the install\n"
            "  ./flito uninstall   remove everything flito downloaded\n"
            "\n"
            "Best input: one object, whole and centred, on a plain background, seen from the front."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("image", help="input picture (PNG, JPEG, WebP...). A transparent PNG skips background removal.")
    p.add_argument("-o", "--output", metavar="PATH", help="output .glb path (default: next to the image)")
    q = p.add_mutually_exclusive_group()
    q.add_argument("--fast", dest="quality", action="store_const", const="fast", help="1-step model: quicker")
    q.add_argument("--best", dest="quality", action="store_const", const="best", help="25-step teacher: best, slow")
    q.add_argument("--quality", choices=list(QUALITIES), help="fast | default | best")
    p.add_argument("--splat", action="store_true", help="also write the Gaussian splat as .spz next to the .glb")
    p.add_argument("--faces", type=int, default=200_000, metavar="N",
                   help="simplify the mesh to about N triangles (default 200000; 0 keeps all, often 1-2 million)")
    p.add_argument("--smooth", type=int, default=50, metavar="N",
                   help="Taubin smoothing iterations against the decoder's stair-steps (default 50; 0 turns it off)")
    p.add_argument("--raw", action="store_true", help="the decoder's mesh as is: same as --faces 0 --smooth 0")
    p.add_argument("--no-color-mesh", action="store_true", help="geometry only, no vertex colours (a bit faster)")
    p.add_argument("--cells", choices=["finetuned", "original"], default=None,
                   help="mesh cells: the fine-tuned voxel decoder's (default) or the tokenizer's own")
    p.add_argument("--keep-background", action="store_true", help="don't remove the background")
    p.add_argument("--json", action="store_true", help="print the result as JSON on stdout")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress output")
    p.add_argument("-v", "--verbose", action="store_true", help="show the model's own logs")
    p.add_argument("-f", "--force", action="store_true", help="overwrite an existing output file")
    p.add_argument("-V", "--version", action="version", version=f"flito {__version__}")
    args = p.parse_args(argv)
    args.quality = args.quality or "default"
    if args.raw:
        args.faces, args.smooth = 0, 0
    return args


# ---------------------------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------------------------


def run(args: argparse.Namespace) -> dict:
    out = Out(args.quiet, args.json)

    image_path = os.path.abspath(os.path.expanduser(args.image))
    if not os.path.isfile(image_path):
        fail(f"No such file: {args.image}")
    glb_path = os.path.abspath(
        os.path.expanduser(args.output) if args.output else os.path.splitext(image_path)[0] + ".glb"
    )
    if not glb_path.lower().endswith(".glb"):
        fail("The output must end in .glb", f"got {args.output}")
    if os.path.exists(glb_path) and not args.force:
        fail(f"{os.path.relpath(glb_path)} already exists", "pass -f to overwrite, or -o to pick another name")
    spz_path = os.path.splitext(glb_path)[0] + ".spz" if args.splat else None
    os.makedirs(os.path.dirname(glb_path), exist_ok=True)

    mlflito = os.environ.get("FLITO_MLFLITO_DIR")
    if not mlflito or not os.path.isdir(mlflito):
        fail("Run flito through ./flito, which sets up its environment.")

    ckpt_name, ckpt_desc = QUALITIES[args.quality]
    timings: dict[str, float] = {}

    # ---- load -----------------------------------------------------------------------------------------------
    out.step(f"Loading {BOLD}{ckpt_desc}{OFF}")
    out.status("starting PyTorch and MLX (the first run also downloads the weights, a few GB)")
    t = time.time()
    work = tempfile.mkdtemp(prefix="flito-")
    os.chdir(mlflito)  # the demo keeps checkpoints under ./artifacts/checkpoints
    sys.path.insert(0, os.path.join(mlflito, "demos", "flito"))
    sys.argv = ["flito"]
    with hushed(args.verbose):
        import numpy as np
        import torch
        from PIL import Image

        import fastapi_flito_demo as demo
        import model_menu

        demo.RESULTS_DIR = os.path.join(work, "results")
        demo.ASSETS_DIR = os.path.join(work, "assets")
        os.makedirs(demo.RESULTS_DIR, exist_ok=True)
        os.makedirs(demo.ASSETS_DIR, exist_ok=True)

        device = demo._auto_device()
        if device.type == "cpu":
            fail("No Apple GPU found (PyTorch MPS is unavailable).", "flito needs an Apple-silicon Mac.")
        slot = demo.load_model_slot(
            model_id="a",
            checkpoint_url=model_menu.resolve_checkpoint(ckpt_name),
            device=device,
            gs_decoder_backend_arg="auto",
            dino_backend_arg="auto",
            download_dir_root=os.path.abspath(os.path.join("artifacts", "checkpoints")),
            multi_sampler=None,
            name=None,
        )
        demo.model_slots["a"] = slot
        demo.setup_sdf_mesh(
            argparse.Namespace(
                sdf_mesh="auto",
                voxel_decoder_checkpoint_url=demo.FINETUNED_VOXEL_DECODER_URL,
                sdf_mesh_conv_backend="auto",
                sdf_mesh_flexicubes_device=None,
            )
        )
    timings["load"] = time.time() - t
    out.done(f"model ready in {timings['load']:.0f}s")

    # ---- preprocess -----------------------------------------------------------------------------------------
    out.step("Preparing the picture")
    t = time.time()
    try:
        pil = Image.open(image_path)
        pil.load()
    except Exception as e:  # noqa: BLE001
        fail(f"Can't read {args.image} as an image ({e})")
    has_alpha = pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info)
    if pil.mode not in ("RGB", "RGBA"):
        pil = pil.convert("RGBA" if has_alpha else "RGB")
    remove_bg = not args.keep_background and not (pil.mode == "RGBA" and np.asarray(pil)[..., 3].min() < 250)
    out.status("removing the background" if remove_bg else "using the picture's own transparency")
    with hushed(args.verbose):
        by_px = demo.preprocess_image_at(
            pil, img_resolutions=[slot.cond_px], crop=True, remove_bg=remove_bg, keep_optical_axis=True
        )
    cond_rgba = by_px[slot.cond_px]["rgba"]
    timings["prepare"] = time.time() - t
    out.done(f"{'background removed' if remove_bg else 'picture ready'} in {timings['prepare']:.1f}s")

    # ---- generate -------------------------------------------------------------------------------------------
    out.step(f"Generating 3D ({slot.default_sampling_steps} step{'s' if slot.default_sampling_steps != 1 else ''})")
    t = time.time()
    result_id = None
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
                with contextlib.redirect_stderr(sys.__stderr__):
                    out.status(labels[u["step"]] + "…")
            elif kind == "error":
                fail(f"Generation failed: {u.get('message')}", memory_hint(u.get("message", "")))
            elif kind == "complete":
                result_id = u["result_id"]
                if spz_path and u.get("has_spz"):
                    shutil.copyfile(os.path.join(demo.ASSETS_DIR, u["spz_filename"]), spz_path)
            if kind == "ply_ready":
                break  # the PLY is written; nothing else comes
    if result_id is None:
        fail("Generation ended without a result (run with -v to see the model's logs).")
    timings["generate"] = time.time() - t
    out.done(f"3D generated in {timings['generate']:.0f}s")

    # ---- mesh -----------------------------------------------------------------------------------------------
    out.step("Building the mesh")
    t = time.time()
    stats = {}
    with hushed(args.verbose):
        for u in demo.decode_sdf_mesh_with_progress(
            result_id=result_id, model_id="a", cells=args.cells,
            colour="none" if args.no_color_mesh else "gaussians"
        ):
            kind = u.get("type")
            if kind == "progress" and u.get("progress") == 0:
                with contextlib.redirect_stderr(sys.__stderr__):
                    out.status(f"{u.get('step', 'decoding')}…")
            elif kind == "error":
                fail(f"Mesh failed: {u.get('message')}", memory_hint(u.get("message", "")))
            elif kind == "complete":
                raw_glb = os.path.join(demo.ASSETS_DIR, u["glb_filename"])
                stats = u.get("stats", {})
    if not stats:
        fail("The mesh step ended without a file (run with -v to see the model's logs).")
    timings["mesh"] = time.time() - t
    out.done(f"mesh built in {timings['mesh']:.0f}s ({stats.get('num_faces', 0):,} faces)")

    faces = stats.get("num_faces")
    if args.smooth or (args.faces and (faces or 0) > args.faces):
        out.step("Cleaning up the mesh")
        out.status(f"smoothing ({args.smooth} iterations) and simplifying to ~{args.faces:,} faces")
        t = time.time()
        faces = clean_mesh(raw_glb, glb_path, smooth=args.smooth, target_faces=args.faces)
        timings["cleanup"] = time.time() - t
        out.done(f"{faces:,} faces in {timings['cleanup']:.0f}s")
    else:
        shutil.copyfile(raw_glb, glb_path)

    shutil.rmtree(work, ignore_errors=True)
    total = time.time() - out.t0
    result = {
        "glb": glb_path,
        "spz": spz_path,
        "quality": args.quality,
        "model": ckpt_name,
        "faces": faces,
        "glb_bytes": os.path.getsize(glb_path),
        "seconds": {k: round(v, 1) for k, v in {**timings, "total": total}.items()},
    }
    if not args.quiet and not args.json:
        size = result["glb_bytes"] / 1e6
        print(f"\n{PINK}◆{OFF} {BOLD}{shorten(glb_path)}{OFF}  {DIM}{size:.1f} MB · {total:.0f}s{OFF}", file=sys.stderr)
        if spz_path:
            print(f"  {DIM}+ {shorten(spz_path)}{OFF}", file=sys.stderr)
        print(f"  {DIM}open it: open -a Preview {shorten(glb_path)}   (or drop it on gltf-viewer.donmccurdy.com){OFF}",
              file=sys.stderr)
    return result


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


def clean_mesh(src: str, dst: str, smooth: int, target_faces: int) -> int:
    """
    Smooth away the decoder's stair-steps, then simplify, and write a GLB with vertex colours and normals.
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
    mesh = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.triangles),
                           vertex_normals=np.asarray(m.vertex_normals), process=False)
    if m.has_vertex_colors():
        rgb = (np.nan_to_num(np.asarray(m.vertex_colors)) * 255).clip(0, 255).astype(np.uint8)
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=np.c_[rgb, np.full(len(rgb), 255, np.uint8)])
    mesh.export(dst)
    return len(mesh.faces)


def memory_hint(message: str) -> str | None:
    if "out of memory" in message.lower():
        return "Close other apps, or try --fast. 16 GB is the practical minimum."
    return None


def shorten(path: str) -> str:
    rel = os.path.relpath(path, os.environ.get("FLITO_CALLER_CWD", os.getcwd()))
    return rel if not rel.startswith("../..") else path.replace(os.path.expanduser("~"), "~")


def main() -> None:
    args = parse_args(sys.argv[1:])
    try:
        result = run(args)
    except KeyboardInterrupt:
        fail("Stopped.", code=130)
    except MemoryError:
        fail("Out of memory.", "Close other apps, or try --fast.")
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            fail("The GPU ran out of memory.", memory_hint(str(e)))
        raise
    if args.json:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
