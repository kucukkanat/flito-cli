<p align="center">
  <img src="assets/logo.svg" width="120" alt="Poppet logo">
</p>

<h1 align="center">Poppet</h1>

<p align="center">
  <b>One picture in. One 3D model out.</b><br>
  A friendly command-line tool for Apple's <a href="https://huggingface.co/apple/FLiTo">FLiTo</a> image-to-3D model, on your Mac.<br>
  <sub>Also on Windows (WSL2) and Linux with an NVIDIA GPU, <a href="#windows-and-linux-experimental">experimental</a>.</sub>
</p>

<p align="center">
  <a href="https://kucukkanat.github.io/flito-cli/">Website and live 3D gallery</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#options">Options</a> ·
  <a href="#troubleshooting">Troubleshooting</a>
</p>

```bash
git clone https://github.com/kucukkanat/flito-cli && cd flito-cli
./flito examples/chick.jpg         # → examples/chick.glb
```

That's the whole setup. The first run installs everything it needs **inside this folder**, so there's no pixi, conda,
Python or Homebrew for you to manage, nothing installed system-wide, and no server to start.

<!-- GALLERY:START -->
| **Bucket-hat chick** | **Treasure chest** | **Arcane spellbook** | **Big-eyed dragon** | **Axe-and-shield barbarian** |
|:-:|:-:|:-:|:-:|:-:|
| <img src="docs/showcase/chick.jpg" width="170" alt="Bucket-hat chick: input picture"> | <img src="docs/showcase/chest.jpg" width="170" alt="Treasure chest: input picture"> | <img src="docs/showcase/spellbook.jpg" width="170" alt="Arcane spellbook: input picture"> | <img src="docs/showcase/dragon.jpg" width="170" alt="Big-eyed dragon: input picture"> | <img src="docs/showcase/barbarian.jpg" width="170" alt="Axe-and-shield barbarian: input picture"> |
| <img src="docs/showcase/chick-3d.png" width="170" alt="Bucket-hat chick: generated 3D model"> | <img src="docs/showcase/chest-3d.png" width="170" alt="Treasure chest: generated 3D model"> | <img src="docs/showcase/spellbook-3d.png" width="170" alt="Arcane spellbook: generated 3D model"> | <img src="docs/showcase/dragon-3d.png" width="170" alt="Big-eyed dragon: generated 3D model"> | <img src="docs/showcase/barbarian-3d.png" width="170" alt="Axe-and-shield barbarian: generated 3D model"> |

<p align="center"><sub>Top: the one picture that went in. Bottom: the generated model, at default settings, about 4 minutes each on an M3 Pro.
<a href="https://kucukkanat.github.io/flito-cli/#gallery">Spin them in 3D on the website.</a> Pictures CC BY 4.0 except the barbarian, used with its owner’s permission; see <a href="CREDITS.md">CREDITS.md</a>.</sub></p>
<!-- GALLERY:END -->

## Quick start

1. **Clone the repo.** On a fresh Mac, the first `git` command offers to install Apple's command line tools. Accept it;
   setup also needs their compiler.
   ```bash
   git clone https://github.com/kucukkanat/flito-cli
   cd flito-cli
   ```
2. **Make a model.** Point it at a picture; the `.glb` lands next to it.
   ```bash
   ./flito examples/chick.jpg
   ```
   The first run takes 15–20 minutes and about 10 GB: it fetches pixi, Apple's code at a pinned commit, a Python
   environment and the model weights. Later runs take about 4 minutes per picture, loading included.
3. **Look at it.** Open it in Preview or Blender, or drop it on <https://gltf-viewer.donmccurdy.com>.
   ```bash
   open -a Preview examples/chick.glb
   ```

What the output looks like:

```text
◆ Loading FLiTo 4-step: the balance
  ✓ model ready in 52s
◆ Preparing the picture
  ✓ background removed in 6.8s
◆ Generating 3D (4 steps)
  ✓ 3D generated in 76s
◆ Building the mesh
  ✓ mesh built in 91s (176,082 faces)

◆ examples/chick.glb  5.4 MB · 226s
```

## Requirements

| | |
|---|---|
| Mac | Apple silicon (M1 or newer) |
| macOS | 14 Sonoma or newer |
| Memory | 16 GB minimum, 18 GB works, 32 GB is comfortable |
| Disk | ~10 GB free |
| Tools | Apple's command line tools (`xcode-select --install`) |
| Network | On the first run, for code and model downloads |

`./flito doctor` checks all of this for you.

## Windows and Linux (experimental)

Apple's FLiTo has no Windows version. It does run on Linux with an NVIDIA GPU, and Windows runs Linux through
WSL2, so that is how Poppet runs on Windows. **This is new and hasn't been run end to end yet:** expect rough edges,
and please [open an issue](https://github.com/kucukkanat/flito-cli/issues) with the output of `doctor` if it breaks.

| | |
|---|---|
| GPU | NVIDIA RTX 30-series or newer (compute capability 8.0+), with enough memory for the model; 16 GB or more is the safe bet |
| Driver | NVIDIA R570 or newer (CUDA 12.8). On Windows, install the **Windows** driver; WSL2 uses it, don't install one inside Linux |
| Linux | x86-64, glibc 2.35+ (Ubuntu 22.04 or 24.04), `git` and `curl` |
| Memory | 16 GB for Linux; WSL2 gets half of Windows' RAM by default (see below) |
| Disk | ~20 GB free |
| Time | The first setup compiles flash-attn, xformers, pytorch3d and torchsparse for your GPU: an hour or more |

**On Windows**, a setup wizard walks you through it. The [Windows guide](https://kucukkanat.github.io/flito-cli/windows.html)
has the same steps with more detail.

1. **Get Poppet**: on GitHub, *Code → Download ZIP*, and extract it (say to `C:\Poppet`), or `git clone` it.
2. **Double-click `flito.cmd`** (or run `.\flito.cmd setup` in a terminal). It checks, in order, and offers to fix
   each one:

   | Step | What it checks | What you may need to do |
   |---|---|---|
   | 1 | Windows 10 21H2+ or 11 | Windows Update |
   | 2 | Virtualization | Turn on VT-x / SVM in the BIOS, if it's off |
   | 3 | NVIDIA GPU, driver R570+ | Install the driver; the wizard opens NVIDIA's page |
   | 4 | WSL | Allow the install (administrator prompt), then restart Windows |
   | 5 | Ubuntu 22.04+ in WSL | Pick a Linux username and password when Ubuntu asks |
   | 6 | 16 GB of memory for Linux | Say yes to raising it in `.wslconfig` |
   | 7 | The GPU from inside Linux | Nothing, usually |
   | 8 | `git` and `curl` in Ubuntu | Nothing: it installs them |
   | 9 | Line endings of Poppet's files | Nothing: it fixes them |

   After a restart or a driver install, double-click `flito.cmd` again: it picks up where it stopped. Last, it runs
   Poppet's own setup inside Ubuntu (an hour or more).
3. **Make a model** from a terminal in the folder. Paths are Windows paths; `*.png` works:
   ```powershell
   .\flito.cmd examples\barbarian.jpg
   .\flito.cmd C:\pics\*.png -o C:\models\
   .\flito.cmd doctor
   ```

When the repo is on a Windows drive, the 10 GB environment goes in Ubuntu's `~/.cache/poppet` instead of `.flito\`:
Linux tools are very slow on Windows drives. `.\flito.cmd uninstall` removes it. You can also skip `flito.cmd` and
work inside Ubuntu, exactly as on Linux below.

**On Linux**, it's the same as on a Mac: clone, then `./flito picture.png`.

What changes from the Mac: PyTorch runs on CUDA with Apple's own Linux setup (flash attention, spconv) instead of MLX
and Metal, so the Mac's memory workarounds are off. The tries, clean-up, texture baking and orientation are the same
code. If your GPU isn't an 8.x, 9.0 or 10.0 one (an RTX 50 is 12.0), setup adds its compute capability to the CUDA
build for you.

## Options

```text
./flito IMAGE... [-o OUT.glb | -o FOLDER/] [--fast | --best] [--tries N] [--center] [--faces N] [--smooth N] [--texture SIZE] [--raw]
              [--splat] [--no-color-mesh] [--keep-background] [--json] [-q | -v] [-f]
```

| Flag | What it does |
|---|---|
| `-o PATH` | Where to write the `.glb` (default: next to the picture). With several pictures, a folder. |
| `--fast` | FLiTo 1-step: quicker, a bit rougher. |
| *(default)* | FLiTo 4-step: the balance. |
| `--best` | The LiTo teacher, 25 steps: much slower (10–15 minutes per picture on an M3 Pro). |
| `--faces N` | Simplify the mesh to about N triangles (default 200,000; `0` keeps all, about a million). |
| `--smooth N` | Light Taubin smoothing passes on the mesh (default 10; `0` turns it off). |
| `--tries N` | Generate N times and keep the most consistent (default 3, or 1 with `--best`; ~30 s per try). |
| `--center` | Centre the object in the frame first, for a subject far off to one side. |
| `--no-photo` | Colour the texture from the model alone, without painting the picture onto what it shows. |
| `--no-normal-map` | Skip the normal map (fine relief). |
| `--texture SIZE` | Size of the baked colour texture (default 2048). `0` stores colours on the vertices instead: blurrier, but no UV map. |
| `--raw` | The decoder's mesh exactly as it comes out (same as `--faces 0 --smooth 0 --texture 0`; about 1 million triangles, 30–40 MB). |
| `--splat` | Also write the Gaussian splat as `.spz` (view it with [Spark](https://sparkjs.dev) or [SuperSplat](https://superspl.at/editor)). |
| `--no-color-mesh` | Geometry only, no colours. |
| `--keep-background` | Don't remove the background. A transparent PNG skips removal automatically. |
| `--json` | Print the result (paths, face count, timings) as JSON on stdout; progress is hidden. |
| `-f`, `--force` | Overwrite an existing output file. |
| `--skip-memory-check` | Start even when less than ~7 GB is free. The safety stop during the run stays on. |
| `-q`, `--quiet` / `-v`, `--verbose` | No progress output / show the model's own logs. |

Each model is downloaded the first time you use it, about 4 GB each.

### Commands

```bash
./flito setup       # install now instead of on the first run
./flito doctor      # check this machine and the install
./flito uninstall   # delete everything flito downloaded (.flito/)
./flito --help
```

### Scripting

Give it several pictures and they run as one batch: the model and the mesh decoder load once for all of them,
which saves about a minute per extra picture (three pictures: 471 s instead of 670 s on an M3 Pro). Memory use per
picture is the same as a single run: all are generated, then all meshes built, then the GPU is freed and each is
cleaned up and textured.

```bash
./flito pictures/*.png -o models/ --json -q
```

Progress goes to stderr and results to stdout, and the exit code is 0 on success. With one picture `--json` prints
the object below; with several, `{"models": [...], "seconds": {...}}`. If a batch stops partway, the models already
finished are kept and listed.

```json
{
  "glb": "/Users/you/flito-cli/models/chick.glb",
  "spz": null,
  "quality": "default",
  "model": "flito_4step_dmdinit",
  "faces": 176082,
  "glb_bytes": 5637896,
  "seconds": { "load": 52.1, "prepare": 6.8, "generate": 76.4, "mesh": 91.2, "total": 226.5 }
}
```

## What Poppet adds to Apple's original

Apple's [ml-flito](https://github.com/apple-aiml-research/ml-flito) ships the model with a web demo (a FastAPI
server you open in a browser) and research scripts. Poppet calls the same model through the same functions, so the
shapes it imagines are the model's own. Everything around the model is new: how it's installed, how it runs on a
Mac, and what the finished file looks like.

| | Apple's demo | Poppet |
|---|---|---|
| **Setup** | Clone, install pixi, build the environment, start a server, open a browser | `./flito picture.png`; the first run sets itself up inside the folder |
| **Use** | Click through a web page, one picture at a time | One command, scriptable, `--json` output for pipelines |
| **Many pictures** | Each one by hand | `./flito pics/*.png -o models/`: the models load once for the batch, ~1 minute saved per extra picture (three pictures: 471 s instead of 670 s) |
| **Mac memory** | The mesh step asks for over 10 GB of GPU memory at once; on an 18 GB Mac an uncapped run can kernel-panic the machine | Capped GPU memory, generation and meshing in separate processes, attention and sparse convolutions in blocks, a free-memory watchdog, one run at a time ([details](#memory-safety)) |
| **Bad tries** | One sample per click; a wing growing out of a head is yours to spot and rerun | Three tries, scored from the picture's own camera and against each other; the most consistent one is kept, and when the first two already agree the third is skipped (~30 s saved) ([details](#three-tries-keep-the-best)) |
| **Colour** | Colours on the vertices of the mesh: fine detail (runes, stitching, painted lines) smudges | A 2048 px texture baked from the Gaussians, with the input picture itself painted onto the parts it shows ([details](#textures)) |
| **Surface detail** | Lost when the mesh is simplified | Baked into a normal map from the full-resolution mesh |
| **Material** | None, so viewers fall back to glTF's default: fully metallic, dark and over-saturated | Matte, double-sided |
| **Orientation** | Z-up, facing sideways: phones, Preview and AR show the model lying on its back | Y-up and facing the camera, as glTF expects |
| **Mesh** | About a million triangles, 30–40 MB, with crumbs sealed inside and pieces floating loose | Hidden and floating pieces removed, lightly smoothed, simplified to ~200k triangles, ~10 MB with textures |

**Why pick Poppet:** you want a usable `.glb` from a picture on a Mac with one command, that opens correctly in
any viewer, keeps the picture's detail, and won't take the machine down.

**When to use Apple's demo instead:** you want to compare checkpoints and samplers side by side, or you want its
experimental PBR-material mesh. And if you need speed over polish,
`--tries 1 --texture 0` brings Poppet close to the demo's output in about 2 minutes.

## Getting good results

- **One subject, whole and centred**, on a plain background, seen from the front or a slight angle.
- **Stylized characters and props work best.** FLiTo was trained mostly on objects (Objaverse), so realistic people and
  animals come out weaker.
- **The sides and back are guessed.** Only one picture goes in, so whatever the picture doesn't show is invented.
- **Already cut out?** Pass a transparent PNG and background removal is skipped. That's also how you avoid the
  non-commercial background-removal model (see [Licenses](#licenses)).

## How it works

`./flito` is a small bash script. On first use it:

1. checks the machine (a Mac: Apple silicon, macOS 14+, command line tools; Linux: an NVIDIA GPU and driver R570+);
2. downloads [pixi](https://pixi.sh) 0.82.0 into `.flito/bin`;
3. clones [apple-aiml-research/ml-flito](https://github.com/apple-aiml-research/ml-flito) at a pinned commit into
   `.flito/ml-flito`;
4. builds its locked `infer` environment (Python 3.11, PyTorch, MLX…) with `pixi install --locked`.

Then it runs [`src/flito_cli.py`](src/flito_cli.py) inside that environment. It calls the same functions as Apple's
web demo, without the web server, in two processes one after the other (see [Memory safety](#memory-safety)):

| Step | What runs | Time (M3 Pro, 18 GB, default quality) |
|---|---|---|
| Load | the FLiTo checkpoint, onto the GPU | ~35 s |
| Cut out | BRIA RMBG-2.0 background removal, on the CPU | ~22 s |
| Look + imagine + splat, ×3 | DINOv2 reads the 518×518 picture, FLiTo samples shape tokens, LiTo decodes them into 3D Gaussians (MLX); three tries, each scored, the most consistent kept ([below](#three-tries-keep-the-best)) | ~90 s |
| Mesh | a fresh process loads LiTo's tokenizer and SDF decoder, runs FlexiCubes | ~60 s |
| Clean up | hidden pieces dropped, light Taubin smoothing, quadric simplification to ~200k triangles (Open3D) | ~5 s |
| Texture | camera fit, UV unwrap ([xatlas](https://github.com/jpcy/xatlas)), colour from the Gaussians and the photo, normal map ([below](#textures)) | ~17 s |

About 3.8 minutes in all; `--tries 1` makes it about 2.8.

### Memory safety

On Apple silicon the GPU's memory is locked in RAM, so macOS can't swap it out. If a program takes too much of it,
macOS can't even run its own watchdog and the Mac **kernel-panics and reboots**. Early versions of flito lifted
PyTorch's memory cap and did exactly that on an 18 GB Mac. flito now:

- **caps PyTorch's GPU memory** at what macOS recommends for the GPU (about 13 GB on an 18 GB Mac) and limits MLX's
  memory and cache; over the cap a run stops with "The GPU ran out of memory" instead of freezing the Mac;
- **runs generation and the mesh in two separate processes**, so the mesh starts with all of the GPU's memory
  back (PyTorch only really returns GPU memory to macOS when its process exits); the mesh process loads just the
  tokenizer and mesh decoder;
- **computes the mesh decoder's attention and sparse convolutions in blocks**: done all at once they need over
  10 GB on a Mac, in blocks a few hundred MB (the same results: identical on test data);
- **keeps unused copies of the model off the GPU** (sampling runs on MLX, so PyTorch's own copies of the denoiser
  go to the CPU, and the background remover is freed once the picture is ready);
- **checks free memory before starting** (about 7 GB) and **watches it during the run**, stopping itself if macOS's
  free memory drops to 10%;
- **runs one job at a time**: a second `./flito` started while one runs is refused, since two don't fit.

Don't set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`: it removes the cap, and PyTorch itself warns it "may cause system
failure". `PYTORCH_ENABLE_MPS_FALLBACK=1` runs the few mesh operations the Mac GPU lacks on the CPU, and the demo's
warm-up runs are skipped.

The raw mesh comes out with about a million triangles (30–40 MB).
By default flito smooths it lightly and simplifies it to about 200,000 triangles, which looks the same as the full
mesh at a fifth of the size. Pass `--raw` to keep it as is.

### Three tries, keep the best

The model is random: run the same picture twice and you get two different models, and now and then one goes
wrong (a wing growing out of the head, a broken back). flito generates three by default, ~30 s each, and keeps one:

- each try is seen from the picture's own camera and scored against the picture (silhouette overlap and colour);
- among the tries within 0.02 of the best score, it keeps the one **closest in 3D to the others** (symmetric chamfer
  distance between their Gaussian centres). Failures are usually on the side the picture doesn't show, where the
  picture score can't see them, but they make a try unlike the others.

With the default three, it stops after two when they are nearly the same shape (closer than 0.06, in a model
about 2 units across). The third could then only be kept by matching the picture better by more than 0.02, and
within a run the tries' picture scores differ by 0.005–0.013. Simple shapes often stop early (~30 s saved);
detailed ones like the dragon run all three. An explicit `--tries N` always runs all N.

`--tries 1` skips this (about a minute faster); `--tries 5` is more thorough. With `--best` the default is one try.

### The input picture's camera

FLiTo is trained with the picture's camera on the +x axis, looking at the origin, z up; distance and lens vary from
picture to picture. flito fits them by matching the model's silhouette from +x to the picture's cut-out
([`src/flito_view.py`](src/flito_view.py), a small NumPy depth-buffer rasterizer): on the gallery the silhouettes
overlap by 0.97–0.99. The tries are scored and the photo painted with this camera.

### Clean-up

Before smoothing and simplification, the pieces of the mesh that no view from outside can see are dropped: crumbs
the decoder seals inside the model, up to 3% of its triangles. Renders before and after are pixel-identical; the
triangles go to the visible surface instead. Visible pieces stay however small, since a dragon's claws are separate
pieces. Pieces floating loose are dropped too: further than 10% of the model's size from the main body and under
10% of its surface (a second beak hovering beside a head). Wings and claws sit within 6%.

Last, the model is turned to glTF's convention, +Y up and facing +Z: the model's own frame is +Z up with the
picture's camera on +X, which viewers showed lying on its back.

### Textures

FLiTo's own mesh decoder colours each vertex from the nearest 3D Gaussians. On a 200k-triangle mesh that is only
~100k colour samples, so runes, stitching and painted edges smudge. flito bakes textures instead
([`src/flito_texture.py`](src/flito_texture.py)):

1. **Unwrap.** [xatlas](https://github.com/jpcy/xatlas) cuts the mesh into ~2,500 charts and packs them into one
   square. The mesh is first split into 27 boxes, which xatlas charts in parallel: ~3 s instead of ~50 s.
2. **Rasterize.** Each texel learns its point and normal on the surface (NumPy, in UV space).
3. **Sample the model.** Each texel's colour is a weighted mix of its 16 nearest Gaussians. A Gaussian counts more
   the more opaque it is and the closer it lies along the surface, and much less when it sits off the surface along
   the normal: one from the far side of a thin part, or from inside, would leave a dark speck.
4. **Paint from the photo.** Where the picture shows the surface, the texel takes the photo's own colour (a
   1536 px crop): it has to be visible from the picture's camera (depth test), face it (full weight up to 53° off
   the view axis, none past 75°), and lie a few pixels inside the cut-out and away from depth jumps, where a slight
   misfit would paint one surface onto another. The weight ramps, so there is no seam where the photo ends. The
   rest of the texture gets a per-channel colour match to the photo first, so front and back agree.
5. **Normal map.** The relief of the full mesh (~1 million triangles, before smoothing) is baked into a tangent-space
   normal map at half the texture's size, with tangents written to the file, so the 200k-triangle mesh keeps the
   finer bumps.
6. **Pad.** Colours grow a few texels past each chart's edge, so filtering and mipmaps don't show seams.

The result is a standard glTF: positions, normals, tangents, UVs and one matte material with a JPEG base-colour
texture and a normal map (about 10 MB). Anything that reads glTF shows it, including tools that ignore vertex
colours. It all runs on the CPU in about 25 s. `--no-photo` and `--no-normal-map` turn steps 4 and 5 off;
`--texture 0` gives the old vertex colours.

### What didn't help

Measured, and left out:

- **More triangles.** 500k looks the same as 200k at 2.5× the size.
- **`--best`.** Slightly cleaner, 5× slower.
- **Removing baked-in shading** (lifting colours by ambient occlusion): it made creases glow. The photo's shadows
  stay in the texture.
- **A finer mesh grid.** The decoder's 256³ grid is part of the trained network; it can't be raised without retraining.
- **Apple's PBR mesh path** (work in progress upstream): its surfaces came out in fragments.
- **Other picture preparation.** flito uses the same settings as Apple's demo, which the model was tuned with.
- **Cutting the picture out while the model loads**, in a separate process. The two slowed each other down (load
  35 s → 57–67 s, cut-out 22 s → 29–37 s), so it saved nothing and sometimes cost a few seconds. They run one after
  the other.

What did speed it up, measured on the same three pictures (chick, dragon, a wizard drawing):

| | Before | After |
|---|---|---|
| One picture, all three tries run | 206 s | 205 s |
| One picture whose first two tries agree | 234 s | 202 s |
| Three pictures | 670 s (three runs) | 471 s (one batch) |

Most of a batch's saving is loading: every run spends ~35 s loading the generator and ~36 s loading the mesh
decoder, which a batch does once. The model's own work per picture is unchanged.

Everything it downloads stays in `.flito/`, including the PyTorch, Hugging Face and background-removal caches. Set
`FLITO_HOME` to keep it somewhere else.

```text
flito-cli/
├── flito              # the entry point: checks, installs, runs
├── src/flito_cli.py   # the headless pipeline and CLI options
├── examples/          # pictures to try
├── docs/              # the website (GitHub Pages)
└── .flito/            # created on first run, git-ignored
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `The GPU ran out of memory` | Close other apps (browsers above all) and try `--fast`. The run stopped safely; nothing else was affected. |
| `Only about N GB of memory is free` | Close other apps and run again. `--skip-memory-check` starts anyway; the safety stop during the run stays on. |
| `Stopped: memory nearly full` | flito stopped itself before macOS froze. Close other apps and run again. |
| `Another flito run is in progress` | Wait for it to finish. Two runs at once don't fit in memory. |
| `Apple's command line tools are missing` | `xcode-select --install`, then run again. |
| Setup stopped halfway | Run the same command again: every step resumes or is skipped once done. |
| Something is badly broken | `./flito uninstall && ./flito setup` starts clean. |
| `No NVIDIA GPU found` / `nvidia-smi can't see a GPU` (WSL2) | Install or update NVIDIA's **Windows** driver, then `wsl --shutdown` and try again. |
| `WSL has no Linux distribution set up yet` | `wsl --install -d Ubuntu-24.04`, open Ubuntu once to create your user. |
| `$'\r': command not found` (WSL2) | The repo was cloned with Windows line endings before `.gitattributes` existed. Clone it again. |
| Linux setup fails while compiling | Usually memory: give WSL more (`.wslconfig`), close other programs, run `./flito setup` again. |
| You want to see what the model is doing | Add `-v`. |

## Licenses

- **This repo** (the CLI, the site and the branding): [MIT](LICENSE).
- **FLiTo weights**: Apple Machine Learning Research Model license, for research use. See the
  [model card](https://huggingface.co/apple/FLiTo) before using outputs commercially.
- **Apple's ml-flito code**: its own [license](https://github.com/apple-aiml-research/ml-flito/blob/main/LICENSE).
  flito downloads it; this repo doesn't include it.
- **Background removal**: BRIA RMBG-2.0, non-commercial (CC BY-NC 4.0). Skip it with a transparent PNG.
- **Showcase pictures**: by their authors under the licenses listed in [CREDITS.md](CREDITS.md).

Poppet is an independent, unofficial project. It isn't made or endorsed by Apple. FLiTo is by Dorian Chan, Niki Nezakati,
Muhammed Kocabas, Vishwanath Saragadam, Oncel Tuzel and Jen-Hao Rick Chang at Apple.
