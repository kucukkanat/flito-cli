<p align="center">
  <img src="assets/logo.svg" width="120" alt="Poppet logo">
</p>

<h1 align="center">Poppet</h1>

<p align="center">
  <b>One picture in. One 3D model out.</b><br>
  A friendly command-line tool for Apple's <a href="https://huggingface.co/apple/FLiTo">FLiTo</a> image-to-3D model, on your Mac.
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
| **Bucket-hat chick** | **Treasure chest** | **Arcane spellbook** | **Big-eyed dragon** |
|:-:|:-:|:-:|:-:|
| <img src="docs/showcase/chick.jpg" width="170" alt="Bucket-hat chick: input picture"> | <img src="docs/showcase/chest.jpg" width="170" alt="Treasure chest: input picture"> | <img src="docs/showcase/spellbook.jpg" width="170" alt="Arcane spellbook: input picture"> | <img src="docs/showcase/dragon.jpg" width="170" alt="Big-eyed dragon: input picture"> |
| <img src="docs/showcase/chick-3d.png" width="170" alt="Bucket-hat chick: generated 3D model"> | <img src="docs/showcase/chest-3d.png" width="170" alt="Treasure chest: generated 3D model"> | <img src="docs/showcase/spellbook-3d.png" width="170" alt="Arcane spellbook: generated 3D model"> | <img src="docs/showcase/dragon-3d.png" width="170" alt="Big-eyed dragon: generated 3D model"> |

<p align="center"><sub>Top: the one picture that went in. Bottom: the generated model, at default settings, about 2.5 minutes each on an M3 Pro.
<a href="https://kucukkanat.github.io/flito-cli/#gallery">Spin them in 3D on the website.</a> Pictures CC BY 4.0, see <a href="CREDITS.md">CREDITS.md</a>.</sub></p>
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
   environment and the model weights. Later runs load the model in about a minute, then take about 3 minutes per picture.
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

## Options

```text
./flito IMAGE [-o OUT.glb] [--fast | --best] [--faces N] [--smooth N] [--texture SIZE] [--raw]
              [--splat] [--no-color-mesh] [--keep-background] [--json] [-q | -v] [-f]
```

| Flag | What it does |
|---|---|
| `-o PATH` | Where to write the `.glb` (default: next to the picture). |
| `--fast` | FLiTo 1-step: quicker, a bit rougher. |
| *(default)* | FLiTo 4-step: the balance. |
| `--best` | The LiTo teacher, 25 steps: much slower (10–15 minutes per picture on an M3 Pro). |
| `--faces N` | Simplify the mesh to about N triangles (default 200,000; `0` keeps all, about a million). |
| `--smooth N` | Light Taubin smoothing passes on the mesh (default 10; `0` turns it off). |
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
./flito doctor      # check this Mac and the install
./flito uninstall   # delete everything flito downloaded (.flito/)
./flito --help
```

### Scripting

Progress goes to stderr and results to stdout, and the exit code is 0 on success, so it composes:

```bash
for f in pictures/*.png; do
  ./flito "$f" -o "models/$(basename "${f%.*}").glb" --json -q
done
```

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

## Getting good results

- **One subject, whole and centred**, on a plain background, seen from the front or a slight angle.
- **Stylized characters and props work best.** FLiTo was trained mostly on objects (Objaverse), so realistic people and
  animals come out weaker.
- **The sides and back are guessed.** Only one picture goes in, so whatever the picture doesn't show is invented.
- **Already cut out?** Pass a transparent PNG and background removal is skipped. That's also how you avoid the
  non-commercial background-removal model (see [Licenses](#licenses)).

## How it works

`./flito` is a small bash script. On first use it:

1. checks the Mac (Apple silicon, macOS 14+, command line tools);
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
| Look + imagine + splat | DINOv2 reads the 518×518 picture, FLiTo samples shape tokens, LiTo decodes them into 3D Gaussians (MLX) | ~30 s |
| Mesh | a fresh process loads LiTo's tokenizer and SDF decoder, runs FlexiCubes, colours from the Gaussians | ~60 s |
| Clean up | light Taubin smoothing, quadric simplification to ~200k triangles (Open3D) | ~5 s |
| Texture | UV unwrap ([xatlas](https://github.com/jpcy/xatlas)), then a 2048² colour texture sampled from the Gaussians ([below](#textures)) | ~7 s |

About 2.5 minutes in all.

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

### Textures

FLiTo's own mesh decoder colours each vertex from the nearest 3D Gaussians. On a 200k-triangle mesh that is only
~100k colour samples, so runes, stitching and painted edges smudge. flito bakes a texture instead:

1. **Unwrap.** [xatlas](https://github.com/jpcy/xatlas) cuts the mesh into ~2,500 charts and packs them into one
   square. The mesh is first split into 27 boxes, which xatlas charts in parallel: ~3 s instead of ~50 s.
2. **Rasterize.** Each texel learns its point and normal on the surface (NumPy, in UV space).
3. **Sample.** Each texel's colour is a weighted mix of its 16 nearest Gaussians. A Gaussian counts more the more
   opaque it is and the closer it lies along the surface, and much less when it sits off the surface along the normal:
   one from the far side of a thin part, or from inside, would leave a dark speck.
4. **Pad.** Colours grow a few texels past each chart's edge, so filtering and mipmaps don't show seams.

The result is a standard glTF: positions, normals, UVs and one matte material with a JPEG base-colour texture
(about 7.5 MB in all). Anything that reads glTF shows it, including tools that ignore vertex colours.
It runs on the CPU in a few seconds; `--texture 0` gives the old vertex colours.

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
