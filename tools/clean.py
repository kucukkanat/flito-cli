"""Clean up an existing raw .glb from the LiTo decoder, the way ./flito does by default.
   Run inside the environment: .flito/bin/pixi run --manifest-path .flito/ml-flito/pyproject.toml --as-is -e infer \
       python tools/clean.py raw.glb out.glb [smooth=10] [faces=200000]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from flito_cli import clean_mesh  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
smooth = int(sys.argv[3]) if len(sys.argv) > 3 else 10
faces = int(sys.argv[4]) if len(sys.argv) > 4 else 200_000
print(dst, clean_mesh(src, dst, smooth=smooth, target_faces=faces), "faces")
