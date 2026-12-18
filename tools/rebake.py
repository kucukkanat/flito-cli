"""Re-run flito's clean-up and texture bake on a kept work folder (for A/B checks without the model).
   python tools/rebake.py WORK out.glb [--no-photo] [--normal-map] [--smooth N] [--texture N]"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from flito_cli import clean_mesh  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("work"); p.add_argument("out")
p.add_argument("--no-photo", action="store_true"); p.add_argument("--normal-map", action="store_true")
p.add_argument("--smooth", type=int, default=10); p.add_argument("--texture", type=int, default=2048)
p.add_argument("--faces", type=int, default=200_000)
a = p.parse_args()
raw = sorted(glob.glob(os.path.join(a.work, "assets", "*.glb")))[-1]
gs = dict(np.load(os.path.join(a.work, "gaussians.npz")))
stats = {}
n = clean_mesh(raw, a.out, smooth=a.smooth, target_faces=a.faces, texture=a.texture, gaussians=gs,
               photo=None if a.no_photo else os.path.join(a.work, "photo.npy"), stats=stats, normal_map=a.normal_map)
print(a.out, n, "faces", json.dumps(stats))
