"""Render GLBs from several cameras into one labelled grid (for A/B checks).
   python tools/grid.py out.png "label=path.glb" ... -- "orbit" "orbit" ...   (needs tools/render-one.mjs, :8771)"""
import os, subprocess, sys, tempfile
from PIL import Image, ImageDraw
args = sys.argv[2:]
cut = args.index("--")
models, orbits = [a.split("=", 1) for a in args[:cut]], args[cut + 1:]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp()
size = 400
rows = []
for label, path in models:
    row = []
    for i, orbit in enumerate(orbits):
        out = os.path.join(tmp, f"{len(rows)}-{i}.png")
        rel = os.path.relpath(os.path.abspath(path), root)
        subprocess.run(["node", "render-one.mjs", rel, out, orbit, str(size)], cwd=os.path.join(root, "tools"), check=True)
        row.append(Image.open(out).convert("RGB"))
    rows.append((label, row))
g = Image.new("RGB", (size * len(orbits), (size + 22) * len(rows)), "white")
d = ImageDraw.Draw(g)
for r, (label, row) in enumerate(rows):
    y = r * (size + 22)
    d.rectangle([0, y, g.width, y + 21], fill="black"); d.text((8, y + 5), label, fill="white")
    for i, im in enumerate(row):
        g.paste(im, (i * size, y + 22))
g.save(sys.argv[1])
