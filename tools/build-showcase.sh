#!/usr/bin/env bash
# Rebuild the website gallery from examples/*.glb: compress each model for the web and copy its picture.
#   ./flito examples/chick.jpg   (for each example)   then   tools/build-showcase.sh
# Needs Node (for glTF Transform via npx).
set -euo pipefail
cd "$(dirname "$0")/.."
out=docs/showcase
mkdir -p "$out"
for glb in examples/*.glb; do
  slug="$(basename "${glb%.glb}")"
  tmp="$(mktemp -d)"
  echo "→ $slug"
  npx -y @gltf-transform/cli@4.5.1 weld "$glb" "$tmp/w.glb" >/dev/null
  # aim for ~100k triangles: plenty for a turntable, small enough for a phone
  tris="$(npx -y @gltf-transform/cli@4.5.1 inspect "$tmp/w.glb" --format csv 2>/dev/null | awk -F, '/TRIANGLES/{print $0}' | grep -oE '[0-9]{5,}' | head -1)"
  ratio="$(awk -v t="${tris:-300000}" 'BEGIN{r=100000/t; if(r>1)r=1; printf "%.4f", r}')"
  npx -y @gltf-transform/cli@4.5.1 simplify "$tmp/w.glb" "$tmp/s.glb" --ratio "$ratio" --error 0.01 >/dev/null
  # quantized (KHR_mesh_quantization): every glTF viewer reads it with no extra decoder
  npx -y @gltf-transform/cli@4.5.1 quantize "$tmp/s.glb" "$out/$slug.glb" >/dev/null
  sips -Z 512 -s format jpeg -s formatOptions 82 "examples/$slug.jpg" --out "$out/$slug.jpg" >/dev/null
  printf '  %s → %s\n' "$(du -h "$glb" | cut -f1)" "$(du -h "$out/$slug.glb" | cut -f1)"
  rm -rf "$tmp"
done
