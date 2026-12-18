"""
Texture baking: give a mesh a UV layout and a colour texture sampled from the model's 3D Gaussians.

FLiTo's mesh decoder colours each mesh vertex from its nearest Gaussians. On a simplified mesh that is ~100k colour
samples spread over the surface, so fine patterns blur, and with no regard for which side of the surface a Gaussian
is on, so thin parts and dark details leave specks. Here each texel of a square texture (2048 x 2048 by default:
~3 million samples on the surface) is coloured from the Gaussians around its own 3D point, weighting down the
Gaussians that lie off the surface along its normal (the far side of a thin part, or the inside).

Steps: UV unwrap (xatlas) -> rasterize the triangles in UV space (each texel's 3D point and normal) -> sample the
Gaussians -> pad the charts' borders (no seams when the texture is filtered) -> a GLB with a baseColor texture.
Everything runs on the CPU (NumPy, SciPy, OpenCV, xatlas), with the memory of one image at a time.
"""

from __future__ import annotations

import io
import json
import struct

import numpy as np

#: The decoder's grid: 256 voxels across [-1, 1]. Gaussians sit within about a voxel of the surface.
VOXEL = 2.0 / 256


def unwrap(vertices: np.ndarray, faces: np.ndarray, size: int, pieces: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A UV atlas for the mesh (xatlas), packed for a size x size texture with a few texels between charts.

    xatlas charts one mesh on one thread (~50 s for 200k faces); cut into pieces^3 boxes by face centre, the pieces
    are charted in parallel (~3 s) and packed into the same atlas. The cuts are chart borders anyway: xatlas makes
    ~2,500 charts either way.

    Returns:
        vertex_index (v2,) into the input vertices (seams split vertices), faces (f, 3) into the new vertices,
        uv (v2, 2) in [0, 1], v pointing up (OpenGL / trimesh convention).
    """
    import xatlas

    v = vertices.astype(np.float32)
    f = faces.astype(np.uint32)
    centre = v[f].mean(axis=1)
    cell = np.zeros(len(f), np.int64)
    for axis in range(3):
        cuts = np.quantile(centre[:, axis], np.linspace(0, 1, pieces + 1)[1:-1])
        cell = cell * pieces + np.searchsorted(cuts, centre[:, axis])
    atlas = xatlas.Atlas()
    parts = []
    for c in np.unique(cell):
        used, local = np.unique(f[cell == c], return_inverse=True)
        atlas.add_mesh(v[used], local.reshape(-1, 3).astype(np.uint32))
        parts.append(used)
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = 4
    pack.bilinear = True
    pack.blockAlign = True
    atlas.generate(chart_options=xatlas.ChartOptions(), pack_options=pack)
    vmaps, all_faces, uvs, offset = [], [], [], 0
    for i, used in enumerate(parts):
        vmap, new_faces, uv = atlas[i]
        vmaps.append(used[vmap])
        all_faces.append(new_faces.astype(np.int64) + offset)
        uvs.append(uv)
        offset += len(vmap)
    return np.concatenate(vmaps).astype(np.int64), np.concatenate(all_faces), np.concatenate(uvs).astype(np.float64)


def rasterize(uv: np.ndarray, faces: np.ndarray, size: int, chunk: int = 20000):
    """Which triangle covers each texel, and where: texel centres inside each triangle in UV space.

    Args:
        uv: (v, 2) [0, 1], v up.
        faces: (f, 3)

    Returns:
        texel (n,) flat indices into a size x size image (row 0 at the top, as in a glTF texture), face (n,),
        bary (n, 3) barycentric coordinates.
    """
    px = np.empty_like(uv)
    px[:, 0] = uv[:, 0] * size
    px[:, 1] = (1.0 - uv[:, 1]) * size  # image rows go down; trimesh flips v on export, so row = (1 - v) * size
    out_texel, out_face, out_bary = [], [], []
    for start in range(0, len(faces), chunk):
        f = faces[start:start + chunk]
        p0, p1, p2 = px[f[:, 0]], px[f[:, 1]], px[f[:, 2]]
        lo = np.floor(np.minimum(np.minimum(p0, p1), p2)).astype(np.int64)
        hi = np.ceil(np.maximum(np.maximum(p0, p1), p2)).astype(np.int64)
        lo = np.clip(lo, 0, size - 1)
        hi = np.clip(hi, 0, size)
        w = np.maximum(hi[:, 0] - lo[:, 0], 0)
        h = np.maximum(hi[:, 1] - lo[:, 1], 0)
        count = w * h
        total = int(count.sum())
        if total == 0:
            continue
        tri = np.repeat(np.arange(len(f)), count)
        offset = np.arange(total) - np.repeat(np.cumsum(count) - count, count)
        x = lo[tri, 0] + offset % w[tri]
        y = lo[tri, 1] + offset // w[tri]
        cx, cy = x + 0.5, y + 0.5
        a, b, c = p0[tri], p1[tri], p2[tri]
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(d) > 1e-12
        d = np.where(ok, d, 1.0)
        l0 = ((b[:, 1] - c[:, 1]) * (cx - c[:, 0]) + (c[:, 0] - b[:, 0]) * (cy - c[:, 1])) / d
        l1 = ((c[:, 1] - a[:, 1]) * (cx - c[:, 0]) + (a[:, 0] - c[:, 0]) * (cy - c[:, 1])) / d
        l2 = 1.0 - l0 - l1
        eps = -1e-6
        inside = ok & (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
        out_texel.append((y * size + x)[inside])
        out_face.append(start + tri[inside])
        out_bary.append(np.stack([l0, l1, l2], axis=1)[inside])
    texel = np.concatenate(out_texel)
    face = np.concatenate(out_face)
    bary = np.concatenate(out_bary)
    # a texel on a shared edge is covered twice: keep one
    texel, first = np.unique(texel, return_index=True)
    return texel, face[first], bary[first]


def sample_gaussians(points: np.ndarray, normals: np.ndarray, gaussians: dict, k: int = 16,
                     chunk: int = 500_000) -> np.ndarray:
    """Colour at each surface point from its k nearest Gaussians.

    Weight = opacity / (distance along the surface + a voxel / 4) * exp(-(distance along the normal / a voxel)^2):
    the Gaussians on the surface around the point count; those off it along the normal (across a thin part, or
    inside) hardly do. Falls back to plain distance weighting where no Gaussian is near the surface.

    Returns:
        (n, 3) display colours (sRGB) in [0, 1].
    """
    from scipy.spatial import cKDTree

    xyz = np.asarray(gaussians["xyz_w"], np.float64)
    rgb = np.asarray(gaussians["rgb"], np.float64)
    opacity = np.asarray(gaussians["opacity"], np.float64)
    tree = cKDTree(xyz)
    k = min(k, len(xyz))
    out = np.empty((len(points), 3), np.float64)
    for s in range(0, len(points), chunk):
        p, n = points[s:s + chunk], normals[s:s + chunk]
        dist, idx = tree.query(p, k=k, workers=-1)
        dist, idx = dist.reshape(len(p), k), idx.reshape(len(p), k)
        offset = xyz[idx] - p[:, None, :]  # (m, k, 3)
        along = np.abs(np.einsum("mkc,mc->mk", offset, n))  # distance along the normal
        across = np.sqrt(np.maximum(dist ** 2 - along ** 2, 0.0))  # distance along the surface
        base = opacity[idx] / (across + VOXEL / 4)
        weight = base * np.exp(-(along / VOXEL) ** 2)
        weak = weight.sum(axis=1) < 1e-6 * base.sum(axis=1)  # nothing on the surface: use distance alone
        weight[weak] = (opacity[idx] / (dist + 1e-3))[weak]
        col = (weight[..., None] * rgb[idx]).sum(axis=1) / np.maximum(weight.sum(axis=1, keepdims=True), 1e-12)
        out[s:s + chunk] = col
    return np.clip(out, 0.0, 1.0)


def pad(image: np.ndarray, filled: np.ndarray, passes: int = 16) -> np.ndarray:
    """Grow the charts' colours outward into the empty texels around them (so texture filtering and mipmaps don't
    pull in the background at the seams), then fill what is left with the mean colour."""
    import cv2

    img = image.astype(np.float32) * filled[..., None]
    mask = filled.astype(np.float32)
    kernel = np.ones((3, 3), np.float32)
    for _ in range(passes):
        if mask.min() > 0:
            break
        s = cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        m = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        grow = (mask == 0) & (m > 0)
        img[grow] = s[grow] / m[grow][:, None]
        mask[grow] = 1.0
    if (mask == 0).any():
        img[mask == 0] = image[filled].mean(axis=0) if filled.any() else 0.5
    return img


def bake(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, gaussians: dict, size: int = 2048):
    """UV-unwrap the mesh and bake a colour texture from the Gaussians.

    Returns:
        vertices (v2, 3), faces (f, 3), normals (v2, 3), uv (v2, 2) v up, texture (size, size, 3) uint8 sRGB.
    """
    vmap, faces2, uv = unwrap(vertices, faces, size)
    v2, n2 = vertices[vmap], normals[vmap]
    texel, face, bary = rasterize(uv, faces2, size)
    corners = faces2[face]  # (n, 3)
    points = np.einsum("nc,ncd->nd", bary, v2[corners])
    nrm = np.einsum("nc,ncd->nd", bary, n2[corners])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    colours = sample_gaussians(points, nrm, gaussians)
    image = np.zeros((size * size, 3), np.float64)
    image[texel] = colours
    filled = np.zeros(size * size, bool)
    filled[texel] = True
    image = pad(image.reshape(size, size, 3), filled.reshape(size, size))
    texture = (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)
    return v2, faces2, n2, uv, texture


def write_textured_glb(path: str, vertices, faces, normals, uv, texture: np.ndarray, quality: int = 92) -> None:
    """A binary glTF 2.0 file: positions, normals, UVs, indices, one matte double-sided material with the texture as
    its base colour (JPEG, sRGB, as glTF expects base colour textures to be)."""
    from PIL import Image

    jpg = io.BytesIO()
    Image.fromarray(texture).save(jpg, format="JPEG", quality=quality, subsampling=0, optimize=True)
    tex = jpg.getvalue()
    uv_gltf = np.c_[uv[:, 0], 1.0 - uv[:, 1]]  # glTF's v points down

    blob = io.BytesIO()
    views, accessors = [], []

    def add(data: bytes, target: int | None = None) -> int:
        while blob.tell() % 4:
            blob.write(b"\x00")
        view = dict(buffer=0, byteOffset=blob.tell(), byteLength=len(data))
        if target:
            view["target"] = target
        views.append(view)
        blob.write(data)
        return len(views) - 1

    def accessor(array: np.ndarray, kind: str, component: int, target: int, bounds: bool = False) -> int:
        view = add(array.tobytes(), target)
        acc = dict(bufferView=view, componentType=component, count=int(len(array)), type=kind)
        if bounds:
            acc["min"] = array.min(axis=0).tolist()
            acc["max"] = array.max(axis=0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    pos = accessor(np.ascontiguousarray(vertices, np.float32), "VEC3", 5126, 34962, bounds=True)
    nrm = accessor(np.ascontiguousarray(normals, np.float32), "VEC3", 5126, 34962)
    tco = accessor(np.ascontiguousarray(uv_gltf, np.float32), "VEC2", 5126, 34962)
    idx = accessor(np.ascontiguousarray(faces, np.uint32).reshape(-1), "SCALAR", 5125, 34963)
    img_view = add(tex)

    doc = {
        "asset": {"version": "2.0", "generator": "flito"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": tco},
                                    "indices": idx, "material": 0}]}],
        "materials": [{"name": "baked", "doubleSided": True,
                       "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                "roughnessFactor": 0.8}}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": img_view, "mimeType": "image/jpeg"}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": 0}],
    }
    while blob.tell() % 4:
        blob.write(b"\x00")
    data = blob.getvalue()
    doc["buffers"][0]["byteLength"] = len(data)
    chunk = json.dumps(doc, separators=(",", ":")).encode()
    chunk += b" " * (-len(chunk) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(chunk) + 8 + len(data)))
        f.write(struct.pack("<II", len(chunk), 0x4E4F534A) + chunk)
        f.write(struct.pack("<II", len(data), 0x004E4942) + data)
