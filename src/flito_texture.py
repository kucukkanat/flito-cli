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


def smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def photo_layer(vertices, faces, points, normals, photo: np.ndarray, cam):
    """Colours from the input photo for the surface points the photo shows, and how much to trust each.

    A point takes the photo's colour where it is visible from the photo's camera (depth test), faces it (full weight
    up to 53 degrees off the view axis, none past 75: grazing pixels are stretched), and lies well inside the
    cut-out (edge pixels mix in background) and away from depth jumps (where a small misfit would paint one surface
    onto another).

    Args:
        photo: (h, h, 4) float [0, 1] straight RGBA, the same crop as the picture the model saw.
        cam: flito_view.Camera for that picture (any size).

    Returns:
        colours (n, 3) [0, 1], weights (n,) [0, 1].
    """
    import cv2
    import flito_view

    size = photo.shape[0]
    cam = cam.scaled(size)
    depth, _ = flito_view.zbuffer(vertices, faces, cam)
    px, py, z = cam.project(points)
    xi = np.clip(np.floor(px).astype(np.int64), 0, size - 1)
    yi = np.clip(np.floor(py).astype(np.int64), 0, size - 1)
    inside = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    tol = 0.004 * cam.distance
    visible = inside & (z <= depth[yi, xi] + tol)
    facing = np.einsum("nc,nc->n", normals, cam.direction(points))
    weight = visible * smoothstep(0.25, 0.6, facing)

    # stay a few pixels inside the cut-out, and away from depth jumps
    px_scale = size / 1024
    solid = (photo[..., 3] > 0.98).astype(np.uint8)
    inner = cv2.distanceTransform(solid, cv2.DIST_L2, 3)
    finite = np.isfinite(depth)
    d = np.where(finite, depth, depth[finite].max() * 2 if finite.any() else 10.0).astype(np.float32)
    jump = (cv2.dilate(d, np.ones((3, 3), np.uint8)) - cv2.erode(d, np.ones((3, 3), np.uint8))) > 0.03 * cam.distance
    away = cv2.distanceTransform((~jump).astype(np.uint8), cv2.DIST_L2, 3)
    margin = np.minimum(smoothstep(2 * px_scale, 8 * px_scale, inner), smoothstep(2 * px_scale, 8 * px_scale, away))
    weight = weight * margin[yi, xi]

    return np.clip(bilinear(photo[..., :3], px - 0.5, py - 0.5), 0, 1), weight


def bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample an (h, w, c) image at pixel coordinates (centres at integers), clamped at the borders."""
    h, w = image.shape[:2]
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.minimum(np.floor(x).astype(np.int64), w - 2)
    y0 = np.minimum(np.floor(y).astype(np.int64), h - 2)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx) * (1 - fy)
            + (image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx) * fy)


def match_colours(gauss: np.ndarray, photo: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Per-channel gain that maps the Gaussians' colours onto the photo's, measured where both see the surface
    well. Applied to the whole texture, so the photo-painted front and the Gaussian-coloured back meet without a
    step. Clamped to +-25%."""
    good = weight > 0.9
    if good.sum() < 1000:
        return np.ones(3)
    g, p = gauss[good], photo[good]
    gain = np.median(p + 1e-3, axis=0) / np.median(g + 1e-3, axis=0)
    return np.clip(gain, 0.8, 1.25)


def vertex_tangents(vertices, faces, normals, uv):
    """Per-vertex tangents (v, 4: xyz and handedness) from the UV layout, as glTF's TANGENT attribute: the
    accumulated triangle tangents, made orthogonal to the normal (Gram-Schmidt)."""
    p0, p1, p2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    t0, t1, t2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = t1 - t0, t2 - t0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) > 1e-12, 1.0 / np.where(np.abs(r) > 1e-12, r, 1.0), 0.0)[:, None]
    sdir = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    tdir = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    tan = np.zeros_like(vertices)
    bit = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(tan, faces[:, k], sdir)
        np.add.at(bit, faces[:, k], tdir)
    t = tan - normals * np.einsum("vc,vc->v", normals, tan)[:, None]
    norm = np.linalg.norm(t, axis=1, keepdims=True)
    fallback = np.cross(normals, np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    t = np.where(norm > 1e-12, t / np.maximum(norm, 1e-12), fallback / np.linalg.norm(fallback, axis=1, keepdims=True))
    w = np.where(np.einsum("vc,vc->v", np.cross(normals, t), bit) < 0, -1.0, 1.0)
    return np.c_[t, w]


def normal_layer(points, face, bary, faces2, n2, t2, detail):
    """Tangent-space normals (n, 3) [0, 1] RGB-encoded: the detailed mesh's smooth normal at the point nearest
    each texel, in the frame of the simplified mesh's interpolated normal and tangent.

    Args:
        detail: (vertices, faces, vertex normals) of the full-resolution mesh.
    """
    import open3d as o3d

    hv, hf, hn = detail
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(hv.astype(np.float32)), o3d.core.Tensor(hf.astype(np.uint32)))
    out = scene.compute_closest_points(o3d.core.Tensor(points.astype(np.float32)))
    prim = out["primitive_ids"].numpy().astype(np.int64)
    puv = out["primitive_uvs"].numpy().astype(np.float64)
    tri = hf[prim]
    w = np.c_[1 - puv[:, 0] - puv[:, 1], puv[:, 0], puv[:, 1]]
    nh = np.einsum("nc,ncd->nd", w, hn[tri])
    nh /= np.maximum(np.linalg.norm(nh, axis=1, keepdims=True), 1e-12)
    corners = faces2[face]
    n = np.einsum("nc,ncd->nd", bary, n2[corners])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    tw = np.einsum("nc,ncd->nd", bary, t2[corners])
    t = tw[:, :3] - n * np.einsum("nc,nc->n", n, tw[:, :3])[:, None]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    sign = np.where(tw[:, 3] < 0, -1.0, 1.0)[:, None]
    b = np.cross(n, t) * sign
    ts = np.stack([np.einsum("nc,nc->n", nh, t), np.einsum("nc,nc->n", nh, b), np.einsum("nc,nc->n", nh, n)], 1)
    ts[:, 2] = np.maximum(ts[:, 2], 0.05)  # never point a normal away from the surface
    ts /= np.linalg.norm(ts, axis=1, keepdims=True)
    return ts * 0.5 + 0.5


def bake(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, gaussians: dict, size: int = 2048,
         photo=None, camera=None, stats: dict | None = None, detail=None):
    """UV-unwrap the mesh and bake a colour texture from the Gaussians, and, given the input photo and its camera,
    from the photo where it shows the surface.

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
    if photo is not None and camera is not None:
        pc, w = photo_layer(vertices, faces, points, nrm, photo, camera)
        gain = match_colours(colours, pc, w)
        colours = np.clip(colours * gain, 0, 1)
        colours = colours * (1 - w[:, None]) + pc * w[:, None]
        if stats is not None:
            stats.update(photo_texels=float((w > 0.5).mean()), colour_gain=[round(float(x), 3) for x in gain])
    image = np.zeros((size * size, 3), np.float64)
    image[texel] = colours
    filled = np.zeros(size * size, bool)
    filled[texel] = True
    image = pad(image.reshape(size, size, 3), filled.reshape(size, size))
    texture = (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)
    if detail is None:
        return v2, faces2, n2, uv, texture, None, None
    t2 = vertex_tangents(v2, faces2, n2, uv)
    nmap = np.zeros((size * size, 3), np.float64)
    nmap[texel] = normal_layer(points, face, bary, faces2, n2, t2, detail)
    nmap = pad(nmap.reshape(size, size, 3), filled.reshape(size, size))
    nmap[~filled.reshape(size, size)] = [0.5, 0.5, 1.0]
    # half the colour texture's size: the relief it carries is softer than colour detail, and it keeps the file small
    import cv2

    nmap = cv2.resize(nmap.astype(np.float32), (size // 2, size // 2), interpolation=cv2.INTER_AREA) * 2 - 1
    nmap /= np.maximum(np.linalg.norm(nmap, axis=2, keepdims=True), 1e-6)
    return v2, faces2, n2, uv, texture, (np.clip(nmap * 0.5 + 0.5, 0, 1) * 255 + 0.5).astype(np.uint8), t2


def write_textured_glb(path: str, vertices, faces, normals, uv, texture: np.ndarray, quality: int = 92,
                       normal_map: np.ndarray | None = None, tangents: np.ndarray | None = None) -> None:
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
    extra_attrs, extra_material = {}, {}
    images = [{"bufferView": img_view, "mimeType": "image/jpeg"}]
    textures = [{"source": 0, "sampler": 0}]
    if normal_map is not None and tangents is not None:
        extra_attrs["TANGENT"] = accessor(np.ascontiguousarray(tangents, np.float32), "VEC4", 5126, 34962)
        nbuf = io.BytesIO()
        Image.fromarray(normal_map).save(nbuf, format="JPEG", quality=95, subsampling=0, optimize=True)
        images.append({"bufferView": add(nbuf.getvalue()), "mimeType": "image/jpeg"})
        textures.append({"source": 1, "sampler": 0})
        extra_material["normalTexture"] = {"index": 1}

    doc = {
        "asset": {"version": "2.0", "generator": "flito"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": tco, **extra_attrs},
                                    "indices": idx, "material": 0}]}],
        "materials": [{"name": "baked", "doubleSided": True, **extra_material,
                       "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                "roughnessFactor": 0.8}}],
        "textures": textures,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": images,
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
