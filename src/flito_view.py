"""
The input picture's camera, and what the model looks like from it.

FLiTo is trained with the picture's camera on the +x axis of the LiTo frame, looking at the origin, z up (the
dataset rotates every object that way). The distance and lens vary from picture to picture, so they are fitted
here: the model's silhouette seen from +x is matched to the picture's cut-out mask. The crop keeps the optical axis
at the centre of the picture (`keep_optical_axis`), so the principal point is the centre.

Used to score generations against the picture (--tries) and to paint the visible surface from the photo.
Everything is NumPy on the CPU.
"""

from __future__ import annotations

import numpy as np

#: World -> camera rotation for a camera on +x looking at the origin, z up: camera x (right) = world +y,
#: camera y (down) = world -z, camera z (forward) = world -x. As in lito.datasets.obj_wdset (R_c2b, transposed).
R_W2C = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])


class Camera:
    """A pinhole camera at (distance, 0, 0) looking at the origin; focal in pixels of a size x size image."""

    def __init__(self, distance: float, focal: float, size: int):
        self.distance, self.focal, self.size = float(distance), float(focal), int(size)

    def scaled(self, size: int) -> "Camera":
        return Camera(self.distance, self.focal * size / self.size, size)

    def project(self, points: np.ndarray):
        """World points (n, 3) -> pixel x, y (n,) (row 0 at the top) and depth along the view (n,)."""
        c = points @ R_W2C.T
        z = c[:, 2] + self.distance
        z_safe = np.where(z > 1e-6, z, 1e-6)
        px = self.focal * c[:, 0] / z_safe + self.size / 2
        py = self.focal * c[:, 1] / z_safe + self.size / 2
        return px, py, z

    def direction(self, points: np.ndarray) -> np.ndarray:
        """Unit vectors from the points towards the camera (n, 3)."""
        d = np.array([self.distance, 0.0, 0.0]) - points
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)

    def as_dict(self):
        return dict(distance=self.distance, focal=self.focal, size=self.size)


def zbuffer(vertices: np.ndarray, faces: np.ndarray, cam: Camera, chunk: int = 50000):
    """Rasterize the mesh from the camera: depth (size, size), inf where empty, and the face seen at each pixel
    (-1 where empty)."""
    size = cam.size
    px, py, z = cam.project(vertices)
    depth = np.full(size * size, np.inf)
    face_at = np.full(size * size, -1, np.int64)
    p = np.stack([px, py], axis=1)
    for start in range(0, len(faces), chunk):
        f = faces[start:start + chunk]
        f = f[(z[f] > 1e-3).all(axis=1)]
        if not len(f):
            continue
        p0, p1, p2 = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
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
        inside = ok & (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not inside.any():
            continue
        zt = z[f]
        # perspective-correct depth: interpolate 1/z
        inv = l0 / zt[tri, 0] + l1 / zt[tri, 1] + l2 / zt[tri, 2]
        pix = (y * size + x)[inside]
        dep = 1.0 / inv[inside]
        fid = (start + tri)[inside]
        # keep the nearest per pixel: sort by depth descending, so the last write (nearest) wins
        order = np.argsort(-dep, kind="stable")
        pix, dep, fid = pix[order], dep[order], fid[order]
        nearer = dep < depth[pix]
        pix, dep, fid = pix[nearer], dep[nearer], fid[nearer]
        depth[pix] = dep
        face_at[pix] = fid
    # faces are keyed into the original face array
    return depth.reshape(size, size), face_at.reshape(size, size)


def splat_points(points: np.ndarray, opacity: np.ndarray, cam: Camera, colours=None, radius: int = 1):
    """A quick view of a point cloud (Gaussian centres): coverage mask (size, size) and, with colours, the colour of
    the nearest opaque point per pixel."""
    size = cam.size
    keep = opacity > 0.2
    px, py, z = cam.project(points[keep])
    xi, yi = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    ok = (xi >= 0) & (xi < size) & (yi >= 0) & (yi < size) & (z > 1e-3)
    xi, yi, z = xi[ok], yi[ok], z[ok]
    mask = np.zeros((size, size), bool)
    mask[yi, xi] = True
    if radius:
        import cv2

        k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    if colours is None:
        return mask, None
    col = np.asarray(colours)[keep][ok]
    image = np.zeros((size * size, 3))
    pix = yi * size + xi
    order = np.argsort(-z, kind="stable")  # far first, nearest written last
    image[pix[order]] = col[order]
    return mask, image.reshape(size, size, 3)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def fit_camera(silhouette_fn, target: np.ndarray, extent: float) -> tuple[Camera, float]:
    """The camera whose view of the model best matches the target mask (size, size bool).

    silhouette_fn(camera) -> bool mask. Searches the field of view (10-60 degrees), and for each, the distance at
    which the silhouette's area matches the target's; then refines both around the best.
    """
    size = target.shape[0]
    area = target.sum()

    def at(fov_deg, distance):
        focal = size / 2 / np.tan(np.radians(fov_deg) / 2)
        cam = Camera(distance, focal, size)
        return cam, iou(silhouette_fn(cam), target)

    def match_area(fov_deg):
        lo, hi = extent * 1.05, extent * 60
        for _ in range(14):
            mid = np.sqrt(lo * hi)
            cam, _ = at(fov_deg, mid)
            if silhouette_fn(cam).sum() > area:
                lo = mid  # too big: move away
            else:
                hi = mid
        return np.sqrt(lo * hi)

    best = (None, -1.0, 0.0, 0.0)
    for fov in (10, 20, 30, 40, 50, 60):
        dist = match_area(fov)
        cam, score = at(fov, dist)
        if score > best[1]:
            best = (cam, score, fov, dist)
    _, score, fov, dist = best
    step_f, step_d = 5.0, 0.04
    for _ in range(4):
        improved = False
        for df, dd in ((step_f, 0), (-step_f, 0), (0, step_d), (0, -step_d)):
            f2, d2 = fov + df, dist * (1 + dd)
            if not 3 <= f2 <= 80:
                continue
            cam, s = at(f2, d2)
            if s > score:
                best, score, fov, dist, improved = (cam, s, f2, d2), s, f2, d2, True
        if not improved:
            step_f, step_d = step_f / 2, step_d / 2
    return best[0], best[1]


def score_gaussians(gs: dict, rgba: np.ndarray, size: int = 256) -> dict:
    """How well a generation matches the picture, seen from the picture's camera.

    Args:
        gs: Gaussian centres xyz_w (n, 3), opacity (n,), rgb (n, 3) [0, 1] display colours.
        rgba: the picture the model saw, (h, w, 4) float [0, 1] straight.

    Returns:
        iou: silhouette overlap after fitting the camera; colour: mean colour difference inside the overlap
        (after matching overall brightness per channel, which differs between Gaussians and photo anyway);
        score: iou - colour, higher is better.
    """
    import cv2

    xyz, op, rgb = np.asarray(gs["xyz_w"], np.float64), np.asarray(gs["opacity"]), np.asarray(gs["rgb"])
    alpha = cv2.resize(rgba[..., 3].astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    target = alpha > 0.5
    cam, fit = fit_camera(lambda c: splat_points(xyz, op, c)[0], target, float(np.linalg.norm(xyz, axis=1).max()))
    mask, image = splat_points(xyz, op, cam, colours=rgb)
    photo = cv2.resize(rgba[..., :3].astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    both = mask & (cv2.erode(target.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    colour = 1.0
    if both.sum() > 100:
        g, p = image[both], photo[both]
        g = g * (np.median(p, axis=0) + 1e-3) / (np.median(g, axis=0) + 1e-3)
        colour = float(np.abs(g - p).mean())
    return dict(iou=round(fit, 4), colour=round(colour, 4), score=round(fit - colour, 4))


def sample_shape(gs: dict, n: int = 20000, seed: int = 0) -> np.ndarray:
    """A fixed-size sample of the opaque Gaussian centres: the generation's shape, for comparing tries."""
    xyz, op = np.asarray(gs["xyz_w"], np.float64), np.asarray(gs["opacity"])
    xyz = xyz[op > 0.2]
    rng = np.random.default_rng(seed)
    return xyz[rng.choice(len(xyz), min(n, len(xyz)), replace=False)]


def shape_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric chamfer distance between two shape samples (mean nearest-neighbour distance, both ways)."""
    from scipy.spatial import cKDTree

    return float(cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def pick_try(view_scores: list, shapes: list, view_margin: float = 0.02) -> tuple[int, list]:
    """Which of several generations to keep.

    Failures (a wing growing from the head, a broken back) are rarely seen from the picture's side, but they make a
    try unlike the others. With three or more tries, keep the one closest in 3D to all the others (symmetric
    chamfer distance between their shapes), among those whose match with the picture is within `view_margin` of
    the best. With two, keep the better match with the picture.

    Returns:
        the index kept, and each try's summed distance to the others (empty with fewer than three).
    """
    from scipy.spatial import cKDTree

    best_view = max(s["score"] for s in view_scores)
    if len(shapes) < 3:
        return int(np.argmax([s["score"] for s in view_scores])), []
    trees = [cKDTree(s) for s in shapes]
    n = len(shapes)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = trees[j].query(shapes[i])[0].mean() + trees[i].query(shapes[j])[0].mean()  # = shape_distance
            dist[i, j] = dist[j, i] = d
    total = dist.sum(axis=1)
    eligible = [i for i in range(n) if view_scores[i]["score"] >= best_view - view_margin]
    return int(min(eligible, key=lambda i: total[i])), [round(float(t), 4) for t in total]
