"""Read, move and write the formats people already have."""
import json
import os
import shutil

import numpy as np
import tifffile


def _new_dir(out):
    if os.path.exists(os.path.join(out, "x.tif")):
        raise FileExistsError(f"{out} already holds a surface")
    os.makedirs(out, exist_ok=True)


def valid(p):
    """VC3D's rule: a vertex exists when x, y and z are finite and not negative, and z is above 0."""
    return np.isfinite(p).all(-1) & (p >= 0).all(-1) & (p[..., 2] > 0)


def _size(link, at):
    return float(abs(np.linalg.det(link.local(at)[0])) ** (1 / 3))


def unmeasured(link, p, q):
    """Share of the places p, moved to q, that lie at heights where the link was not measured, or at negative coordinates. None if not known."""
    from .link import catalogue
    for l in catalogue():
        if {l.src, l.dst} == {link.src, link.dst} and l.info.get("moving_z_covered"):
            a, b = l.info["moving_z_covered"]
            z = np.atleast_2d(p if link.src == l.src else q)[:, 2]
            return round(float(((z < a - 100) | (z > b + 100) | (np.atleast_2d(q) < 0).any(-1)).mean()), 3)


def surface(src, out, link):
    """tifxyz folder -> tifxyz folder on the same grid. Invalid vertices stay invalid; every other file is copied."""
    raw = [tifffile.imread(os.path.join(src, a + ".tif")) for a in "xyz"]
    p = np.stack(raw, -1).astype(np.float64)
    ok = valid(p)
    if not ok.any():
        raise ValueError(f"{src} has no valid vertex")
    q = np.full(p.shape, -1, np.float32)
    q[ok] = link(p[ok])
    lost = ok & ~valid(q)                                               # moved outside the target's coordinates
    q[lost], ok = -1, ok & ~lost
    if not ok.any():
        raise ValueError(f"{src} lies outside volume {link.dst[:14]}")
    _new_dir(out)
    for f in os.listdir(src):
        if f not in ("x.tif", "y.tif", "z.tif", "meta.json") and os.path.isfile(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), out)
    for i, a in enumerate("xyz"):
        tifffile.imwrite(os.path.join(out, a + ".tif"), q[..., i], compression="zlib")
    meta = {}
    if os.path.exists(os.path.join(src, "meta.json")):
        meta = json.load(open(os.path.join(src, "meta.json")))
    f = _size(link, p[ok].mean(0))                                      # target voxels per source voxel
    if abs(f - 1) > 0.02:                                               # vertex spacing in voxels changes, so does `scale` (grid steps per voxel)
        if "scale" in meta:
            meta["scale"] = [v / f for v in meta["scale"]]
        for k in [k for k in meta if k.startswith("area")]:
            del meta[k]
    meta["bbox"] = [q[ok].min(0).tolist(), q[ok].max(0).tolist()]
    meta["target_volume"] = link.dst
    meta["carryover"] = dict(version=_version(), source_volume=link.src, target_volume=link.dst, matrix_xyz=link.matrix[:3].tolist(), spline=link.spline is not None)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    d = np.linalg.norm(q[ok] - p[ok], axis=1)
    return dict(vertices=int(ok.sum()), median_move_px=float(np.median(d)), max_move_px=float(d.max()), outside_measured=unmeasured(link, p[ok], q[ok]))


def _version():
    from . import __version__
    return __version__


def _json(path):
    with open(path) as f:
        try:
            return json.load(f)
        except ValueError as e:
            raise ValueError(f"{path} is not valid JSON: {e}") from None


def points(src, out, link):
    """VC3D point collections, or an umbilicus file ({control_points: [{x, y, z}]}). Everything but the coordinates is kept."""
    d = _json(src)
    if not isinstance(d, dict):
        d = {}
    n, was, now = 0, [], []
    if "control_points" in d:
        for c in d["control_points"]:
            was.append([c["x"], c["y"], c["z"]])
            now.append(link(was[-1]).tolist())
            c["x"], c["y"], c["z"] = now[-1]
            n += 1
        m = d.get("metadata")
        if isinstance(m, dict):                                         # VC3D rescales by these, so they must not name the old volume
            for k in ("voxelsize_um", "volume_width", "volume_height", "volume_slices"):
                m.pop(k, None)
            if "volume" in m:
                m["volume"] = link.dst
    elif "collections" in d:
        for c in d["collections"].values():
            for q in c.get("points", {}).values():
                was.append(q["p"])
                now.append(link(was[-1]).tolist())
                q["p"] = now[-1]
                n += 1
    else:
        raise ValueError(f"{src}: expected VC3D point collections, a file with 'collections', or an umbilicus, a file with 'control_points'")
    if os.path.exists(out):
        raise FileExistsError(out)
    json.dump(d, open(out, "w"), indent=1)
    return dict(points=n, outside_measured=unmeasured(link, np.array(was), np.array(now)) if n else None)


def resample(read, shape_src, link, lo, hi, order=1, cell=None):
    """Block [lo, hi) of the target grid (z, y, x) from a source volume. `read(lo, hi)` returns source voxels in z, y, x.
    The link is evaluated as one local affine at the block centre; keep blocks at 256 voxels or less when the link bends.
    `cell`: (lo, hi) of a larger block that this one is part of; its affine is used, so the parts fit together exactly."""
    from scipy import ndimage as ni
    lo, hi = np.asarray(lo, int), np.asarray(hi, int)
    a, b = (np.asarray(v, int)[::-1] for v in cell or (lo, hi))
    back, mid = link.inverse(), (a + b - 1) / 2
    A, t = back.flat(a, b - 1) or (None, None)                          # target xyz -> source xyz
    g = None
    if A is None:                                                       # the step runs through the block: place every voxel by itself
        g = back.near(mid)(np.stack(np.meshgrid(*[np.arange(a, b, dtype=float) for a, b in zip(lo, hi)], indexing="ij"), -1)[..., ::-1])[..., ::-1]
    else:
        P = [2, 1, 0]
        A, t = A[np.ix_(P, P)], t[P]
    corners = np.stack(np.meshgrid(*[(lo[d], hi[d] - 1) for d in range(3)], indexing="ij"), -1).reshape(-1, 3)
    c = corners @ A.T + t if g is None else g.reshape(-1, 3)
    more = 8 if order > 1 else 0                                        # a cubic spline looks further than its 4 nearest voxels
    a = np.maximum(np.floor(c.min(0)).astype(int) - 1 - more, 0)
    b = np.minimum(np.ceil(c.max(0)).astype(int) + 2 + more, shape_src)
    if (b <= a).any():
        return None
    s = read(a, b)
    if not s.any():
        return None
    v = s if order == 0 else s.astype(np.float32)
    if g is None:
        put = lambda v, order: ni.affine_transform(v, A, A @ lo + t - a, tuple(hi - lo), order=order, mode="constant", cval=0)
    else:
        put = lambda v, order: ni.map_coordinates(v, np.moveaxis(g - a, -1, 0), order=order, mode="constant", cval=0)
    o = put(v, order)
    if order > 1:                                                       # a spline rings: keep it out of the blanked surroundings
        o[put((s != 0).astype(np.float32), 1) == 0] = 0
    if s.dtype == bool:
        return o >= 0.5
    if order and s.dtype.kind in "ui":
        i = np.iinfo(s.dtype)
        o = np.clip(np.rint(o), i.min, i.max)
    return o.astype(s.dtype)


def _source(src, link):
    """The source array and its voxel size in voxels of the volume it was made on (2 for a prediction run on level 1, and so on)."""
    from . import published
    from .volume import Volume
    v = Volume(src)
    scroll = next((p for p in str(src).split("/") if p.startswith("PHerc")), None) or link.info.get("scroll")
    if not scroll:
        raise ValueError("cannot tell which scroll this is, so not the voxel size of the source either; give --source-scale (1 if it has the full size of its volume)")
    full = Volume(published.volume_key(scroll, link.src[:14])).shape
    f = np.array(full) / v.shape
    k = 2 ** int(round(np.log2(f.mean())))
    if (np.abs(np.array(v.shape) * k - full) > 2 * k).any():
        raise ValueError(f"{src} has shape {v.shape}, which does not match volume {link.src[:14]} {full} at any level; give --source-scale")
    return v, k


class Scaled:
    """A link whose source voxels are `k` times larger than the volume's, and its target voxels `g` times. Voxel centres are aligned as in
    the pyramids of the open data: every level is the mean of 2x2x2 voxels, so voxel i of level n is centred at (i + 1/2) * 2^n - 1/2."""

    def __init__(self, link, k, g=1):
        self.back, self.k, self.g = link.inverse(), k, g

    def inverse(self):
        return self

    def up(self, xyz):
        return np.asarray(xyz, float) * self.g + (self.g - 1) / 2

    def flat(self, lo, hi):                                             # scaled target -> scaled source
        f = self.back.flat(self.up(lo), self.up(hi))
        return f and (f[0] * self.g / self.k, (f[0].sum(1) * (self.g - 1) / 2 + f[1] - (self.k - 1) / 2) / self.k)

    def near(self, xyz):
        f = self.back.near(self.up(xyz))
        return lambda p: (f(self.up(p)) - (self.k - 1) / 2) / self.k


def volume(src, out, link, target, box=None, order=1, chunk=128, levels=5, workers=4, scale=None, log=print):
    """Move a prediction or label volume onto the voxel grid of `target`. `box` = z0 z1 y0 y1 x0 x1 in target voxels, rounded out to chunks."""
    from .volume import Volume, write_ome
    shape = Volume(target).shape
    if link.dst[:14] not in str(target):
        raise ValueError(f"target {target} does not name volume {link.dst[:14]}, which this link leads to")
    v, k = (Volume(src), scale) if scale else _source(src, link)
    lo, hi = (0, 0, 0), shape
    if box:
        lo, hi = np.maximum(box[0::2], 0), np.minimum(box[1::2], shape)
        if (hi <= lo).any():
            raise ValueError(f"box {box} is empty in a target of shape {shape}; the order is z0 z1 y0 y1 x0 x1")
    size = _size(link.inverse(), (np.array(lo) + hi)[::-1] / 2) / k       # source voxels per target voxel
    pick = 0
    while size > 1.5 and order:                                                  # a finer source: read its matching pyramid level, not every 4th voxel
        size, pick = size / 2, pick + 1
    if pick:
        v, k = Volume(src, pick), k * 2 ** pick
    log(f"source {v.shape} at level {pick}, {k} volume voxels per step; target {shape}")
    use = Scaled(link, k)

    def make(a, b):
        r = resample(v.block, v.shape, use, a, b, order)
        return np.zeros(b - a, v.dtype) if r is None else r

    write_ome(out, make, shape, v.dtype, chunk, levels, lo, hi, workers, log=log, reduce="max" if order == 0 or v.dtype == bool else "mean",
              meta={"carryover": dict(version=_version(), source=str(src), source_level=pick, target_volume=link.dst, source_volume=link.src,
                                      matrix_xyz=link.matrix[:3].tolist(), box_zyx=[list(map(int, lo)), list(map(int, hi))], interpolation={0: "nearest", 1: "linear"}.get(order, "cubic"))})
