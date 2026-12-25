"""Does a surface fit a scan? Measured from the CT around the surface itself, without using the link or its landmarks."""
import os

import numpy as np

from .register import cube, shift
from .volume import Volume


def load(d):
    import tifffile
    p = np.stack([tifffile.imread(os.path.join(d, a + ".tif")) for a in "xyz"], -1).astype(float)
    from .items import valid
    return p, valid(p)


def normals(p, ok):
    q = np.where(ok[..., None], p, np.nan)
    n = np.cross(np.gradient(q, axis=1), np.gradient(q, axis=0))
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def residual(before, old, after, new, count=40, seed=0, workers=4):
    """At `count` places of the surface: how far the papyrus of `new` around the moved vertex lies from the papyrus of `old` around the
    original vertex. Returns the offsets (x, y, z) and the part of each across the sheet, in voxels."""
    from concurrent.futures import ThreadPoolExecutor
    (p, a), (q, b) = load(before), load(after)
    if p.shape != q.shape:
        raise ValueError("the two surfaces do not share a grid")
    g = [np.nanmedian(np.linalg.norm(np.diff(np.where(o[..., None], v, np.nan), axis=1), axis=-1)) for v, o in ((p, a), (q, b))]
    if abs(g[1] / g[0] - 1) > 0.05:
        raise ValueError(f"the two scans differ in voxel size (vertex spacing {g[0]:.1f} and {g[1]:.1f} voxels); check needs scans of the same size")
    n = normals(p, a)
    k = np.argwhere(a & b & np.isfinite(n).all(-1))
    k = k[np.random.default_rng(seed).permutation(len(k))[:count]]
    A, B = Volume(old), Volume(new)

    def one(i):
        u, v = p[tuple(i)], q[tuple(i)]
        ru, rv = np.round(u), np.round(v)
        x, y = cube(A, ru[::-1]), cube(B, rv[::-1])
        if x is None or y is None or x.std() < 5:
            return None
        d, h = shift(x, y)
        if h < 12:
            return None
        e = (v - rv) - (u - ru) + d[::-1]                               # vertex error in the new scan
        return (*e, e @ n[tuple(i)])

    with ThreadPoolExecutor(workers) as e:
        r = [t for t in e.map(one, k) if t]
    return np.array(r).reshape(-1, 4), len(k)


def report(r, asked):
    d, c = np.linalg.norm(r[:, :3], axis=1), np.abs(r[:, 3])
    return dict(places_measured=len(r), places_tried=asked, offset_median=round(float(np.median(d)), 2), offset_p95=round(float(np.percentile(d, 95)), 2),
                across_sheet_median=round(float(np.median(c)), 2), across_sheet_over_2px=round(float((c > 2).mean()), 3))


def picture(surfaces, volumes, titles, out, rows=3, size=120, seed=1):
    """Cuts through the sheet, one row per place, one column per (surface, volume) pair. All cuts are centred on the first surface's vertex
    of that place, each in its own volume; the line is the surface."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = [load(s) for s in surfaces]
    V = [Volume(v) for v in volumes]
    ok = np.logical_and.reduce([o for _, o in S])
    m = int(size / 2 / 20) + 2
    k = np.argwhere(ok)
    k = k[(k > m).all(1) & (k < np.array(ok.shape) - m - 1).all(1)]
    k = k[[ok[a - m:a + m + 1, b - m:b + m + 1].all() for a, b in k]]
    if not len(k):
        raise ValueError("no hole-free place on the surface")
    k = k[np.random.default_rng(seed).permutation(len(k))[:rows]]
    f, X = plt.subplots(len(k), len(S), figsize=(3.4 * len(S), 3.4 * len(k)), squeeze=False)
    from scipy import ndimage as ni
    for i, (r, c) in enumerate(k):
        for j, ((p, o), v) in enumerate(zip(S, V)):
            line = p[r - m:r + m + 1, c]                                 # along a grid column
            t = line[m + 1] - line[m - 1]
            t /= np.linalg.norm(t)
            n = normals(p[r - 2:r + 3, c - 2:c + 3], o[r - 2:r + 3, c - 2:c + 3])[2, 2]
            n = n - (n @ t) * t
            n /= np.linalg.norm(n)
            g = np.arange(size) - size / 2
            pts = line[m] + g[:, None, None] * n + g[None, :, None] * t  # rows: across the sheet
            z = pts[..., ::-1]
            lo, hi = np.floor(z.min((0, 1))).astype(int) - 1, np.ceil(z.max((0, 1))).astype(int) + 2
            im = ni.map_coordinates(v.block(lo, hi).astype(np.float32), (z - lo).transpose(2, 0, 1), order=1)
            X[i, j].imshow(im, cmap="gray", vmin=0, vmax=np.percentile(im, 99.5) + 1)
            w = line - line[m]
            X[i, j].plot(w @ t + size / 2, w @ n + size / 2, color="#ff8c1a", lw=1.4)
            X[i, j].set(xlim=(0, size - 1), ylim=(size - 1, 0), xticks=[], yticks=[])
            if i == 0:
                X[i, j].set_title(titles[j], fontsize=11)
    f.tight_layout()
    f.savefig(out, dpi=150)
    plt.close(f)
