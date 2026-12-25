"""Measure the link between two reconstructions of one scan from the CT itself: phase correlation of raw blocks, then a held-out fit."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import __version__, fit
from .volume import Volume

N = 96
_w = np.hanning(N)
_W = (_w[:, None, None] * _w[None, :, None] * _w[None, None, :]).astype(np.float32)
_k = np.fft.fftfreq(N)[:, None, None] ** 2 + np.fft.fftfreq(N)[None, :, None] ** 2 + np.fft.rfftfreq(N)[None, None, :] ** 2
_G = np.exp(-_k / (2 * 0.18 ** 2))
_I = np.indices((N, N, N))


def shift(a, b):
    """d (z, y, x; sub-pixel) and peak height such that a(x) = b(x - d). Height is in standard deviations of the rest of the map."""
    f = np.fft.rfftn((a - a.mean()) * _W) * np.conj(np.fft.rfftn((b - b.mean()) * _W))
    f = f / (np.abs(f) + 1e-6) * _G
    c = np.fft.irfftn(f, a.shape, axes=(0, 1, 2))
    i = np.unravel_index(c.argmax(), c.shape)
    d = []
    for x in range(3):
        v = [c[tuple((i[y] + (o if y == x else 0)) % N for y in range(3))] for o in (-1, 0, 1)]
        q = v[0] - 2 * v[1] + v[2]
        d.append((i[x] - N if i[x] > N // 2 else i[x]) + (0.5 * (v[0] - v[2]) / q if q else 0))
    far = np.max([np.minimum((_I[x] - i[x]) % N, (i[x] - _I[x]) % N) for x in range(3)], 0) > 4
    return np.array(d), float(c.max() / (c[far].std() + 1e-12))


def cube(v, q):
    lo = np.asarray(q, int) - N // 2
    if (lo < 0).any() or (lo + N > np.array(v.shape)).any():
        return None
    try:
        return v.block(lo, lo + N).astype(np.float32)
    except ValueError as e:                                             # a damaged chunk: skip the point, keep going
        print("skipped:", e)
        return None


def coarse(old, new, level=3):
    """Shift line z -> new - old, from a low resolution level."""
    A, B, s, L = Volume(old, level), Volume(new, level), 2 ** level, []
    for f in np.linspace(0.08, 0.92, 9):
        for y, x in ((0.5, 0.5), (0.65, 0.6), (0.35, 0.4)):
            q = (np.array([f, y, x]) * A.shape).astype(int)
            a, b = cube(A, q), cube(B, q)
            if a is None or b is None or a.std() < 8:
                continue
            d, p = shift(a, b)
            if p > 12:
                L.append((q[0] * s, *(-d * s)))
    if len(L) < 3:
        raise RuntimeError("the two volumes do not match at low resolution")
    L, best = np.array(L), (-1, 0, 0)
    for i in range(len(L)):
        for j in range(i):
            if abs(L[i, 0] - L[j, 0]) > 1000:
                k = (L[i, 1] - L[j, 1]) / (L[i, 0] - L[j, 0])
                n = (np.abs(L[:, 1] - L[i, 1] - k * (L[:, 0] - L[i, 0])) < 6).sum()
                if abs(k) < 0.02 and n > best[0]:
                    best = (n, k, L[i, 1] - k * L[i, 0])
    return best[1], best[2], np.median(L[:, 2]), np.median(L[:, 3])


def _papyrus(path, bands, n, rng, level=5):
    """Per z band, up to n random points (level 0, z, y, x) with papyrus around them, from a small copy of the volume."""
    from scipy import ndimage as ni
    v = Volume(path, level)
    m = ni.uniform_filter((v.block((0, 0, 0), v.shape) > 0).astype(np.float32), 3)
    out, s = [], 2 ** level
    for a, b in zip(np.linspace(2, m.shape[0] - 2, bands + 1)[:-1], np.linspace(2, m.shape[0] - 2, bands + 1)[1:]):
        z = int((a + b) / 2)
        k = np.argwhere(m[z] > 0.85)
        k = k[rng.permutation(len(k))[:n]]
        out.append([(int((z + 0.5) * s), int((y + 0.5) * s), int((x + 0.5) * s)) for y, x in k])
    return out


def measure(old, new, bands=40, per_band=5, workers=3, seed=0, log=print):
    """Matched points (moving = new, fixed = old), x, y, z."""
    k, c, my, mx = coarse(old, new)
    log(f"coarse: z shift = {k:.5f} z {c:+.1f}")
    A, B = Volume(old, 0), Volume(new, 0)
    J = _papyrus(old, bands, per_band * 2, np.random.default_rng(seed))

    def one(q):
        a = cube(A, q)
        if a is None or a.std() < 12 or (a > 0).mean() < 0.5:
            return None
        g = np.round([k * q[0] + c, my, mx]).astype(int)
        for _ in range(2):                                              # second pass is centred on the first
            b = cube(B, np.array(q) + g)
            if b is None:
                return None
            d, p = shift(a, b)
            if np.abs(d).max() > 12:
                return None
            at, g = np.array(q) + g - d, g - np.round(d).astype(int)
        return (*q, *at, p)

    def band(points):
        got = []
        for q in points:
            r = one(q)
            if r and r[6] > 15:
                got.append(r)
            if len(got) == per_band:
                break
        return got

    with ThreadPoolExecutor(workers) as e:
        T = np.array([r for g in e.map(band, J) for r in g])
    if len(T) < 15:
        raise RuntimeError(f"only {len(T)} matched points; try more bands")
    return T[:, [5, 4, 3]], T[:, [2, 1, 0]]


def document(X, Y, old, new):
    """(transform, report): the transform.json content, valid under the organisers' schema, and what it cannot hold: our error report and
    the once-per-turn step. Without the step the transform is still the best smooth link."""
    m, s = fit.solve(X, Y)
    old, new = (v.rstrip("/").split("/")[-1] for v in (old, new))
    d, k = m["bend"], m["used"] if m["bend"] else np.ones(len(X), bool)  # with a bend the landmarks are its control points
    t = dict(schema_version="1.3.0" if d else "1.1.0", fixed_volume=old, transformation_matrix=m["matrix"].tolist(),
             fixed_landmarks=Y[k].tolist(), moving_landmarks=X[k].tolist(),
             fit=dict(method="landmark-fit", model="affine12+thin-plate-spline" if d else "affine12", selection="auto", landmark_pairs=int(k.sum())))
    if d:
        t["deformation"] = dict(d, inverse=m["back"]["bend"])
    r = dict(moving_volume=new, fixed_volume=old, made_by=f"carryover {__version__}", landmarks=f"phase correlation of {N}^3 raw CT blocks at level 0", **s)
    if m["helix"]:
        r["helix"] = dict(forward=m["helix"], inverse=dict(m["back"]["helix"], matrix=m["back"]["matrix"].tolist()))
    return t, r


def save(path, transform, report):
    """Write the transform, and the report beside it as NAME.info.json."""
    import json
    with open(path, "w") as f:
        json.dump(transform, f)
    with open(path.removesuffix(".json") + ".info.json", "w") as f:
        json.dump(report, f, indent=1)
