"""Fit a link to matched points: a matrix, plus the once-per-turn step of some older scans (see helix.py), plus a smooth thin-plate bend.
The last two are used only when points the fit never saw say they help.
The bend is the one of the organisers' format (transform.json 1.3): p' = M p + [1 u] A + sum w_i * -|u - c_i|."""
import numpy as np
from scipy.spatial.distance import cdist

from . import helix

BAND = 512                                                              # held-out unit along z, in voxels
LAMBDAS = 10.0 ** np.arange(-4, 1.6, 0.5)                               # smoothing levels; larger is stiffer


def affine(X, Y, floor=1.5):
    """Robust affine X (moving) -> Y (fixed), both [n, 3] in x, y, z. Returns (matrix 3x4, inlier mask)."""
    g = np.ones(len(X), bool)
    for _ in range(8):
        M = np.linalg.lstsq(np.c_[X, np.ones(len(X))][g], Y[g], rcond=None)[0].T
        e = error(M, None, X, Y)
        n = e < max(floor, 4 * np.median(e[g]))
        if (n == g).all():
            break
        g = n
    return M, g


def spline(X, R, lam):
    """Thin-plate spline through offsets R at X, smoothed by `lam`; the dictionary stored in transform.json."""
    o = X.mean(0)
    s = float(np.linalg.norm(X - o, axis=1).max())
    u = (X - o) / s
    P = np.c_[np.ones(len(u)), u]
    K = np.block([[-cdist(u, u) + lam * np.eye(len(u)), P], [P.T, np.zeros((4, 4))]])
    w = np.linalg.solve(K, np.r_[R, np.zeros((4, 3))])
    return dict(centre=o.tolist(), scale=s, control_points=X.tolist(), weights=w[:-4].tolist(), affine=w[-4:].tolist())


def bend(d, X):
    u = (X - np.array(d["centre"])) / d["scale"]
    return -cdist(u, (np.array(d["control_points"]) - d["centre"]) / d["scale"]) @ np.array(d["weights"]) + np.c_[np.ones(len(u)), u] @ np.array(d["affine"])


def error(M, d, X, Y, h=None):
    q = X @ M[:, :3].T + M[:, 3]
    if h is not None:
        q = q + helix.offset(X, h)
    return np.linalg.norm((q if d is None else q + bend(d, X)) - Y, axis=1)


def fit(X, Y, lam=None, base=None):
    """(matrix, bend or None, inliers). `base` is a (matrix, helix) to build on; without it a robust matrix is fitted.
    Points far from the base, or from a first stiff bend, are left out of the bend."""
    M, h = base or (None, None)
    if M is None:
        M, g = affine(X, Y)
    e = error(M, None, X, Y, h)
    if lam is None:
        return M, None, g if h is None else e < max(1.0, 5 * np.median(e))
    off = Y - (X @ M[:, :3].T + M[:, 3]) - (0 if h is None else helix.offset(X, h))
    g = e < (6 if h is None else 1.0)                                   # with a helix, points at the jump may be on the wrong side
    for _ in range(3):
        d = spline(X[g], off[g], lam)
        e = error(M, d, X, Y, h)
        n = e < max(1.0, 5 * np.median(e[g]))
        if (n == g).all():
            break
        g = n
    return M, spline(X[g], off[g], lam), g


def folds(Y, n=5):
    return np.unique((Y[:, 2] // BAND).astype(int), return_inverse=True)[1] % n


def held_out(X, Y, lam=None, bases=None):
    """Error of every point when its whole z band was left out of the fit."""
    f, e = folds(Y), np.full(len(X), np.nan)
    for i in range(5):
        t = f == i
        if t.any() and (~t).sum() >= 12:
            b = bases[i] if bases else None
            M, d, _ = fit(X[~t], Y[~t], lam, b)
            e[t] = error(M, d, X[t], Y[t], b[1] if b else None)
    return e


def _score(e):
    return np.nanmedian(e), np.nanpercentile(e, 95)


def choose(X, Y):
    """(helix or not, smoothing level or None). Each part must earn its place on held-out bands: the bend has to lower the median and
    not raise the 95th percentile; the helix has to lower the median by a fifth and also the mean (a few places beside the jump end up on
    its wrong side, so its largest errors are about one step). The helix needs enough points, and a step of
    more than a voxel, or it would imitate a smooth bend."""
    f, bases = folds(Y), None
    a = held_out(X, Y)
    m, p = _score(a)
    if len(X) >= 120:
        B = [helix.fit(X[f != i], Y[f != i]) for i in range(5)]
        b = held_out(X, Y, None, B)
        k, q = _score(b)
        if k < 0.8 * m and np.nanmean(b) < np.nanmean(a) and np.median([abs(h["step"][2]) for _, h in B]) > 1:
            m, p, bases = k, q, B
    best = (0.95 * m, None)
    for lam in LAMBDAS[::-1]:
        k, q = _score(held_out(X, Y, lam, bases))
        if q <= p and k < 0.98 * best[0]:
            best = (k, float(lam))
    return bases is not None, best[1]


def solve(X, Y):
    """As `_solve`, on one thread: many small systems run far slower on several."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return _solve(X, Y)


def _solve(X, Y):
    """dict(matrix, bend, helix, back, used) and a report. The reported error is nested: every choice is made again without the held-out
    band, so it cannot flatter itself. It counts every matched point, outliers included."""
    f, e = folds(Y), np.full(len(X), np.nan)
    for i in range(5):
        t = f == i
        if t.any() and (~t).sum() >= 12:
            u, lam = choose(X[~t], Y[~t])
            b = helix.fit(X[~t], Y[~t]) if u else None
            M, d, _ = fit(X[~t], Y[~t], lam, b)
            e[t] = error(M, d, X[t], Y[t], b[1] if b else None)
    a = held_out(X, Y)
    u, lam = choose(X, Y)
    b = helix.fit(X, Y) if u else None
    M, d, g = fit(X, Y, lam, b)
    h, back = b[1] if b else None, None
    if d is not None or h is not None:                                  # turn the fitted map itself round
        Z = X @ M[:, :3].T + M[:, 3] + (0 if h is None else helix.offset(X, h)) + (0 if d is None else bend(d, X))
        if h is None:
            I, j = np.linalg.inv(np.vstack([M, [0, 0, 0, 1]]))[:3], None
        else:
            I, j = helix.fit(Z, X, start=h)
        r = X - (Z @ I[:, :3].T + I[:, 3]) - (0 if j is None else helix.offset(Z, j))
        k = g & (np.linalg.norm(r, axis=1) < 1.0) if h is not None else g
        back = dict(matrix=I, helix=j, bend=None if d is None else spline(Z[k], r[k], 1e-9))
    if d is not None:
        d = dict(model="thin-plate-spline", kernel="-r", regularisation=lam, **d)
        v = (X[g] - d["centre"]) / d["scale"]                           # degrees of freedom, part of the format
        P, m = np.c_[np.ones(len(v)), v], len(v)
        K = np.block([[-cdist(v, v) + lam * np.eye(m), P], [P.T, np.zeros((4, 4))]])
        d["effective_parameters"] = float(3 * np.trace(np.hstack([-cdist(v, v), P]) @ np.linalg.solve(K, np.eye(m + 4))[:, :m]))
    n = np.linalg.norm(X - Y, axis=1)
    s = lambda v: dict(median=round(float(np.nanmedian(v)), 3), p95=round(float(np.nanpercentile(v, 95)), 3))
    return dict(matrix=M, bend=d, helix=h, back=back, used=g), dict(
        points=len(X), used=int(g.sum()), held_out="each 512-slice band predicted without its own points, 5 folds, choices made without them too",
        error=s(e), error_matrix_only=s(a), bend=lam, step_per_turn=None if h is None else round(h["step"][2], 2),
        no_link=dict(median=round(float(np.median(n)), 2), max=round(float(n.max()), 2)),
        moving_z_covered=[float(X[:, 2].min()), float(X[:, 2].max())])
