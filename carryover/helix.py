"""The step that some older reconstructions carry once per turn of the scan.

They were made with a slightly wrong pitch for the helical scan path. Every turn is then stretched a little, and the next turn starts
with a jump of about two voxels along the scroll. The jump sits on a spiral surface: at height z = pitch * (turn + angle / 360).
Model: old = M * new + step * (turn - floor(turn) - 1/2), with turn = z / pitch - sign * angle / 360 - phase.
The scan path has two ends: before its first and after its last full turn there is no jump, only the stretch. `turns` holds those two
numbers, and floor(turn) is kept between them."""
import numpy as np

USUAL = 1054                                                            # slices per turn of the 8.6 um scans; tried beside the best one found
MARGIN = 0.01                                                           # an end must improve the fit by this share


def turn(p, h):
    a = np.arctan2(p[..., 1] - h["centre"][1], p[..., 0] - h["centre"][0]) / (2 * np.pi)
    return p[..., 2] / h["pitch"] - h["sign"] * a - h["phase"]


def saw(p, h):
    u = turn(np.asarray(p, float), h)
    return u - np.clip(np.floor(u), *h.get("turns", (-np.inf, np.inf))) - 0.5


def offset(p, h):
    return saw(p, h)[..., None] * np.asarray(h["step"], float)


def flat(h, lo, hi):
    """(gradient, value at the middle) of the saw over the box lo..hi (x, y, z), or None where that is not good to 0.02 of a turn's step:
    the jump runs through the box, or the axis is near."""
    lo, hi, c = np.asarray(lo, float), np.asarray(hi, float), np.asarray(h["centre"], float)
    m, r = (lo + hi) / 2, np.linalg.norm((hi - lo)[:2]) / 2
    d = m[:2] - c
    if np.linalg.norm(d) < 3 * r + 1 or (d[0] < r and abs(d[1]) < r + 1):              # the angle starts anew at the left of the axis
        return None
    k = np.floor(turn(np.stack(np.meshgrid(*zip(lo, hi), indexing="ij"), -1).reshape(-1, 3), h)).clip(*h.get("turns", (-np.inf, np.inf)))
    if k.min() != k.max():
        return None
    return np.r_[np.array([d[1], -d[0]]) * h["sign"] / (2 * np.pi * (d @ d)), 1 / h["pitch"]], float(saw(m, h))


def _linear(X, Y, h, rounds=5):
    B = np.c_[X / 1e4, np.ones(len(X)), saw(X, h)]
    w = np.ones(len(X))
    for _ in range(rounds):                                             # robust: a few points sit on the wrong side of the jump
        C = np.linalg.lstsq(B * w[:, None], Y * w[:, None], rcond=None)[0]
        e = np.linalg.norm(B @ C - Y, axis=1)
        w = 1 / np.sqrt(1 + (e / 0.3) ** 2)
    return C, e


def _make(q, sign):
    return dict(pitch=q[0] * 1e3, centre=[q[1] * 1e3, q[2] * 1e3], phase=float(q[3] % 1), sign=sign)


def fit(X, Y, pitches=(300, 3000), start=None):
    """(matrix 3x4, helix). `start` is a helix fitted on more or other points of the same pair, to skip the search."""
    from scipy.optimize import minimize
    cost = lambda q, s: float(np.log1p((_linear(X, Y, _make(q, s), 3)[1] / 0.3) ** 2).mean())
    if start is None:
        B = np.c_[X / 1e4, np.ones(len(X))]
        r = (Y - B @ np.linalg.lstsq(B, Y, rcond=None)[0])[:, 2].clip(-3, 3)
        c, best = X[:, :2].mean(0), []
        a = np.arctan2(X[:, 1] - c[1], X[:, 0] - c[0])
        for s in (1, -1):
            for P in np.exp(np.arange(np.log(pitches[0]), np.log(pitches[1]), 0.004)):
                t = 2 * np.pi * X[:, 2] / P - s * a
                b = np.c_[np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t), np.ones(len(X))]
                k = np.linalg.lstsq(b, r, rcond=None)[0]
                best.append((float(((r - b @ k) ** 2).mean()), s, P))
        _, s, P = min(best)
        Q = [min(([p / 1e3, c[0] / 1e3, c[1] / 1e3, f] for f in np.arange(0, 1, 0.05)), key=lambda q: cost(q, s)) for p in {P, USUAL}]
    else:
        s, Q = start["sign"], [[start["pitch"] / 1e3, start["centre"][0] / 1e3, start["centre"][1] / 1e3, start["phase"]]]
    ends = []
    for q in Q:
        for size in (1.0, 0.3):
            S = np.array([q] * 5) + size * np.r_[np.zeros((1, 4)), np.diag([0.004, 0.4, 0.4, 0.05])]
            m = minimize(cost, q, args=(s,), method="Nelder-Mead", options=dict(initial_simplex=S, maxiter=300, xatol=1e-5, fatol=1e-6))
            q = m.x
        ends.append((m.fun, list(q)))
    q0 = min(ends)[1]
    h = _make(q0, s)
    k = np.floor(turn(X, h))
    loss = lambda t: float(np.log1p((_linear(X, Y, dict(h, turns=t))[1] / 0.3) ** 2).mean())
    lo, hi = int(k.min()), int(k.max())
    for side in (0, 1):                                                 # does the first or last jump really happen?
        t = [(loss([lo + i, hi] if side == 0 else [lo, hi - i]) * (1 + MARGIN * i), i) for i in range(3) if hi - lo > 2 * i]
        i = min(t)[1]
        lo, hi = (lo + i, hi) if side == 0 else (lo, hi - i)
    h["turns"] = [lo if lo > k.min() else -9999, hi if hi < k.max() else 9999]   # 9999: no end seen
    C, _ = _linear(X, Y, h)
    h["step"] = C[4].tolist()
    return np.c_[C[:3].T / 1e4, C[3]], h


def error(M, h, X, Y):
    return np.linalg.norm(X @ M[:, :3].T + M[:, 3] + offset(X, h) - Y, axis=1)
