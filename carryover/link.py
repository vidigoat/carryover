"""Links between two reconstructions of one scan.

File format: the `transform.json` of the open data (villa, foundation/volume-registration, schema 1.1 to 1.3): a matrix in x, y, z,
moving -> fixed, plus an optional thin-plate spline (`deformation`) added to it. Both are read; the spline is never dropped silently."""
import glob
import json
import os

import numpy as np

from . import helix

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "links")


class Spline:
    def __init__(self, d):
        if d.get("model") != "thin-plate-spline" or d.get("kernel", "-r") != "-r":
            raise ValueError(f"unknown deformation {d.get('model')} {d.get('kernel')}")
        self.centre, self.scale = np.asarray(d["centre"], float), float(d["scale"])
        self.points = (np.asarray(d["control_points"], float) - self.centre) / self.scale
        self.weights, self.affine = np.asarray(d["weights"], float), np.asarray(d["affine"], float)

    def __call__(self, p, batch=20000):
        from scipy.spatial.distance import cdist
        q = (p.reshape(-1, 3) - self.centre) / self.scale
        o = np.empty_like(q)
        for i in range(0, len(q), batch):
            c = q[i:i + batch]
            o[i:i + batch] = -cdist(c, self.points) @ self.weights + self.affine[0] + c @ self.affine[1:]
        return o.reshape(p.shape)


class Link:
    """Map from volume `src` to volume `dst`, in level-0 voxels, x, y, z order. Call it on an array [..., 3]."""

    def __init__(self, matrix, src, dst, spline=None, back=None, info=None, step=None):
        m = np.asarray(matrix, float)
        if m.shape == (3, 4):
            m = np.vstack([m, [0, 0, 0, 1]])
        if m.shape != (4, 4) or not np.isfinite(m).all() or abs(np.linalg.det(m[:3, :3])) < 1e-9:
            raise ValueError("not an invertible 3x4 or 4x4 affine")
        self.matrix, self.src, self.dst, self.spline, self.back, self.info = m, src, dst, spline, back, info or {}
        self.step = step                                                # (helix, inverse matrix, inverse helix) or None

    def __call__(self, xyz):
        p = np.asarray(xyz, float)
        q = self.smooth(p)
        return q if self.step is None else q + helix.offset(p, self.step[0])

    def smooth(self, p):
        """The link without the once-per-turn step."""
        q = p @ self.matrix[:3, :3].T + self.matrix[:3, 3]
        return q if self.spline is None else q + self.spline(p)

    def near(self, at):
        """A fast version of the link for points around `at`."""
        A, t = self.local(at)
        h = self.step and self.step[0]
        return lambda p: p @ A.T + t + (helix.offset(p, h) if h else 0)

    def flat(self, lo, hi):
        """(A, t) of the affine that equals the whole link over the box lo..hi (x, y, z), or None if the jump runs through it."""
        m = (np.asarray(lo, float) + hi) / 2
        A, t = self.local(m)
        if self.step is None:
            return A, t
        f = helix.flat(self.step[0], lo, hi)
        if f is None:
            return None
        s = np.asarray(self.step[0]["step"], float)
        return A + np.outer(s, f[0]), t + s * (f[1] - f[0] @ m)

    def inverse(self):
        if self.spline is not None and self.back is None:
            raise ValueError(f"link {self.src[:14]} to {self.dst[:14]} bends but its file holds no inverse (schema 1.3 has one)")
        if self.step is None:
            return Link(np.linalg.inv(self.matrix), self.dst, self.src, self.back, self.spline, self.info)
        h, m, j = self.step
        return Link(m, self.dst, self.src, self.back, self.spline, self.info, (j, self.matrix, h))

    def local(self, xyz):
        """(A, t) of the affine that equals the smooth link around one point."""
        if self.spline is None:
            return self.matrix[:3, :3].copy(), self.matrix[:3, 3].copy()
        c, h = np.asarray(xyz, float), 48.0
        A = np.stack([(self.smooth(c + h * e) - self.smooth(c - h * e)) / (2 * h) for e in np.eye(3)], 1)
        return A, self.smooth(c) - A @ c

    @classmethod
    def read(cls, path):
        with open(path) as f:
            d = json.load(f)
        side, info = path.removesuffix(".json") + ".info.json", {}
        if os.path.exists(side):
            with open(side) as f:
                info = json.load(f)
        return cls.parse(d, info.get("moving_volume") or os.path.basename(path), info)

    @classmethod
    def parse(cls, d, name, info=None):
        s = d.get("deformation")
        return cls(d["transformation_matrix"], name, d["fixed_volume"],
                   Spline(s) if s else None, Spline(dict(s["inverse"], model=s["model"], kernel=s["inverse"].get("kernel", "-r"))) if s and s.get("inverse") else None,
                   info or {}, _step(info))


def _step(info):
    s = (info or {}).get("helix")
    return s and (s["forward"], np.asarray(s["inverse"]["matrix"], float), s["inverse"])


class Chain:
    """Several links, applied in order. Same interface as Link."""

    def __init__(self, links):
        self.links = list(links)
        for a, b in zip(self.links, self.links[1:]):
            if a.dst[:14] != b.src[:14]:
                raise ValueError(f"cannot join {a.dst[:14]} to {b.src[:14]}")
        self.src, self.dst = self.links[0].src, self.links[-1].dst
        self.step = next((l.step for l in self.links if l.step), None)
        self.spline = next((l.spline for l in self.links if l.spline), None)
        self.matrix = np.eye(4)
        for l in self.links:
            self.matrix = l.matrix @ self.matrix
        self.info = next((l.info for l in self.links if l.info.get("scroll")), {})

    def __call__(self, xyz):
        for l in self.links:
            xyz = l(xyz)
        return xyz

    def inverse(self):
        return Chain([l.inverse() for l in self.links[::-1]])

    def flat(self, lo, hi):
        return self.local((np.asarray(lo, float) + hi) / 2) if self.step is None else None

    def near(self, at):
        f, c = [], np.asarray(at, float)
        for l in self.links:
            f.append(l.near(c))
            c = l(c)

        def go(p):
            for g in f:
                p = g(p)
            return p
        return go

    def local(self, xyz):
        A, t, c = np.eye(3), np.zeros(3), np.asarray(xyz, float)
        for l in self.links:
            B, u = l.local(c)
            A, t, c = B @ A, B @ t + u, B @ c + u
        return A, t


_all = None


def catalogue():
    """All shipped links, new -> old."""
    global _all
    if _all is None:
        _all = [Link.read(f) for f in sorted(glob.glob(HERE + "/*.json")) if not f.endswith(".info.json")]
    return _all


def _route(links, src, dst):
    """Shortest chain of links from src to dst."""
    todo, seen = [(src, [])], {src}
    while todo:
        at, path = todo.pop(0)
        if at == dst:
            return path[0] if len(path) == 1 else Chain(path)
        for l in links:
            for k in (l, l.inverse()) if l.spline is None or l.back is not None else (l,):
                if k.src[:14] == at and k.dst[:14] not in seen:
                    seen.add(k.dst[:14])
                    todo.append((k.dst[:14], path + [k]))
    return None


def _id(text):
    import re
    m = re.search(r"\d{14}", str(text))
    if not m:
        raise ValueError(f"{text}: no 14-digit volume id")
    return m[0]


def find(src, dst):
    """The link from volume `src` to `dst`. Each is a volume id (14 digits) or any text that contains one.
    If no shipped link joins them, the organisers' links of the same scroll are read from the open data, so work made on a
    fine scan (2.4 um) also reaches the new reconstruction."""
    src, dst = _id(src), _id(dst)
    if src == dst:
        raise ValueError("source and target volume are the same")
    l = _route(catalogue(), src, dst)
    if l is None:
        scroll = next((k.info.get("scroll") for k in catalogue() if {src, dst} & {k.src[:14], k.dst[:14]}), None)
        if scroll:
            from .published import links
            l = _route(catalogue() + links(scroll), src, dst)
    if l is None:
        raise KeyError(f"no link from {src} to {dst}; see `carryover links`, or measure one with `carryover register`")
    return l
