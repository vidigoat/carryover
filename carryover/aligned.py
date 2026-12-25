"""One scan of a scroll on the voxel grid of its other reconstruction, computed when it is asked for.

    from carryover import aligned
    v = aligned.open("PHerc0814")                    # the new scan in the voxels of the old one
    v[9000:9128, 2600:2728, 2600:2728]               # numpy array in z, y, x; same shape as the old volume

Values are interpolated linearly, or with cubic=True by cubic splines: sharper, and two to five times the computing. A voxel whose place lies outside the other scan is 0, and so is one in its blanked surroundings: the mask is
that of the scan shown. Where the old scan jumps once per turn, every voxel is taken from its own side of the jump: a clean cut, no mixing."""
import itertools
import json

import numpy as np

from . import items, link as links
from .volume import Volume

CHUNK = 128


class Aligned:
    """Level `level` of volume `source` on the grid of volume `grid`. `link` leads from source to grid."""

    def __init__(self, source, grid, link, level=0, cubic=False, cache_mb=256, threads=12):
        self.args, self.order = (source, grid, link, level, cubic, cache_mb, threads), 3 if cubic else 1
        self.grid, self.link, self.level, self.chunks = Volume(grid, level, cache_mb=1), link, level, (CHUNK,) * 3
        self.shape, self.ndim, self.size = self.grid.shape, 3, int(np.prod(self.grid.shape, dtype=np.int64))
        g = 2 ** level
        fine = items._size(link.inverse(), np.array(self.shape)[::-1] * g / 2)          # source voxels per grid voxel, 1 for two scans of one size
        pick = max(0, level + int(round(np.log2(fine))))
        self.source = Volume(source, pick, cache_mb, threads)
        self.dtype, self.map = self.source.dtype, items.Scaled(link, 2 ** pick, g)
        self.cell = CHUNK if level < 2 else CHUNK // 2                    # the bend of a link is straight enough over 256 voxels, not over 4096

    def __reduce__(self):
        return Aligned, self.args

    def __repr__(self):
        return f"<{self.source.name} on the grid of {self.grid.name}, level {self.level}, shape {self.shape}, {self.dtype}>"

    def __len__(self):
        return self.shape[0]

    def __array__(self, *a, **k):
        raise TypeError(f"this is a whole scan of {self.size / 1e9:.0f} billion voxels: take a box first, v[z0:z1, y0:y1, x0:x1]")

    def block(self, lo, hi):
        """Voxels lo..hi (z, y, x). Cut along fixed cells, so a voxel has one value however it is asked for. Outside the grid: 0."""
        lo, hi, c = np.asarray(lo, int), np.asarray(hi, int), self.cell
        out = np.zeros(np.maximum(hi - lo, 0), self.dtype)
        a, b = np.maximum(lo, 0), np.minimum(hi, self.shape)
        if (b <= a).any():
            return out
        for k in itertools.product(*[range(i // c, (j - 1) // c + 1) for i, j in zip(a, b)]):
            k = np.array(k) * c
            u, v = np.maximum(a, k), np.minimum(b, k + c)
            r = items.resample(self.source.block, self.source.shape, self.map, u, v, self.order, (k, k + c))
            if r is not None:
                out[tuple(slice(i, j) for i, j in zip(u - lo, v - lo))] = r
        return out

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        if Ellipsis in key:
            i = key.index(Ellipsis)
            key = key[:i] + (slice(None),) * (4 - len(key)) + key[i + 1:]
        if len(key) > 3:
            raise IndexError(f"too many indices: a scan has 3 axes, {len(key)} given")
        lo, hi, cut = [], [], []
        for k, n in zip(key + (slice(None),) * (3 - len(key)), self.shape):
            if isinstance(k, slice):
                r = range(n)[k]
                a, b = (min(r[0], r[-1]), max(r[0], r[-1]) + 1) if len(r) else (0, 0)
                cut.append(slice(None) if r.step == 1 else (np.array(r, int) - a))
            else:
                a = range(n)[k]                                         # raises IndexError like numpy
                b = a + 1
                cut.append(0)
            lo.append(a)
            hi.append(b)
        o = self.block(lo, hi)
        for d in (2, 1, 0):
            o = o[(slice(None),) * d + (cut[d],)]
        return o


def pair(scroll=None, frame="old", old=None, new=None, link=None):
    """(volume shown, volume whose voxels are used, link between them). `scroll`: name or volume id of a linked scroll. Or give
    `old` and `new` (ids or paths) with a shipped link, or with `link`, a transform.json as `carryover register` writes it."""
    from .published import resolve
    if frame not in ("old", "new"):
        raise ValueError(f"frame {frame!r}: say 'old' (the new scan in old voxels) or 'new' (the old scan in new voxels)")
    if scroll:
        name = scroll.lower().removeprefix("pherc")
        found = [l for l in links.catalogue() if l.info.get("scroll", "").lower().removeprefix("pherc") == name or scroll in (l.src[:14], l.dst[:14])]
        if len(found) != 1:
            raise ValueError(f"{len(found) or 'no'} shipped links for {scroll}; carryover links lists them")
        old, new = old or found[0].dst[:14], new or found[0].src[:14]
    if not (old and new):
        raise ValueError("name a scroll, or give both the old and the new volume")
    if link:
        l = link if hasattr(link, "inverse") else links.Link.read(link)
        fits = [k for k in (l, l.inverse()) if links._id(new) == k.src[:14] and links._id(old) == k.dst[:14]]
        if not fits:
            raise ValueError(f"the link joins {l.src[:14]} and {l.dst[:14]}, not {links._id(new)} and {links._id(old)}")
        l = fits[0]
    else:
        l = links.find(new, old)
    old, new = resolve(old), resolve(new)
    return (new, old, l) if frame == "old" else (old, new, l.inverse())


def open(scroll=None, frame="old", level=0, old=None, new=None, link=None, cubic=False, cache_mb=256, threads=12):
    """The new scan of `scroll` in the voxels of the old one; with frame="new", the old scan in the voxels of the new one."""
    return Aligned(*pair(scroll, frame, old, new, link), level, cubic, cache_mb, threads)


def levels(source, grid, link, cubic=False, cache_mb=256):
    """Every pyramid level that both volumes have, finest first."""
    out = []
    while True:
        try:
            out.append(Aligned(source, grid, link, len(out), cubic, max(cache_mb >> len(out), 16)))
        except FileNotFoundError:
            if not out:
                raise
            return out


def ome(volumes):
    """(multiscales, voxel size in um or None): the scales the grid volume states, with the place of each level written out."""
    import re
    s, name = volumes[0].grid.s, volumes[0].args[1].rstrip("/")
    root = type(s)(name)
    d = json.loads(root.get(".zattrs") or root.get("zarr.json") or "{}")
    d = d.get("attributes", d)
    m = (d.get("ome", d).get("multiscales") or [{}])[0]
    try:
        axes, size = m["axes"], [float(v) for v in m["datasets"][0]["coordinateTransformations"][0]["scale"]]
        if [a["name"] for a in axes] != ["z", "y", "x"] or len(size) != 3:
            raise ValueError
    except (KeyError, IndexError, TypeError, ValueError):
        axes, size = [{"name": a, "type": "space"} for a in "zyx"], [1.0] * 3
    um = re.search(r"-(\d+(?:\.\d+)?)um\b", name.split("/")[-1])
    um = float(um[1]) if um else size[2] if axes[2].get("unit") == "micrometer" else None
    sets = [{"path": str(v.level), "coordinateTransformations": [{"type": "scale", "scale": [q * 2 ** v.level for q in size]},
                                                                {"type": "translation", "translation": [q * (2 ** v.level - 1) / 2 for q in size]}]} for v in volumes]
    return [{"version": "0.4", "axes": axes, "datasets": sets, "type": "mean"}], um
