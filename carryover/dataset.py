"""Training pieces for ink models: flat layers of the new scan, with the published ink label of the same surface on the same pixels.
Writes the folder layout of villa's `vesuvius.ink_detection` (flat mode). The dataset card is docs/dataset.md."""
import glob
import gzip
import io
import json
import os
import re
import shutil
import struct
import tempfile

import numcodecs
import numpy as np
import tifffile

from . import check, fit, helix, items, link, published
from .volume import BUCKET, Volume, _http

KINDS = {
    "reviewed": "annotation, republished by the organisers after a review; how much of it was drawn by hand is not stated",
    "model, finer scan": "output of an ink model that read a finer scan; not a human reading",
    "model, old scan": "output of an ink model that read the old scan at the same voxel size; not a human reading",
    "model, new scan": "output of an ink model that read this new scan; says nothing the layers do not",
}


# what is published

def metadata():
    b = _http(BUCKET + "metadata.json")
    return json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)["samples"]


def _um(name):
    return float(re.search(r"-([\d.]+)um", name)[1])


def _path(e):
    return e["origins"][0]["path"]


def labels(segment, volumes, new):
    """Every ink label and ink map of a segment, best first. `volumes`: id -> volume name."""
    out = []
    for e in segment["data"]:
        v = (e.get("parameters") or {}).get("target_volume")
        if e["type"] not in ("ink-labels", "ink-detection") or v not in volumes or re.search(r"-L\d-", _path(e).split("/")[-1]):
            continue                                                    # maps made on a coarser render of a scan are left out
        d = dict(key=_path(e), volume=v, um=_um(volumes[v]))
        if e["type"] == "ink-labels":
            q = e["properties"]
            d.update(kind="reviewed", arrays=q["arrays"], label_set=q["label_set"], annotated_on=q.get("annotated_on"), transferred=q["registration"] != "native")
            rank = d["transferred"]
        else:
            d["model"] = re.sub(r".*?\d{14}-(\d{14})-(.*?)-tile.*", r"\2", d["key"].split("/")[-1])
            d["kind"] = "model, new scan" if v == new else "model, finer scan" if d["um"] < 5 else "model, old scan"
            rank = 1 + list(KINDS).index(d["kind"]) + (0 if re.search("canon|reader-v4", d["model"]) else 0.5)
        out.append((rank, d["key"], d))
    return [d for _, _, d in sorted(out, key=lambda t: t[:2])]


def pieces(scroll, meta=None):
    """[(segment record, its labels)] of a scroll that has a new scan."""
    new, _ = _scans(scroll)
    s = (meta or metadata()).get(scroll, {})
    volumes = {k.split("/")[2][:14]: k.split("/")[2] for k in published.folders(f"{scroll}/volumes/")}
    p = [(g, labels(g, volumes, new)) for g in (s.get("segments") or {}).values()]
    return sorted([t for t in p if t[1]], key=lambda t: (list(KINDS).index(t[1][0]["kind"]), t[0]["long_id"]))


def _scans(scroll):
    l = [l for l in link.catalogue() if l.info.get("scroll") == scroll]
    if not l:
        raise ValueError(f"unknown scroll {scroll}; linked scrolls: {', '.join(sorted({l.info['scroll'] for l in link.catalogue()}))}")
    return l[0].src[:14], l[0].dst[:14]


# canvas and grid

def grid(pixel, pixels, nodes):
    """Pixel index on a flattened image of `pixels` -> index on a grid of `nodes`, along one axis. This is the rule of vc_render_tifxyz, which
    made the published layers and labels: the middle pixel sits on node nodes / 2, not on the middle of the first and last node."""
    return (np.asarray(pixel) - 0.5 * (pixels - 1)) * nodes / pixels + nodes / 2


def _average(a, lo, hi, f):
    """Mean over the area of output pixels lo..hi-1 along axis 0, each `f` source pixels long. a holds source pixels from `lo * f` rounded down."""
    c = np.concatenate([np.zeros((1, *a.shape[1:])), np.cumsum(a, 0, dtype=np.float64)])
    e = np.clip(np.arange(lo, hi + 1) * f - int(lo * f), 0, len(a))
    i = np.minimum(e.astype(int), len(a) - 1)
    return np.diff(c[i] + (c[i + 1] - c[i]) * (e - i)[:, None], axis=0) / f


def window(label, box, size, rows=128):
    """Region (y0, y1, x0, x1) of a label on an output canvas of `size`, area-averaged, 0 to 1. Both canvases cover the same surface."""
    y0, y1, x0, x1 = box
    f, g = label.shape[0] / size[0], label.shape[1] / size[1]
    top = {"u1": 255, "u2": 65535}.get(np.dtype(label.dtype).str[1:], 1)
    out = []
    for a in range(y0, y1, rows):                                       # in strips: a whole fine label would take gigabytes
        b = min(a + rows, y1)
        s = label[int(a * f):min(int(np.ceil(b * f)) + 1, label.shape[0]), int(x0 * g):min(int(np.ceil(x1 * g)) + 1, label.shape[1])]
        out.append((_average(_average(s, a, b, f).T, x0, x1, g).T / top).astype(np.float32))
    return np.concatenate(out)


# label files

class Tif:
    """A big ink map; only the strips or tiles a window needs are decoded."""

    def __init__(self, data):
        self.p = tifffile.TiffFile(io.BytesIO(data)).pages[0]
        self.data, self.shape, self.dtype = data, self.p.shape[:2], self.p.dtype
        self.h, self.w = (self.p.tilelength, self.p.tilewidth) if self.p.is_tiled else (self.p.rowsperstrip, self.shape[1])

    def block(self, i, j):
        k = i * -(-self.shape[1] // self.w) + j
        o, n = self.p.dataoffsets[k], self.p.databytecounts[k]
        d = self.p.decode(self.data[o:o + n], k)[0] if n else None
        return None if d is None else d[0][..., 0]

    def __getitem__(self, at):
        return _assemble(self, at)


class Shards:
    """A 2-D zarr v3 array of the published label sets: sharded, blosc inside, index at the end."""

    def __init__(self, key, get=None):
        self.get = get or (lambda k: _http(BUCKET + k))
        m = json.loads(self.get(key + "/zarr.json"))
        c = m["codecs"][0]
        if c["name"] != "sharding_indexed" or [q["name"] for q in c["configuration"]["codecs"]] != ["bytes", "blosc"]:
            raise ValueError(f"{key}: not a label array this version can read")
        self.key, self.shape, self.dtype, self.seen = key, tuple(m["shape"]), np.dtype(m["data_type"]), {}
        self.h, self.w = c["configuration"]["chunk_shape"]
        self.per = [a // b for a, b in zip(m["chunk_grid"]["configuration"]["chunk_shape"], (self.h, self.w))]

    def block(self, i, j):
        s = i // self.per[0], j // self.per[1]
        if s not in self.seen:
            b = self.get(f"{self.key}/c/{s[0]}/{s[1]}")
            self.seen[s] = b
        b = self.seen[s]
        if b is None:
            return None
        n = self.per[0] * self.per[1] * 16
        k = (i % self.per[0]) * self.per[1] + j % self.per[1]
        o, size = struct.unpack_from("<QQ", b, len(b) - 4 - n + 16 * k)
        return None if o == 2 ** 64 - 1 else np.frombuffer(numcodecs.Blosc().decode(b[o:o + size]), self.dtype).reshape(self.h, self.w)

    def __getitem__(self, at):
        return _assemble(self, at)


def _assemble(a, at):
    y, x = at
    out = np.zeros((y.stop - y.start, x.stop - x.start), a.dtype)
    for i in range(y.start // a.h, (y.stop - 1) // a.h + 1):
        for j in range(x.start // a.w, (x.stop - 1) // a.w + 1):
            d = a.block(i, j)
            if d is not None:
                u, v = max(i * a.h, y.start), max(j * a.w, x.start)
                d = d[u - i * a.h:y.stop - i * a.h, v - j * a.w:x.stop - j * a.w]
                out[u - y.start:u - y.start + d.shape[0], v - x.start:v - x.start + d.shape[1]] = d
    return out


# layers

def normals(p, ok):
    """Unit normals at the nodes, d(position)/d(column) x d(position)/d(row), lightly smoothed; nodes at an edge take their neighbours' normal."""
    from scipy import ndimage as ni
    with np.errstate(all="ignore"):
        n = np.nan_to_num(check.normals(p, ok))
    n = np.stack([ni.gaussian_filter(n[..., k], 1.0, truncate=3) for k in range(3)], -1)
    s = np.linalg.norm(n, axis=-1)
    return n / np.maximum(s, 1e-9)[..., None], ok & (s > 1e-3)


def patch(p, n, ok, gy, gx):
    """Positions, normals and validity at grid indices gy x gx, bilinear. A pixel is valid when the four nodes around it are."""
    H, W = ok.shape
    i, j = np.clip(np.floor(gy).astype(int), 0, H - 2), np.clip(np.floor(gx).astype(int), 0, W - 2)
    a, b, I, J = (gy - i)[:, None, None], (gx - j)[None, :, None], i[:, None], j[None]
    v = ok[I, J] & ok[I + 1, J] & ok[I, J + 1] & ok[I + 1, J + 1] & ((gy >= 0) & (gy <= H - 1))[:, None] & ((gx >= 0) & (gx <= W - 1))[None]

    def f(q):
        return (q[I, J] * (1 - b) + q[I, J + 1] * b) * (1 - a) + (q[I + 1, J] * (1 - b) + q[I + 1, J + 1] * b) * a
    x, m = f(np.where(ok[..., None], p, 0)), f(n)
    return x, m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9), v


class Chunks:
    """The chunks of a volume that a surface touches, read in groups: neighbours in one shard come with one request."""

    def __init__(self, volume, keep=2000):
        self.v, self.keep, self.have = volume, keep, {}

    def need(self, keys):
        from concurrent.futures import ThreadPoolExecutor
        v = self.v
        keys = {k for k in keys if min(k) >= 0 and all(a * c < s for a, c, s in zip(k, v.chunks, v.shape))}
        if len(self.have) > self.keep:
            self.have = {k: c for k, c in list(self.have.items())[-self.keep // 2:] + [(k, self.have[k]) for k in keys & self.have.keys()]}
        todo = sorted(keys - self.have.keys())
        with ThreadPoolExecutor(v.threads) as e:
            if not v.sharded:
                self.have.update(zip(todo, e.map(v._chunk, todo)))
                return
            by, jobs = {}, []
            for k in todo:
                by.setdefault(tuple(a // n for a, n in zip(k, v.per)), []).append(k)
            for (s, ks), t in zip(by.items(), e.map(v._shard, by)):
                r = []
                for k in ks:
                    o, n = (2 ** 64 - 1, 0) if t is None else map(int, t[tuple(a % m for a, m in zip(k, v.per))])
                    if o == 2 ** 64 - 1:
                        self.have[k] = None
                    else:
                        r.append((o, n, k))
                run = []
                for q in sorted(r):                                     # a gap below 128 kB costs less than another request
                    if run and (q[0] - run[-1][0] - run[-1][1] > 2 ** 17 or q[0] - run[0][0] > 2 ** 23):
                        jobs.append((s, run))
                        run = []
                    run.append(q)
                jobs += [(s, run)] if run else []

            def read(job):
                s, run = job
                a, b = run[0][0], run[-1][0] + run[-1][1]
                d = v.s.get("c/" + "/".join(map(str, s)), f"{a}-{b - 1}")
                for o, n, k in run:
                    self.have[k] = np.frombuffer(v.dec(d[o - a:o - a + n], int(np.prod(v.chunks)) * v.dtype.itemsize), v.dtype).reshape(v.chunks)
            list(e.map(read, jobs))

    def touched(self, q):
        """(chunks that linear interpolation at q [3, ...] (z, y, x) uses, the lowest chunk, one past the highest)"""
        c = np.array(self.v.chunks)
        near = [np.floor(q.reshape(3, -1) + d).astype(int) // c[:, None] for d in (0, 1)]
        a, b = near[0].min(1), near[1].max(1) + 1
        if np.prod((b - a) * c) > 6e7:                                  # too much for one block
            return None, a, b
        w = np.zeros(b - a, bool)
        for u in np.ndindex(2, 2, 2):
            w[tuple(near[u[d]][d] - a[d] for d in range(3))] = True
        return [tuple(int(t) for t in k + a) for k in np.argwhere(w)], a, b

    def sample(self, q):
        """Linear interpolation at q. None if the points span too much for one block."""
        from scipy import ndimage as ni
        c = np.array(self.v.chunks)
        keys, a, b = self.touched(q)
        if keys is None:
            return None
        self.need(keys)
        s = np.zeros((b - a) * c, np.float32)
        for k in keys:
            t = self.have.get(k)
            if t is not None:
                o = (np.array(k) - a) * c
                s[tuple(slice(i, i + n) for i, n in zip(o, c))] = t
        return np.rint(ni.map_coordinates(s, q - (a * c)[:, None, None, None], order=1, prefilter=False)).astype(np.uint8)


def render(volume, p, n, ok, size, box, layers, out, valid, tile=128, log=None):
    """Fill out[layers, h, w] and valid[h, w] for region `box` of a canvas of `size`. Layer k lies k - layers // 2 voxels along -n: in front of
    the sheet, towards the reader, as in the published layers."""
    y0, y1, x0, x1 = box
    off = np.arange(layers) - (layers - 1) / 2
    ch = Chunks(volume)

    def points(q, m, v):                                                # z, y, x of every layer at the valid pixels
        return np.moveaxis((q[v][:, None] - m[v][:, None] * off[None, :, None])[..., ::-1], -1, 0)[..., None]

    def one(q, m, v, o):
        if not v.any():
            return
        r = ch.sample(points(q, m, v))
        if r is not None:
            o[:, v] = r[..., 0].T
        elif min(v.shape) < 16:                                         # the trace jumps here
            v[:] = False
        else:
            h, w = v.shape[0] // 2, v.shape[1] // 2
            for z in np.s_[:h, :w], np.s_[:h, w:], np.s_[h:, :w], np.s_[h:, w:]:
                one(q[z], m[z], v[z], o[(slice(None), *z)])

    def cut(a, b):
        y, x = np.arange(a, min(a + tile, y1)), np.arange(b, min(b + tile, x1))
        return patch(p, n, ok, grid(y, size[0], p.shape[0]), grid(x, size[1], p.shape[1]))

    for a in range(y0, y1, 4 * tile):
        for b in range(x0, x1, 4 * tile):
            group = [(i, j, *cut(i, j)) for i in range(a, min(a + 4 * tile, y1), tile) for j in range(b, min(b + 4 * tile, x1), tile)]
            ch.need(k for _, _, q, m, v in group if v.any() for k in ch.touched(points(q, m, v))[0] or ())
            for i, j, q, m, v in group:
                o = np.zeros((layers, *v.shape), np.uint8)
                one(q, m, v, o)
                z = np.s_[i - y0:i - y0 + v.shape[0], j - x0:j - x0 + v.shape[1]]
                out[(slice(None), *z)], valid[z] = o, v & (o[layers // 2] > 0)
        if log:
            log(f"{min(a + 4 * tile, y1) - y0} of {y1 - y0} rows")


# files

def _zarr(path, arrays, um, **attrs):
    """zarr v2 group of uint8 arrays, each a pyramid level: planes in one chunk, 128 x 128 wide. arrays: [(shape, plane or None, data)]."""
    codec = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE)
    ax = [dict(name=a, type="space", unit="micrometer") for a in "zyx"]
    ds = [dict(path=str(l), coordinateTransformations=[dict(type="scale", scale=[um, um * 2 ** l, um * 2 ** l])]) for l in range(len(arrays))]
    os.makedirs(path)
    json.dump(dict(zarr_format=2), open(f"{path}/.zgroup", "w"))
    json.dump(dict(multiscales=[dict(version="0.4", name=os.path.basename(path)[:-5], axes=ax, datasets=ds)], **attrs), open(f"{path}/.zattrs", "w"), indent=1)
    for l, (shape, plane, d) in enumerate(arrays):
        os.makedirs(f"{path}/{l}")
        chunk = (shape[0], 128, 128)
        json.dump(dict(zarr_format=2, shape=list(shape), chunks=list(chunk), dtype="|u1", compressor=codec.get_config(), fill_value=0, order="C", filters=None,
                       dimension_separator="/"), open(f"{path}/{l}/.zarray", "w"))
        for i in range(0, shape[1], 128):
            for j in range(0, shape[2], 128):
                t = d[..., i:i + 128, j:j + 128]
                if t.any():
                    c = np.zeros(chunk, np.uint8)
                    c[slice(None) if plane is None else slice(plane, plane + 1), :t.shape[-2], :t.shape[-1]] = t
                    os.makedirs(f"{path}/{l}/0/{i // 128}", exist_ok=True)
                    with open(f"{path}/{l}/0/{i // 128}/{j // 128}", "wb") as h:
                        h.write(codec.encode(c))


def write_label(path, mask, um):
    """villa's label layout: 65 planes with the label in plane 32, six levels, every second pixel per level. `path` ends in .zarr; a .tif goes beside it."""
    a = np.where(mask, 255, 0).astype(np.uint8)
    _zarr(path, [((65, *a[::2 ** l, ::2 ** l].shape), 32, a[::2 ** l, ::2 ** l]) for l in range(6)], um)
    tifffile.imwrite(path[:-5] + ".tif", a, compression="zlib")


# quality

def link_error(new, old, xyz, near=600):
    """Held-out error of the link's own landmarks within `near` voxels of the piece: each predicted by a fit without its 512-slice band."""
    from scipy.spatial import cKDTree
    f = [g for g in glob.glob(f"{link.HERE}/*_{new}-to-{old}.json")][0]
    d, i = json.load(open(f)), link.Link.read(f).info
    x, y, b = np.array(d["moving_landmarks"]), np.array(d["fixed_landmarks"]), i.get("bend")
    base = None
    if i.get("helix"):
        k = fit.folds(y)
        base = [helix.fit(x[k != j], y[k != j]) for j in range(5)]
    e = fit.held_out(x, y, b if isinstance(b, float) else None, base)
    e = e[(cKDTree(xyz).query(y)[0] < near) & np.isfinite(e)]
    r = dict(whole_link_median=i["error"]["median"], landmarks_near=len(e))
    return dict(r, median=round(float(np.median(e)), 3), p95=round(float(np.percentile(e, 95)), 3)) if len(e) >= 3 else r


def label_shift(key, name_um, size, box, layers, valid, um, count=12, w=256):
    """The picture the label was made on (published layers `key`) against the new layers, in up to `count` windows: how far apart in the plane, pixels."""
    from scipy import ndimage as ni
    full = Volume(key, 0).shape
    level = max(0, int(round(np.log2(full[1] / size[0]))))
    v = Volume(key, level) if level else Volume(key, 0)
    f, (y0, y1, x0, x1) = [full[d + 1] / 2 ** level / size[d] for d in (0, 1)], box
    at = [(i, j) for i in range(0, y1 - y0 - w + 1, 64) for j in range(0, x1 - x0 - w + 1, 64) if valid[i:i + w:8, j:j + w:8].mean() > 0.98]
    H, mid, r = np.outer(np.hanning(w), np.hanning(w)), layers.shape[0] // 2, []
    half = max(0.5, 2.5 * um / (name_um * full[0] / v.shape[0]))        # five layers of the new stack
    z = np.abs(np.arange(v.shape[0]) - (v.shape[0] - 1) / 2) <= half
    for k in np.random.default_rng(0).permutation(len(at))[:count]:
        c = [((o + i + 0.5) * g - 0.5) for o, i, g in zip((y0, x0), at[k], f)]
        lo, n = [int(t) - 1 for t in c], [int(w * g) + 4 for g in f]
        s = v.block((int(z.argmax()), *lo), (int(z.argmax() + z.sum()), lo[0] + n[0], lo[1] + n[1])).mean(0)
        a = ni.map_coordinates(s, np.meshgrid(*[np.arange(w) * g + t - o for g, t, o in zip(f, c, lo)], indexing="ij"), order=1)
        b = layers[mid - 2:mid + 3, at[k][0]:at[k][0] + w, at[k][1]:at[k][1] + w].mean(0)
        if a.std() < 2 or b.std() < 2:
            continue
        q = np.fft.rfft2((a - a.mean()) * H) * np.conj(np.fft.rfft2((b - b.mean()) * H))
        q = np.fft.irfft2(q / (np.abs(q) + 1e-6) * np.exp(-(np.fft.fftfreq(w)[:, None] ** 2 + np.fft.rfftfreq(w)[None] ** 2) / 0.065), (w, w))
        m, d = np.unravel_index(q.argmax(), q.shape), []
        for x in range(2):
            t = [q[tuple((m[u] + (o if u == x else 0)) % w for u in range(2))] for o in (-1, 0, 1)]
            d.append((m[x] + w // 2) % w - w // 2 + 0.5 * (t[0] - t[2]) / (t[0] - 2 * t[1] + t[2]))
        r.append((np.hypot(*d), np.corrcoef(a.ravel(), b.ravel())[0, 1]))
    if not r:
        return dict(windows=0)
    r = np.array(r)
    return dict(windows=len(r), median=round(float(np.median(r[:, 0])), 2), max=round(float(r[:, 0].max()), 2), picture_correlation=round(float(np.median(r[:, 1])), 3))


def grade(shift, residual, error):
    """Position only, not whether the ink is right."""
    if shift is None or residual is None or error is None:
        return "unknown"
    return "A" if max(shift, residual, error) <= 1 else "B" if max(shift, residual) <= 2.5 else "C"


# the piece

def _best_box(ink, use, most):
    """Densest window of at most `most` cells inside the used area, by summed ink."""
    r, c = np.where(use)
    a, b = [r.min(), c.min()], [r.max() + 1, c.max() + 1]
    n = [b[0] - a[0], b[1] - a[1]]
    if not most or n[0] * n[1] <= most:
        return a[0], b[0], a[1], b[1]
    h = min(int(most ** 0.5), n[0])
    w = min(int(most / h), n[1])
    h = min(int(most / w), n[0])
    t = np.pad((ink * use + 0.02 * use)[a[0]:b[0], a[1]:b[1]], ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s = t[h:, w:] - t[:-h, w:] - t[h:, :-w] + t[:-h, :-w]
    i, j = np.unravel_index(s.argmax(), s.shape)
    return a[0] + i, a[0] + i + h, a[1] + j, a[1] + j + w


def build(scroll, segment, out, kind=None, layers=21, max_mpx=0, places=16, log=print):
    """Write one piece to `out`/NAME and return its metadata."""
    if layers % 2 == 0:
        raise ValueError("the number of layers must be odd: the surface is the middle one")
    meta = metadata()
    new, old = _scans(scroll)
    found = [(g, [l for l in ls if kind in (None, l["kind"])]) for g, ls in pieces(scroll, meta) if segment in g["long_id"]]
    if len(found) != 1:
        raise ValueError(f"{len(found)} pieces of {scroll} with an ink label match {segment!r}; `carryover dataset {scroll}` lists them")
    g, ls = found[0]
    if not ls:
        raise ValueError(f"{g['long_id']} has no label of kind {kind!r}")
    lab, w = ls[0], re.match(r"w\d+", g.get("suffix") or "")
    name = f"{scroll.lower()}-{g['id']}" + (f"-{w[0]}" if w else "")
    dst = os.path.join(out, name)
    if os.path.exists(dst):
        raise FileExistsError(f"{dst} exists")
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dataset-", dir=out) as tmp:       # moved into place when complete
        m = _build(meta, scroll, g, lab, name, new, old, tmp, layers, max_mpx, places, log)
        os.rename(f"{tmp}/{name}", dst)
    log(f"{dst}: grade {m['quality']['grade']}")
    return m


def _build(meta, scroll, g, lab, name, new, old, tmp, L, max_mpx, places, log):
    kn, ko, kl = (published.volume_key(scroll, v) for v in (new, old, lab["volume"]))
    un = _um(kn)
    if lab["kind"] == "reviewed":
        A = {a: Shards(f"{lab['key']}{a}.zarr/0") for a in lab["arrays"]}
        canvas = A["inklabels"].shape
    else:
        A = dict(map=Tif(_http(BUCKET + lab["key"])))
        canvas = A["map"].shape
    for k in [_path(e) for e in g["data"] if "tifxyz" in e["type"]]:    # the surface the label's picture was rendered from
        if f"-on-{lab['volume']}-" in k:
            src = published.fetch(k, f"{tmp}/{k.split('/')[-2]}")
            p, ok = check.load(src)
            s = json.load(open(f"{src}/meta.json"))["scale"]
            if (round(p.shape[0] / s[1]), round(p.shape[1] / s[0])) == tuple(canvas):
                surface = k
                break
    else:
        raise ValueError(f"no published surface fits the label of {name}, {canvas[0]} x {canvas[1]} pixels")
    size = [round(c * lab["um"] / un) for c in canvas]
    log(f"{name}: {lab['kind']}, {lab['key']}; {size[0]} x {size[1]} pixels of {un} um")

    def moved(to, folder):
        if lab["volume"] == to:
            shutil.copytree(src, folder)
            return folder, p, ok, None
        l = link.find(lab["volume"], to)
        items.surface(src, folder, l)
        return folder, *check.load(folder), l
    d = f"{tmp}/{name}"
    os.makedirs(d)
    before, q, oq, _ = moved(old, f"{tmp}/old")
    after, r, ok, l = moved(new, f"{d}/surface.tifxyz")
    n, ok = normals(r, ok & (r < np.array(Volume(kn).shape)[::-1] - 1).all(-1))

    c = 16                                                              # coarse look: where is the label
    H, W = size[0] // c, size[1] // c
    v = patch(r, n, ok, grid(np.arange(H) * c + c / 2, size[0], p.shape[0]), grid(np.arange(W) * c + c / 2, size[1], p.shape[1]))[2]

    def coarse(a):
        return window(a, (0, H * c, 0, W * c), size).reshape(H, c, W, c).mean((1, 3))
    ink = coarse(A.get("inklabels", A.get("map")))
    use = v & (coarse(A["supervision"]) > 0) if "supervision" in A else v
    if not use.any():
        raise ValueError(f"{name}: no labelled place on the surface")
    box = [int(t) * c for t in _best_box(ink, use, max_mpx * 1e6 / c / c)]
    if not max_mpx:                                                     # a little context around the label
        box = [max(box[0] - 128, 0), min(box[1] + 128, size[0]), max(box[2] - 128, 0), min(box[3] + 128, size[1])]
    h, w = box[1] - box[0], box[3] - box[2]
    x = np.lib.format.open_memmap(f"{tmp}/layers.npy", "w+", np.uint8, (L, h, w))
    valid = np.zeros((h, w), bool)
    render(Volume(kn, 0, cache_mb=1), r, n, ok, size, box, L, x, valid, log=log)
    _zarr(f"{d}/surface-volume.zarr", [(x.shape, None, x)], un, volume=kn)
    if "map" in A:
        s = window(A["map"], box, size)
        M = dict(inklabels=(s > 0.5) & valid, supervision_mask=valid)
        tifffile.imwrite(f"{d}/{name}_ink_map.tif", np.rint(s * valid * 255).astype(np.uint8), compression="zlib")
    else:
        M = dict(inklabels=window(A["inklabels"], box, size) >= 0.5, supervision_mask=(window(A["supervision"], box, size) > 0.99) & valid)
        if "validation" in A:
            M["validation_mask"] = window(A["validation"], box, size) >= 0.5
    M = {k: m for k, m in M.items() if m.any() or k != "validation_mask"}
    for k, m in M.items():
        write_label(f"{d}/{name}_{k}.zarr", m, un)
    tifffile.imwrite(f"{d}/{name}_valid.tif", np.where(valid, 255, 0).astype(np.uint8), compression="zlib")
    log("measuring the fit")

    a = [int(np.clip(np.floor(grid(box[i], size[i // 2], p.shape[i // 2])) + i % 2, 0, p.shape[i // 2])) for i in range(4)]
    cut = np.zeros(ok.shape, bool)
    cut[a[0]:a[1], a[2]:a[3]] = True
    cut &= ok & oq
    Q = dict(link_error=link_error(new, old, q[cut][::max(1, cut.sum() // 20000)]))
    for f, t in ((before, "a"), (after, "b")):                          # the check looks at this region only
        os.makedirs(f"{tmp}/{t}")
        for s in "xyz":
            tifffile.imwrite(f"{tmp}/{t}/{s}.tif", np.where(cut, tifffile.imread(f"{f}/{s}.tif"), -1).astype(np.float32))
    e, tried = check.residual(f"{tmp}/a", ko, f"{tmp}/b", kn, places)
    Q["residual"] = check.report(e, tried) if len(e) else dict(places_measured=0, places_tried=tried)
    pic = [_path(e) for e in g["data"] if e["type"] == "layers-zarr" and (e.get("parameters") or {}).get("target_volume") == lab["volume"]]
    pic = [k for k in pic if tuple(Volume(k, 0).shape[1:]) == tuple(canvas)]
    Q["label_shift"] = label_shift(pic[0], lab["um"], size, box, x, valid, un) if pic else dict(windows=0)
    s = M["supervision_mask"]
    Q.update(valid_share=round(float(valid.mean()), 4), supervised_share=round(float(s.mean()), 4), ink_share_of_supervised=round(float(M["inklabels"][s].mean()), 4) if s.any() else None,
             grade=grade(Q["label_shift"].get("median"), Q["residual"].get("offset_median"), Q["link_error"].get("median", Q["link_error"]["whole_link_median"])))

    def licence(v):
        return (((meta[scroll]["volumes"].get(v) or {}).get("properties") or {}).get("license") or {}).get("name", "unknown")
    R = dict(name=name, scroll=scroll, segment=g["long_id"], made_by=f"carryover {items._version()}",
             volume=kn, um=un, layers=L, surface_layer=L // 2, layer_order="in front of the sheet, towards the reader, as in the published layers (vc_render_tifxyz --flip-normals)",
             label=dict(lab, meaning=KINDS[lab["kind"]]), label_surface=surface,
             link=[[t.src[:14], t.dst[:14]] for t in getattr(l, "links", [l])] if l else [], canvas=size, region_y0_y1_x0_x1=box,
             licence=dict(new_scan=licence(new), label_scan=licence(lab["volume"]), segment=((g["creation"].get("metadata") or {}).get("credits") or {}).get("license", "not stated")),
             quality=Q)
    json.dump(R, open(f"{d}/metadata.json", "w"), indent=1)
    return R
