"""Minimal volume access: OME-Zarr v2 (blosc or raw) and the sharded `.vcd3d.zarr` volumes, on disk or over https, plus a zarr v2 writer.
Blocks are always (z, y, x), half-open."""
import http.client
import itertools
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor

import numcodecs
import numpy as np

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


_idle = {}                                                              # (process, host) -> connections that stay open


def _again(url, span):
    """(status, body) over an open connection, three times faster than a new one per chunk; None when that does not work out."""
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https":
        return None
    idle, c = _idle.setdefault((os.getpid(), u.netloc), []), None
    try:
        c = idle.pop()
    except IndexError:
        p = urllib.request.getproxies().get("https")
        p = urllib.parse.urlsplit(p if "://" in p else "http://" + p) if p and not urllib.request.proxy_bypass(u.hostname) else None
        if p and (p.scheme != "http" or p.username):
            return None
        c = http.client.HTTPSConnection(*((p.hostname, p.port or 80) if p else (u.hostname, u.port)), timeout=60, context=ssl.create_default_context())
        if p:
            c.set_tunnel(u.hostname, u.port or 443)
    try:
        c.request("GET", u.path + ("?" + u.query if u.query else ""), headers={"Range": "bytes=" + span} if span else {})
        r = c.getresponse()
        b = r.read()
        if r.will_close:
            c.close()
        else:
            idle.append(c)
        return r.status, b
    except (OSError, http.client.HTTPException):
        c.close()
        return None


def _http(url, span=None, tries=6):
    r = _again(url, span)
    if r and r[0] == 404:
        return None
    if r and r[0] == (206 if span else 200):
        return r[1]
    err = None
    for k in range(tries):
        try:
            r = urllib.request.Request(url, headers={"Range": "bytes=" + span} if span else {})
            return urllib.request.urlopen(r, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:                                           # absent chunk: empty by the zarr convention
                return None
            err = e
        except Exception as e:
            err = e
        time.sleep(0.5 * 2 ** k)
    raise IOError(f"{url}: {err}")


def once(f, size):
    """`f` with its last `size` results kept. Threads that ask for the same key at the same time share one call."""
    kept, busy, lock = OrderedDict(), {}, threading.Lock()

    def get(k):
        with lock:
            if k in kept:
                kept.move_to_end(k)
                return kept[k]
            w, first = busy.get(k), k not in busy
            if first:
                w = busy[k] = Future()
        if not first:
            return w.result()
        try:
            v = f(k)
        except BaseException as e:
            with lock:
                del busy[k]
            w.set_exception(e)
            raise
        with lock:
            del busy[k]
            kept[k] = v
            if len(kept) > size:
                kept.popitem(last=False)
        w.set_result(v)
        return v
    return get


class Store:
    def __init__(self, path):
        self.remote = path.startswith("http") or (path.startswith("PHerc") and not os.path.exists(path))
        self.path = (BUCKET + path if self.remote and path.startswith("PHerc") else path).rstrip("/") + "/"

    def get(self, key, span=None):
        if self.remote:
            return _http(urllib.parse.quote(self.path + key, safe=":/"), span)
        f = self.path + key
        try:
            h = open(f, "rb")
        except FileNotFoundError:
            return None
        with h:
            if span is None:
                return h.read()
            a, b = span.split("-")
            if a == "":
                h.seek(-int(b), 2)
                return h.read()
            h.seek(int(a))
            return h.read(int(b) - int(a) + 1)


class Volume:
    """One resolution level. `block(lo, hi)` returns an array clipped to nothing: voxels outside the volume are 0."""

    def __init__(self, path, level=0, cache_mb=256, threads=12):
        self.name, self.level, self.threads = os.path.basename(path.rstrip("/")), level, threads
        self.s = Store(path.rstrip("/") + f"/{level}")
        a = self.s.get(".zarray")
        self.sharded = a is None
        if a is not None:
            a = json.loads(a)
            self.shape, self.chunks, self.dtype = tuple(a["shape"]), tuple(a["chunks"]), np.dtype(a["dtype"])
            self.sep, self.codec = a.get("dimension_separator", "."), numcodecs.get_codec(a["compressor"]) if a["compressor"] else None
            self.order = a.get("order", "C")
            if a.get("filters"):
                raise ValueError(f"{path}: zarr filters are not supported")
            self.fill = a.get("fill_value") or 0
        else:
            a = self.s.get("zarr.json")
            if a is None:
                raise FileNotFoundError(f"{path}: no level {level}")
            a = json.loads(a)
            c = a["codecs"][0]
            if c["name"] != "sharding_indexed":
                raise ValueError(f"{path}: zarr v3 without sharding is not supported")
            q = c["configuration"]
            if q["codecs"][-1]["name"] != "vc-delta3d":
                raise ValueError(f"{path}: unknown inner codec {q['codecs'][-1]['name']}")
            import vc_delta3d
            self.dec, self.shape, self.dtype, self.fill = vc_delta3d.decompress, tuple(a["shape"]), np.dtype(a["data_type"]), 0
            self.chunks = tuple(q["chunk_shape"])
            self.per = tuple(x // y for x, y in zip(a["chunk_grid"]["configuration"]["chunk_shape"], self.chunks))
            self._lock, self._index = threading.Lock(), {}
        self.chunk = once(self._chunk, max(8, int(cache_mb * 2 ** 20 / (np.prod(self.chunks) * self.dtype.itemsize))))

    def _shard(self, S):
        with self._lock:
            lock = self._index.setdefault(S, [threading.Lock(), None, False])
        with lock[0]:
            if not lock[2]:
                n = int(np.prod(self.per)) * 16
                b = self.s.get("c/" + "/".join(map(str, S)), f"-{n + 4}")
                lock[1] = None if b is None else np.frombuffer(b[:n], "<u8").reshape(*self.per, 2)
                lock[2] = True
            return lock[1]

    def _chunk(self, k):
        if not self.sharded:
            b = self.s.get(self.sep.join(map(str, k)))
            if b is None:
                return None
            v = np.frombuffer(self.codec.decode(b) if self.codec else b, self.dtype)
            if v.size != int(np.prod(self.chunks)):
                raise ValueError(f"{self.s.path}{self.sep.join(map(str, k))}: damaged chunk, {v.size} voxels")
            return v.reshape(self.chunks, order=self.order)
        S = tuple(a // n for a, n in zip(k, self.per))
        t = self._shard(S)
        if t is None:
            return None
        o, n = map(int, t[tuple(a % m for a, m in zip(k, self.per))])
        if o == 2 ** 64 - 1:
            return None
        b = self.s.get("c/" + "/".join(map(str, S)), f"{o}-{o + n - 1}")
        return np.frombuffer(self.dec(b, int(np.prod(self.chunks)) * self.dtype.itemsize), self.dtype).reshape(self.chunks)

    def block(self, lo, hi):
        lo, hi = np.asarray(lo, int), np.asarray(hi, int)
        out = np.full(hi - lo, self.fill, self.dtype)
        a, b = np.maximum(lo, 0), np.minimum(hi, self.shape)
        if (b <= a).any():
            return out
        keys = list(itertools.product(*[range(a[d] // self.chunks[d], (b[d] - 1) // self.chunks[d] + 1) for d in range(3)]))

        def put(k):
            c = self.chunk(tuple(int(i) for i in k))
            if c is None:
                return
            o = np.array(k) * self.chunks
            u, v = np.maximum(a, o), np.minimum(b, o + self.chunks)
            out[tuple(slice(i, j) for i, j in zip(u - lo, v - lo))] = c[tuple(slice(i, j) for i, j in zip(u - o, v - o))]

        with ThreadPoolExecutor(self.threads) as e:
            list(e.map(put, keys))
        return out


def write_ome(out, make, shape, dtype, chunk=128, levels=5, lo=None, hi=None, workers=4, meta=None, reduce="mean", log=None):
    """Write an OME-Zarr (zarr v2, zstd, '/' separator). `make(lo, hi)` returns level-0 voxels. With lo/hi only that region is written;
    the array keeps the full shape, so coordinates stay valid. Existing chunks are skipped, so an interrupted run continues."""
    codec = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
    lo, hi = np.array(lo if lo is not None else (0, 0, 0)), np.array(hi if hi is not None else shape)
    dtype, shapes = np.dtype(dtype), [tuple(-(-n // 2 ** l) for n in shape) for l in range(levels)]
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    run = json.loads(json.dumps(dict({k: v for k, v in (meta or {}).get("carryover", {}).items() if k != "box_zyx"}, shape=list(shape), dtype=dtype.str, chunk=chunk, levels=levels)))
    if os.path.exists(f"{out}/.zattrs"):
        with open(f"{out}/.zattrs") as f:
            if json.load(f).get("made_from") != run:
                raise FileExistsError(f"{out} already holds other data")
    json.dump({"zarr_format": 2}, open(f"{out}/.zgroup", "w"))
    ax = [{"name": a, "type": "space", "unit": "pixel"} for a in "zyx"]
    ms = [{"version": "0.4", "name": os.path.basename(out.rstrip("/")), "axes": ax, "datasets": [
        {"path": str(l), "coordinateTransformations": [{"type": "scale", "scale": [2.0 ** l] * 3}]} for l in range(levels)]}]
    json.dump({"multiscales": ms, "made_from": run, **(meta or {})}, open(f"{out}/.zattrs", "w"), indent=1)
    for l, s in enumerate(shapes):
        os.makedirs(f"{out}/{l}", exist_ok=True)
        json.dump(dict(zarr_format=2, shape=s, chunks=[chunk] * 3, dtype=dtype.str, compressor=codec.get_config(), fill_value=0, order="C",
                       filters=None, dimension_separator="/"), open(f"{out}/{l}/.zarray", "w"), indent=1)

    def level(l, f):
        a, b = lo // (chunk * 2 ** l), -(-hi // (chunk * 2 ** l))
        keys = list(itertools.product(*[range(int(i), int(j)) for i, j in zip(a, b)]))

        def one(k):
            p = f"{out}/{l}/" + "/".join(map(str, k))
            if l == 0 and (os.path.exists(p) or os.path.exists(p + ".empty")):       # coarser levels are rebuilt: a new box may touch old chunks
                return 0
            os.makedirs(os.path.dirname(p), exist_ok=True)
            u = np.array(k) * chunk
            v = f(u, u + chunk)
            if not v.any():
                if os.path.exists(p):
                    os.remove(p)
                open(p + ".empty", "w").close()
                return 0
            with open(p + ".part", "wb") as h:
                h.write(codec.encode(np.ascontiguousarray(v.astype(dtype))))
            os.replace(p + ".part", p)
            return 1

        with ThreadPoolExecutor(workers) as e:
            n = sum(e.map(one, keys))
        for r, _, fs in os.walk(f"{out}/{l}"):
            for x in fs:
                if x.endswith(".empty"):
                    os.remove(os.path.join(r, x))
        if log:
            log(f"level {l}: {n} chunks written of {len(keys)}")

    level(0, make)
    for l in range(1, levels):
        w = Volume(out, l - 1, cache_mb=128, threads=1)

        def down(a, b, w=w):
            x = w.block(a * 2, np.minimum(b * 2, w.shape))
            x = np.pad(x, [(0, 2 * chunk - n) for n in x.shape], mode="edge")       # do not darken the last voxel of odd sizes
            if reduce == "max":
                return x.reshape(chunk, 2, chunk, 2, chunk, 2).max((1, 3, 5))
            return np.rint(x.reshape(chunk, 2, chunk, 2, chunk, 2).mean((1, 3, 5))) if dtype.kind in "ui" else x.reshape(chunk, 2, chunk, 2, chunk, 2).mean((1, 3, 5))
        level(l, down)
