"""An aligned scan as a normal OME-Zarr over http, computed chunk by chunk."""
import hashlib
import json
import os
import re
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numcodecs
import numpy as np

from . import __version__
from .aligned import CHUNK, levels, ome
from .volume import once


class Disk:
    """Finished chunks in a folder, the least recently used deleted first. An empty chunk is a file of 0 bytes."""

    def __init__(self, folder, gb):
        self.root, self.max, self.lock, self.told = os.path.join(folder, "chunks"), gb * 1e9, threading.Lock(), False
        self.used = sum(n for _, n, _ in self.files()) if gb else 0
        if gb and self.used > self.max:
            self.trim()

    def files(self):
        for d, _, fs in os.walk(self.root):
            for f in fs:
                try:
                    s = os.stat(os.path.join(d, f))
                    yield s.st_mtime_ns, s.st_size, os.path.join(d, f)
                except FileNotFoundError:
                    pass

    def get(self, key):
        if not self.max:
            return None
        p = os.path.join(self.root, key)
        try:
            with open(p, "rb") as f:
                b = f.read()
            os.utime(p)
            return b
        except OSError:
            return None

    def put(self, key, b):
        if not self.max:
            return
        p = os.path.join(self.root, key)
        t = f"{p}.{os.getpid()}.{threading.get_ident()}.part"
        try:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(t, "wb") as f:
                f.write(b)
            os.replace(t, p)
        except OSError as e:                                            # a full disk must not stop the server
            if not self.told:
                print(f"the disk cache does not work, going on without it: {e}", file=sys.stderr)
            self.told = True
            return
        with self.lock:
            self.used += len(b)
            if self.used > self.max:
                self.trim()

    def trim(self):
        fs = sorted(self.files())
        self.used = sum(n for _, n, _ in fs)
        for _, n, p in fs:
            if self.used <= 0.9 * self.max:
                break
            try:
                os.remove(p)
            except OSError:
                pass
            self.used -= n


def name(source, grid, link, cubic=False):
    """Names the pair, the exact link and the interpolation: viewers keep chunks by address, so another link must have another address."""
    p = np.random.default_rng(0).uniform(500, 6000, (200, 3))
    h = hashlib.sha1(repr((1, CHUNK, cubic, source, grid, np.round(link(p), 3).tolist())).encode()).hexdigest()[:8]
    s = next((v for v in str(source).split("/") if v.startswith("PHerc")), None) or link.info.get("scroll") or "scan"
    return f"{s}-{link.src[:14]}-on-{link.dst[:14]}-{h}.zarr"


class Chunks:
    """Every file of the OME-Zarr by its key; None if there is none."""

    def __init__(self, source, grid, link, disk, threads=4, cubic=False, cache_mb=256):
        self.volumes, self.name, self.disk = levels(source, grid, link, cubic=cubic, cache_mb=cache_mb), name(source, grid, link, cubic), disk
        self.codec, self.busy, self.chunk = numcodecs.Blosc("zstd", 1, numcodecs.Blosc.SHUFFLE), threading.Semaphore(threads), once(self._chunk, 64)
        v, (scales, um) = self.volumes[0], ome(self.volumes)
        made = dict(version=__version__, shows=str(source), in_voxels_of=str(grid), source_volume=link.src[:14], target_volume=link.dst[:14],
                    interpolation="cubic" if cubic else "linear")
        meta = dict(uuid=self.name.removesuffix(".zarr"), name=self.name.removesuffix(".zarr"), type="vol", format="zarr", slices=v.shape[0], height=v.shape[1],
                    width=v.shape[2], min=0.0, max=float(np.iinfo(v.dtype).max) if v.dtype.kind in "ui" else 1.0, carryover=made)
        if um:
            meta["voxelsize"] = um
        self.meta = {".zgroup": dict(zarr_format=2), ".zattrs": dict(multiscales=[dict(name=meta["name"], **scales[0])], carryover=made)}
        for v in self.volumes:
            self.meta[f"{v.level}/.zarray"] = dict(zarr_format=2, shape=v.shape, chunks=v.chunks, dtype=v.dtype.str, compressor=self.codec.get_config(), fill_value=0,
                                                   order="C", filters=None, dimension_separator="/")
        self.meta |= {".zmetadata": dict(zarr_consolidated_format=1, metadata=dict(self.meta)), "meta.json": meta}
        self.meta = {k: json.dumps(m, indent=1).encode() for k, m in self.meta.items()}

    def get(self, key):
        if key in self.meta:
            return self.meta[key]
        m = re.fullmatch(r"(\d{1,2})/(\d{1,6})/(\d{1,6})/(\d{1,6})", key)
        if not m:
            return None
        l, *k = map(int, m.groups())
        if l >= len(self.volumes) or any(i * CHUNK >= n for i, n in zip(k, self.volumes[l].shape)):
            return None
        return self.chunk((l, *k)) or None

    def _chunk(self, key):
        at = f"{self.name}/" + "/".join(map(str, key))
        b = self.disk.get(at)
        if b is None:
            v, lo = self.volumes[key[0]], np.array(key[1:]) * CHUNK
            with self.busy:
                a = v.block(lo, lo + CHUNK)
                b = self.codec.encode(a) if a.any() else b""
            self.disk.put(at, b)
        return b


def handler(chunks, cors=False):
    told = set()

    class Handler(BaseHTTPRequestHandler):
        protocol_version, server_version, disable_nagle_algorithm, wbufsize = "HTTP/1.1", "carryover/" + __version__, True, 1 << 16

        def log_message(self, *a):
            pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            try:
                self.answer(*self.find())
            except ConnectionError:                                     # the viewer went away
                self.close_connection = True

        def find(self):
            path = urllib.parse.unquote(self.path.split("?")[0]).strip("/")
            here = f"http://{self.headers.get('Host', 'localhost')}/{chunks.name}"
            if not path:
                return 200, f"carryover serve\nThe scan is at {here}\n".encode(), "text/plain"
            root, _, key = path.partition("/")
            if root != chunks.name:
                return 404, f"nothing here; the scan is at {here}\n".encode(), "text/plain"
            try:
                b = chunks.get(key)
            except Exception as e:                                      # never a silent hole: the source could not be read
                t = f"cannot compute {key}: {e}"
                if t not in told:
                    print(t, file=sys.stderr)
                told.add(t)
                return 502, (t + "\n").encode(), "text/plain"
            if b is None:
                return 404, b"", "text/plain"
            return 200, b, "application/json" if key in chunks.meta else "application/octet-stream"

        def answer(self, code, b, kind):
            n, part = len(b), None
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "")) if code == 200 else None
            if m and any(m.groups()):
                u, v = m.groups()
                u, v = (int(u), min(int(v), n - 1) if v else n - 1) if u else (max(0, n - int(v)), n - 1)
                if u > v:
                    code, b, part = 416, b"", f"bytes */{n}"
                else:
                    code, b, part = 206, b[u:v + 1], f"bytes {u}-{v}/{n}"
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Accept-Ranges", "bytes")
            if part:
                self.send_header("Content-Range", part)
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b)

        def do_OPTIONS(self):
            self.send_response(204 if cors else 405)
            if cors:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Headers", "Range")
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD")
            self.send_header("Content-Length", "0")
            self.end_headers()
    return Handler


class Server(ThreadingHTTPServer):
    request_queue_size = 128


def server(source, grid, link, port=0, host="127.0.0.1", cache=None, cache_gb=10, threads=4, cors=False, cubic=False, cache_mb=256):
    """A server ready for `serve_forever`; its address is `.url`."""
    cache = cache or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "carryover")
    try:
        s = Server((host, port), BaseHTTPRequestHandler)                # take the port first: opening the volumes takes seconds
    except OSError as e:
        raise OSError(f"cannot listen on {host}:{port}: {e.strerror}; give another --port") from None
    try:
        c = Chunks(source, grid, link, Disk(cache, cache_gb), threads, cubic, cache_mb)
    except BaseException:
        s.server_close()
        raise
    s.RequestHandlerClass, s.chunks, s.url = handler(c, cors), c, f"http://{host}:{s.server_port}/{c.name}"
    return s
