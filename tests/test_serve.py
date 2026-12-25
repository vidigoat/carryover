import json
import pickle
import threading
import urllib.error
import urllib.request

import numcodecs
import numpy as np
import pytest

from carryover import aligned, cli, helix, link, register, serve
from carryover.volume import Volume, write_ome

OLD, NEW = "20200101000000", "20210101000000"
HELIX = dict(pitch=150., centre=[60., 70.], phase=0.3, sign=1, step=[0., 0.1, 2.5])


def smooth(shape, seed=0):
    from scipy import ndimage as ni
    v = ni.gaussian_filter(np.random.default_rng(seed).normal(size=shape), 2.5)
    return np.clip(128 + 60 * v / v.std(), 1, 255).astype(np.uint8)


def place(p):
    """The true map, new voxels -> old voxels: a small stretch, a shift and a jump of 2.5 voxels per turn of 150 slices."""
    return p * [1, 1, 0.99] + [3, -2, 4.5] + helix.offset(p, HELIX)


@pytest.fixture(scope="module")
def scans(tmp_path_factory):
    """The old volume, the new one made from it through the true map, and the link between them in a file."""
    from scipy import ndimage as ni
    d = tmp_path_factory.mktemp("scans")
    old = smooth((260, 140, 150))
    g = np.stack(np.meshgrid(*[np.arange(n) for n in (262, 150, 146)], indexing="ij"), -1)
    new = ni.map_coordinates(old.astype(np.float32), np.moveaxis(place(g[..., ::-1])[..., ::-1], -1, 0), order=1)
    for n, v in ((OLD, old), (NEW, np.rint(new).astype(np.uint8))):
        def cut(a, b, v=v):
            x = v[tuple(slice(i, j) for i, j in zip(a, b))]
            return np.pad(x, [(0, j - i - s) for i, j, s in zip(a, b, x.shape)])
        write_ome(str(d / f"{n}-9.362um.zarr"), cut, v.shape, np.uint8, chunk=64, levels=3)
    r = np.random.default_rng(1).uniform(0, 1, (4000, 3)) * [146, 150, 262]
    A = np.array([[1, 0, 0, 3], [0, 1, 0, -2], [0, 0, 0.99, 4.5]])
    B, j = helix.fit(place(r), r, start=dict(HELIX))                    # the way back has its own helix, as in the shipped links
    info = dict(moving_volume=NEW, helix=dict(forward=HELIX, inverse=dict(matrix=np.vstack([B, [0, 0, 0, 1]]).tolist(), **j)))
    register.save(str(d / "l.json"), dict(transformation_matrix=A.tolist(), fixed_volume=OLD), info)
    return dict(old=str(d / f"{OLD}-9.362um.zarr"), new=str(d / f"{NEW}-9.362um.zarr"), link=str(d / "l.json"))


@pytest.fixture(scope="module")
def running(scans, tmp_path_factory):
    s = serve.server(*aligned.pair(**scans), cache=str(tmp_path_factory.mktemp("cache")), cache_gb=1, cors=True)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def ask(url, method="GET", **headers):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method=method, headers=headers)) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def far(shape, d=6):
    """Voxels of the old grid at least d slices from the jump."""
    g = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)[..., ::-1].astype(float)
    u = helix.turn(g - [3, -2, 4.5], HELIX) % 1
    return np.minimum(u, 1 - u) * HELIX["pitch"] > d


def test_the_new_scan_lands_on_the_old_one(scans):
    v, o = aligned.open(**scans), Volume(scans["old"])
    assert v.shape == o.shape == (260, 140, 150) and v.dtype == np.uint8 and v.ndim == 3 and len(v) == 260
    b = (slice(20, 240), slice(12, 128), slice(12, 138))
    a, t = v[b].astype(float), o.block((0, 0, 0), o.shape)[b].astype(float)
    k = far(o.shape)[b]
    assert np.abs(a - t)[k].mean() < 6 and np.corrcoef(a[k], t[k])[0, 1] > 0.985
    n = Volume(scans["new"]).block((0, 0, 0), o.shape)[b].astype(float)
    assert np.corrcoef(n[k], t[k])[0, 1] < 0.6                          # without the link
    w = aligned.open(frame="new", **scans)                              # and the other way round
    m = Volume(scans["new"])
    assert w.shape == m.shape and np.corrcoef(w[b].ravel(), m.block((0, 0, 0), m.shape)[b].ravel())[0, 1] > 0.98


def test_levels_stay_in_place(scans):
    from scipy import ndimage as ni
    full = aligned.open(**scans)[:, :, :].astype(np.float32)
    v = aligned.open(level=1, **scans)
    assert v.shape == (130, 70, 75)
    a, m = v[:, :, :].astype(float)[8:120, 8:62, 8:66], full.reshape(130, 2, 70, 2, 75, 2).mean((1, 3, 5))[8:120, 8:62, 8:66]
    assert np.corrcoef(a.ravel(), m.ravel())[0, 1] > 0.98
    e = [np.abs(ni.shift(m, s, order=1)[2:-2, 2:-2, 2:-2] - a[2:-2, 2:-2, 2:-2]).mean() for s in ((0, 0, 0), (0.25, 0, 0), (-0.25, 0, 0), (0, 0.25, 0), (0, 0, -0.25))]
    assert min(e) == e[0]


def test_cubic_is_sharper_and_keeps_the_mask():
    from carryover import items
    r = np.random.default_rng(0).integers(100, 200, (60, 60, 60)).astype(np.uint8)
    r[:, :, :30] = 0
    read = lambda a, b: r[tuple(slice(i, j) for i, j in zip(a, b))]
    l = link.Link([[1, 0, 0, 0.4], [0, 1, 0, 0], [0, 0, 1, 0]], "a", "b")
    a, b = (items.resample(read, r.shape, l, (10, 10, 10), (50, 50, 50), o) for o in (1, 3))
    assert b[:, :, 25:].std() > 1.15 * a[:, :, 25:].std() and not a[:, :, :20].any() and not b[:, :, :20].any() and b[:, :, 22:].all()


def test_reads_like_numpy_and_does_not_depend_on_the_box(scans):
    v = aligned.open(**scans)
    a = v[...]
    assert a.shape == v.shape and (v[100:200, 30:99, 50:140] == a[100:200, 30:99, 50:140]).all()
    assert (v[-9] == a[-9]).all() and (v[5, 60] == a[5, 60]).all() and v[130, 60, 70] == a[130, 60, 70]
    assert (v[150:100:-7, ..., ::3] == a[150:100:-7, ..., ::3]).all() and v[7:7].shape == (0, 140, 150) and v[250:999].shape[0] == 10
    assert (pickle.loads(pickle.dumps(v))[125:131, 60:62, 60:62] == a[125:131, 60:62, 60:62]).all()
    assert (v.block((-2, 0, 0), (3, 9, 9))[:2] == 0).all()
    for bad in (lambda: v[999], lambda: v[0, 0, 0, 0]):
        with pytest.raises(IndexError):
            bad()
    with pytest.raises(TypeError, match="box"):
        np.asarray(v)


def test_the_quick_way_beside_the_jump_equals_voxel_by_voxel():
    r, n = np.random.default_rng(0), 0
    for l in [l for l in link.catalogue() if l.step][:4]:
        for b in (l, l.inverse()):
            for _ in range(60):
                lo = r.uniform([1000, 1000, 1000], [7000, 7000, 8000])
                f = b.flat(lo, lo + 127)
                if f is not None:
                    q, n = r.uniform(lo, lo + 127, (100, 3)), n + 1
                    assert np.abs(q @ f[0].T + f[1] - b.near(lo + 63.5)(q)).max() < 0.03
    assert n > 300                                                      # most blocks do not meet the jump


def test_http(running, scans):
    v, u = aligned.open(**scans), running.url
    assert u.startswith("http://127.0.0.1:") and u.endswith(".zarr") and f"{NEW}-on-{OLD}" in u
    a = json.loads(ask(u + "/0/.zarray")[1])
    assert a["shape"] == [260, 140, 150] and a["chunks"] == [128] * 3 and a["dimension_separator"] == "/"
    m = json.loads(ask(u + "/meta.json")[1])
    assert (m["type"], m["format"], m["slices"], m["height"], m["width"], m["voxelsize"]) == ("vol", "zarr", 260, 140, 150, 9.362) and m["uuid"] in u
    s = json.loads(ask(u + "/.zattrs")[1])["multiscales"][0]
    assert [d["path"] for d in s["datasets"]] == ["0", "1", "2"] and s["datasets"][2]["coordinateTransformations"][1]["translation"] == [1.5] * 3
    c, b, h = ask(u + "/0/1/0/1")
    x = np.frombuffer(numcodecs.get_codec(a["compressor"]).decode(b), np.uint8).reshape(128, 128, 128)
    assert c == 200 and int(h["Content-Length"]) == len(b) and (x[:, :, :22] == v[128:256, 0:128, 128:150]).all() and not x[:, :, 22:].any()
    c, e, h = ask(u + "/0/1/0/1", "HEAD")
    assert c == 200 and e == b"" and int(h["Content-Length"]) == len(b)
    for r, w in (("bytes=10-19", b[10:20]), ("bytes=-7", b[-7:]), ("bytes=5-", b[5:])):
        c, e, h = ask(u + "/0/1/0/1", Range=r)
        assert c == 206 and e == w and h["Content-Range"].endswith(f"/{len(b)}")
    assert ask(u + "/0/1/0/1", Range=f"bytes={len(b)}-")[0] == 416
    for k in ("/0/9/0/0", "/7/0/0/0", "/zarr.json", "/0/0/0", "/../../etc/passwd", "/0/0/2/0"):
        assert ask(u + k)[0] == 404, k
    c, t, h = ask(u.rsplit("/", 1)[0] + "/")
    assert c == 200 and u.encode() in t and h["Access-Control-Allow-Origin"] == "*"
    assert ask(u[:-5] + "x.zarr/.zattrs")[0] == 404                     # another link has another address


def test_our_own_reader_and_zarr_read_it(running, scans):
    v = aligned.open(**scans)
    assert (Volume(running.url).block((30, 20, 10), (200, 130, 140)) == v[30:200, 20:130, 10:140]).all()
    zarr = pytest.importorskip("zarr")
    pytest.importorskip("aiohttp")
    g = zarr.open_group(running.url, mode="r")
    for l in range(3):
        w = aligned.open(level=l, **scans)
        assert g[str(l)].shape == w.shape and (g[str(l)][:] == w[...]).all()


def test_empty_chunks_errors_and_cache(scans, tmp_path):
    c = serve.Chunks(*aligned.pair(**scans), serve.Disk(str(tmp_path), 1))
    v, n = c.volumes[0], []
    block = v.block
    v.block = lambda a, b: n.append(1) or block(a, b) * 0
    assert c.get("0/0/0/0") is None and c.get("0/0/0/0") is None and len(n) == 1
    d = serve.Chunks(*aligned.pair(**scans), serve.Disk(str(tmp_path), 1))
    d.volumes[0].block = None
    assert d.get("0/0/0/0") is None                                     # an empty chunk is remembered on disk

    def broken(a, b):
        raise IOError("no network")
    v.block = broken
    s = serve.Server(("127.0.0.1", 0), serve.handler(c))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        r = ask(f"http://127.0.0.1:{s.server_port}/{c.name}/0/1/0/0")
        assert r[0] == 502 and b"no network" in r[1] and "Access-Control-Allow-Origin" not in r[2]
        v.block = block
        assert ask(f"http://127.0.0.1:{s.server_port}/{c.name}/0/1/0/0")[0] == 200       # an error is not kept
    finally:
        s.shutdown()
        s.server_close()


def test_the_cache_keeps_its_size_and_the_last_used(tmp_path):
    import os
    (tmp_path / "mine.txt").write_text("x" * 5000)
    d = serve.Disk(str(tmp_path), 1e-5)                                 # 10 kB
    for i in range(9):
        d.put(f"a/{i}", b"x" * 1000)
        os.utime(d.root + f"/a/{i}", (i + 1, i + 1))
    assert d.get("a/0")                                                 # used again, so newest
    d.put("a/9", b"x" * 1000)
    d.put("a/10", b"x" * 1000)
    assert sum(s for _, s, _ in d.files()) <= 10000 and d.get("a/0") and not d.get("a/1") and d.get("a/10")
    assert (tmp_path / "mine.txt").exists()
    assert serve.Disk(str(tmp_path), 0).get("a/0") is None


def test_one_call_for_threads_that_ask_together():
    import time
    from concurrent.futures import ThreadPoolExecutor
    from carryover.volume import once
    n = []

    def slow(k):
        n.append(k)
        time.sleep(0.05)
        if k == 1:
            raise ValueError("bad")
        return k * 2
    f = once(slow, 2)
    with ThreadPoolExecutor(8) as e:
        assert list(e.map(f, [3] * 8)) == [6] * 8 and n == [3]
    for _ in range(2):
        with pytest.raises(ValueError):
            f(1)
    assert n == [3, 1, 1]


def test_command_line(scans, tmp_path, capsys, monkeypatch):
    p = ["--old", scans["old"], "--new", scans["new"], "--link", scans["link"]]
    assert cli.main(["serve", "PHerc9999"]) == 1 and "no shipped links" in capsys.readouterr().err
    assert cli.main(["serve"]) == 1 and "name a scroll" in capsys.readouterr().err
    assert cli.main(["serve", *p, "--save", str(tmp_path / "o.zarr")]) == 1 and "--box" in capsys.readouterr().err
    assert cli.main(["serve", *p, "--save", str(tmp_path / "o.zarr"), "--box", "128", "256", "0", "128", "0", "128"]) == 0
    assert (Volume(str(tmp_path / "o.zarr")).block((128, 0, 0), (256, 128, 128)) == aligned.open(**scans)[128:256, :128, :128]).all()
    monkeypatch.setattr(serve.Server, "serve_forever", lambda s: None)
    assert cli.main(["serve", *p, "--port", "0", "--cache", str(tmp_path), "--frame", "new"]) == 0
    assert f"{OLD}-on-{NEW}" in capsys.readouterr().out
    with serve.Server(("127.0.0.1", 0), None) as s:
        assert cli.main(["serve", *p, "--port", str(s.server_port)]) == 1 and "another --port" in capsys.readouterr().err
