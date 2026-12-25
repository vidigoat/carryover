import json

import numpy as np
import pytest
import tifffile

from carryover import items
from carryover.link import Link

M = [[1, 0, 0, 2], [0, 1, 0, -1], [0, 0, 1.0027, -3.0]]


def link():
    return Link(M, "a", "b")


def test_link_round_trip():
    p = np.random.default_rng(0).uniform(0, 20000, (100, 3))
    assert np.allclose(link().inverse()(link()(p)), p, atol=1e-6)


def test_link_rejects_singular():
    with pytest.raises(ValueError):
        Link(np.zeros((3, 4)), "a", "b")


def make(tmp_path):
    s = tmp_path / "s"
    s.mkdir()
    g = np.mgrid[0:8, 0:9].astype(np.float32) * 20 + 1000
    a = dict(x=g[1].copy(), y=g[0].copy(), z=g[0] * 10)
    for k in a:
        a[k][2, 3] = -1
        tifffile.imwrite(s / (k + ".tif"), a[k])
    tifffile.imwrite(s / "mask.tif", np.ones((8, 9), np.uint8))
    json.dump({"uuid": "s", "scale": [0.05, 0.05]}, open(s / "meta.json", "w"))
    return s, a


def test_surface(tmp_path):
    s, a = make(tmp_path)
    r = items.surface(str(s), str(tmp_path / "o"), link())
    z = tifffile.imread(tmp_path / "o" / "z.tif")
    assert z[2, 3] == -1 and r["vertices"] == 71
    ok = a["z"] > 0
    assert np.allclose(z[ok], a["z"][ok] * 1.0027 - 3, atol=2e-3)
    m = json.load(open(tmp_path / "o" / "meta.json"))
    assert m["scale"] == [0.05, 0.05] and m["uuid"] == "s" and (tmp_path / "o" / "mask.tif").exists()
    with pytest.raises(FileExistsError):
        items.surface(str(s), str(tmp_path / "o"), link())


def test_points(tmp_path):
    f = tmp_path / "u.json"
    json.dump({"control_points": [{"x": 1.0, "y": 2.0, "z": 1000.0}], "note": 1}, open(f, "w"))
    items.points(str(f), str(tmp_path / "v.json"), link())
    d = json.load(open(tmp_path / "v.json"))
    assert d["note"] == 1 and np.allclose([d["control_points"][0][k] for k in "xyz"], [3, 1, 999.7])
    f = tmp_path / "c.json"
    json.dump({"vc_pointcollections_json_version": "1", "collections": {"1": {"name": "n", "points": {"5": {"p": [1, 2, 1000], "wind_a": 3}}}}}, open(f, "w"))
    items.points(str(f), str(tmp_path / "d.json"), link())
    q = json.load(open(tmp_path / "d.json"))["collections"]["1"]["points"]["5"]
    assert q["wind_a"] == 3 and np.allclose(q["p"], [3, 1, 999.7])


def test_resample_shift_and_blocks():
    v = np.random.default_rng(0).integers(0, 255, (40, 40, 40)).astype(np.uint8)
    l = Link([[1, 0, 0, 3], [0, 1, 0, -2], [0, 0, 1, 5]], "a", "b")
    read = lambda a, b: v[tuple(slice(i, j) for i, j in zip(a, b))]
    o = items.resample(read, v.shape, l, (10, 10, 10), (20, 22, 24))
    assert (o == v[5:15, 12:24, 7:21]).all()
    w = np.concatenate([items.resample(read, v.shape, l, (10, 10, 10), (15, 22, 24)), items.resample(read, v.shape, l, (15, 10, 10), (20, 22, 24))])
    assert (w == o).all()
