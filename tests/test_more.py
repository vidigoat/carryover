import json

import numpy as np
import pytest

from carryover import cli, fit, helix, items, link, register
from carryover.volume import Volume, write_ome


def spline_link(inverse=True):
    """A bent link: 1 px sideways bump half way up."""
    from scipy.spatial.distance import cdist
    c = np.array([[x, y, z] for x in (0, 1000.) for y in (0, 1000.) for z in (0, 500., 1000., 1500, 2000)])
    def solve(p, v):
        o, s = p.mean(0), np.linalg.norm(p - p.mean(0), axis=1).max()
        u = (p - o) / s
        P = np.c_[np.ones(len(u)), u]
        w = np.linalg.solve(np.block([[-cdist(u, u), P], [P.T, np.zeros((4, 4))]]), np.r_[v, np.zeros((4, 3))])
        return dict(centre=o.tolist(), scale=s, control_points=p.tolist(), weights=w[:-4].tolist(), affine=w[-4:].tolist())
    d = np.zeros_like(c)
    d[:, 0] = np.exp(-((c[:, 2] - 1000) / 500) ** 2)
    f = dict(model="thin-plate-spline", kernel="-r", **solve(c, d))
    if inverse:
        f["inverse"] = solve(c + d, -d)
    return dict(transformation_matrix=np.eye(4)[:3].tolist(), fixed_volume="20250101000000-old", moving_volume="20260101000000-new", deformation=f), c, d


def test_spline_is_read_and_inverted():
    r, c, d = spline_link()
    l = link.Link.parse(r, "f")
    assert np.allclose(l(c), c + d, atol=1e-6)
    assert np.abs(l.inverse()(l(c)) - c).max() < 1e-6
    A, t = l.local([500, 500, 700])
    assert np.allclose(A @ [500, 500, 700] + t, l([500, 500, 700]))


def test_bent_link_without_inverse_refuses():
    l = link.Link.parse(spline_link(False)[0], "f")
    with pytest.raises(ValueError, match="no inverse"):
        l.inverse()


def test_shipped_links():
    c = link.catalogue()
    assert len(c) == 21
    for l in c:
        p = np.array([[2500., 2500, 3000], [2000, 3000, 9000]])
        assert np.abs(l.inverse()(l(p)) - p).max() < 0.1, l.src
        assert l.info["error"]["median"] < l.info["no_link"]["median"] and l.info["moving_volume"][:14] == l.src[:14]


def test_chain():
    a = link.Link(np.diag([0.25, 0.25, 0.25, 1]), "20200101000000", "20210101000000")
    b = link.Link([[1, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, -2]], "20210101000000", "20220101000000")
    c = link._route([a, b], "20200101000000", "20220101000000")
    assert np.allclose(c([400, 400, 400]), [105, 100, 98]) and np.allclose(c.inverse()(c([1, 2, 3])), [1, 2, 3])
    assert link._route([a], "20200101000000", "20220101000000") is None


def test_fit_ignores_outliers_and_reports_honest_error():
    r = np.random.default_rng(0)
    X = r.uniform(0, 1, (200, 3)) * [5000, 5000, 20000]
    M = np.array([[1, 0, 0, 2.], [0, 1, 0, -1], [0, 0, 1.003, -8]])
    Y = X @ M[:, :3].T + M[:, 3] + r.normal(0, 0.2, X.shape)
    Y[:10] += 40
    m, s = fit.solve(X, Y)
    N = m["matrix"]
    assert m["bend"] is None and m["helix"] is None
    assert np.allclose(N[:, 3], M[:, 3], atol=0.3) and abs(N[2, 2] - 1.003) < 2e-5
    assert s["used"] == 190 and s["error"]["median"] < 0.5 and s["error"]["p95"] > 0.4


def test_write_and_read(tmp_path):
    v = np.random.default_rng(0).integers(0, 255, (70, 50, 90)).astype(np.uint8)
    f = lambda a, b: np.pad(v[tuple(slice(i, j) for i, j in zip(a, b))], [(0, max(0, j - max(n, i))) for i, j, n in zip(a, b, v.shape)])
    write_ome(str(tmp_path / "v.zarr"), f, v.shape, np.uint8, chunk=32, levels=2)
    w = Volume(str(tmp_path / "v.zarr"))
    assert (w.block((0, 0, 0), v.shape) == v).all()
    assert (w.block((-3, 0, 0), (2, 5, 5))[:3] == 0).all() and (w.block((-3, 0, 0), (2, 5, 5))[3:] == v[:2, :5, :5]).all()
    d = Volume(str(tmp_path / "v.zarr"), 1).block((0, 0, 0), (10, 10, 10))
    assert np.abs(d - v[:20, :20, :20].reshape(10, 2, 10, 2, 10, 2).mean((1, 3, 5))).max() <= 0.5


def test_finer_source_lands_in_place(tmp_path):
    """A blob in a 4x finer volume must land at its place in the coarse target."""
    z = np.stack(np.meshgrid(*[np.arange(256)] * 3, indexing="ij"), -1)
    v = np.where(np.linalg.norm(z - 160, axis=-1) < 24, 200, 0).astype(np.uint8)
    f = lambda a, b: v[tuple(slice(i, j) for i, j in zip(a, b))]
    write_ome(str(tmp_path / "s.zarr"), f, v.shape, np.uint8, chunk=64, levels=3)
    write_ome(str(tmp_path / "20210101000000.zarr"), lambda a, b: np.zeros(b - a, np.uint8), (64, 64, 64), np.uint8, chunk=64, levels=1)
    s = (1 / 4, -3 / 8)                                                 # voxel centres
    l = link.Link([[s[0], 0, 0, s[1] + 4], [0, s[0], 0, s[1]], [0, 0, s[0], s[1]]], "20200101000000", "20210101000000")
    items.volume(str(tmp_path / "s.zarr"), str(tmp_path / "o.zarr"), l, str(tmp_path / "20210101000000.zarr"), levels=1, scale=1, chunk=64)
    o = Volume(str(tmp_path / "o.zarr")).block((0, 0, 0), (64, 64, 64)).astype(float)
    c = (np.indices(o.shape) * o).sum((1, 2, 3)) / o.sum()
    assert np.allclose(c, [160 / 4 - 3 / 8, 160 / 4 - 3 / 8, 160 / 4 - 3 / 8 + 4], atol=0.05)


def test_cli_errors(capsys, tmp_path):
    assert cli.main(["points", "x", "y", "--from", "20990101000000", "--to", "20990101000001"]) == 1
    assert "no link" in capsys.readouterr().err
    assert cli.main(["links"]) == 0
    f = tmp_path / "p.json"
    json.dump({"control_points": [{"x": 2500, "y": 2500, "z": 10000}]}, open(f, "w"))
    assert cli.main(["points", str(f), str(tmp_path / "q.json"), "--from", "20250804134230", "--to", "20261223201937"]) == 0
    assert abs(json.load(open(tmp_path / "q.json"))["control_points"][0]["z"] - 10000) > 10


def test_cli_nested_surfaces(tmp_path):
    """Datasets that keep a second version inside a surface folder (raw/) must keep both."""
    from test_items import make
    s, _ = make(tmp_path)
    (tmp_path / "s" / "raw").mkdir()
    for a in "xyz":
        (tmp_path / "s" / "raw" / (a + ".tif")).write_bytes((s / (a + ".tif")).read_bytes())
    ids = ["--from", "20250804134230", "--to", "20261223201937"]
    assert cli.main(["surface", str(s), str(tmp_path / "o"), *ids]) == 0
    assert (tmp_path / "o" / "x.tif").exists() and (tmp_path / "o" / "raw" / "z.tif").exists()
    assert cli.main(["surface", str(s), str(tmp_path / "o"), *ids]) == 1


def test_fit_bends_only_when_the_points_do():
    r = np.random.default_rng(1)
    X = r.uniform(0, 1, (300, 3)) * [5000, 5000, 20000]
    Y = X + np.c_[3 * np.sin(X[:, 2] / 4000), np.zeros((300, 2))] + r.normal(0, 0.1, X.shape)
    t, s = register.document(X, Y, "20200101000000", "20210101000000")
    assert "deformation" in t and "helix" not in s and s["error"]["median"] < 0.4 < 0.7 < s["error_matrix_only"]["median"]
    l = link.Link.parse(t, "a", s)
    assert np.abs(l.inverse()(l(X)) - X).max() < 0.05 and np.median(np.linalg.norm(l(X) - Y, axis=1)) < 0.3


def test_link_file_direction(tmp_path):
    f = str(tmp_path / "l.json")
    t = dict(transformation_matrix=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 20]], fixed_volume="20200101000000-old")
    register.save(f, t, dict(moving_volume="20210101000000-new"))
    def z(*a):
        q = str(tmp_path / f"{len(list(tmp_path.iterdir()))}.json")
        json.dump({"control_points": [{"x": 5, "y": 5, "z": 100}]}, open(tmp_path / "in.json", "w"))
        assert cli.main(["points", str(tmp_path / "in.json"), q, "--link", f, *a]) == 0
        return json.load(open(q))["control_points"][0]["z"]
    assert cli.main(["points", "x", "y", "--link", f]) == 1 and z("--to", "20200101000000", "--inverse") == 80
    assert z("--from", "20200101000000", "--to", "20210101000000") == 80 and z("--to", "20200101000000") == 120
    assert cli.main(["points", "x", "y", "--link", f, "--from", "20220101000000"]) == 1


def test_scale_and_umbilicus_follow_the_voxel_size(tmp_path):
    from test_items import make
    s, _ = make(tmp_path)
    l = link.Link(np.diag([0.25, 0.25, 0.25, 1]), "20200101000000", "20210101000000")
    items.surface(str(s), str(tmp_path / "o"), l)
    assert np.allclose(json.load(open(tmp_path / "o" / "meta.json"))["scale"], [0.2, 0.2])
    json.dump(dict(metadata=dict(volume="old", voxelsize_um=2.4, volume_slices=9), control_points=[dict(x=4, y=4, z=4)]), open(tmp_path / "u.json", "w"))
    items.points(str(tmp_path / "u.json"), str(tmp_path / "v.json"), l)
    assert json.load(open(tmp_path / "v.json"))["metadata"] == {"volume": "20210101000000"}


def test_holes_are_those_of_vc3d():
    assert items.valid(np.array([[0, 5, 1.], [5, -1, 5], [5, 5, 0], [np.nan, 1, 1]])).tolist() == [True, False, False, False]


def test_output_folder_is_not_mixed(tmp_path):
    o = str(tmp_path / "PHerc_x.zarr")
    make = lambda a, b: np.full(b - a, 10, np.uint8)
    for lo, hi in (((0, 0, 0), (32, 32, 32)), ((0, 0, 32), (32, 32, 64))):
        write_ome(o, make, (32, 32, 65), np.uint8, chunk=32, levels=2, lo=lo, hi=hi, meta=dict(carryover=dict(source="a")))
    assert (Volume(o, 1).block((0, 0, 0), (16, 16, 32)) == 10).all()
    with pytest.raises(FileExistsError):
        write_ome(o, make, (32, 32, 65), np.uint8, chunk=32, levels=2, meta=dict(carryover=dict(source="b")))


def test_masks_stay_thin():
    v = np.zeros((20, 20, 20), bool)
    v[10] = True
    read = lambda a, b: v[tuple(slice(i, j) for i, j in zip(a, b))]
    o = items.resample(read, v.shape, link.Link([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.1]], "a", "b"), (0, 0, 0), (20, 20, 20))
    assert o[:, 10, 10].sum() == 1


def test_surface_of_another_volume_is_refused(tmp_path, capsys):
    from test_items import make
    s, _ = make(tmp_path)
    old, new = "20250804134230", "20261223201937"
    assert cli.main(["surface", str(s), str(tmp_path / "o"), "--from", old, "--to", new]) == 0
    assert cli.main(["surface", str(tmp_path / "o"), str(tmp_path / "p"), "--from", old, "--to", new]) == 1
    assert "is on volume " + new in capsys.readouterr().err
    assert cli.main(["surface", str(tmp_path / "o"), str(tmp_path / "p"), "--from", old, "--to", new, "--inverse"]) == 0


def stepped(n=700):
    """A scan pair with the once-per-turn step, plus measuring noise."""
    r = np.random.default_rng(3)
    X = r.uniform(0, 1, (n, 3)) * [4000, 4000, 15000] + [500, 500, 500]
    h = dict(pitch=1054., centre=[2400., 2600.], phase=0.3, sign=1, step=[0, 0.05, 2.5])
    A = np.array([[1, 0, 0, 1.], [0, 1, 0, -1], [0, 0, 0.997, 12]])
    return X, X @ A[:, :3].T + A[:, 3] + helix.offset(X, h) + r.normal(0, 0.12, X.shape), A, h


def test_step_per_turn_is_found_and_kept_through_files(tmp_path):
    X, Y, A, h = stepped()
    t, s = register.document(X, Y, "20200101000000", "20210101000000")
    assert s["error"]["median"] < 0.4 and s["error_matrix_only"]["median"] > 0.6 and abs(s["step_per_turn"] - 2.5) < 0.15
    register.save(str(tmp_path / "l.json"), t, s)
    l = link.Link.read(str(tmp_path / "l.json"))
    true = lambda p: p @ A[:, :3].T + A[:, 3] + helix.offset(p, h)
    p = np.random.default_rng(4).uniform(0, 1, (4000, 3)) * [4000, 4000, 14000] + [500, 500, 1000]
    e = np.linalg.norm(l(p) - true(p), axis=1)
    assert np.median(e) < 0.1 and (e > 1).mean() < 0.02
    b = np.linalg.norm(l.inverse()(l(p)) - p, axis=1)                   # only points right at the jump may not come back exactly
    assert np.median(b) < 0.05 and (b > 0.5).mean() < 0.01
    assert np.allclose(l.near([2000, 2000, 5000])(p[:5]), l(p[:5]))


def test_volume_follows_the_step():
    X, Y, A, h = stepped()
    t, s = register.document(X, Y, "20200101000000", "20210101000000")
    l = link.Link.parse(t, "20210101000000", s).inverse()               # old -> new
    read = lambda a, b: np.broadcast_to(np.arange(a[0], b[0], dtype=np.float32)[:, None, None], b - a).copy()       # value = old z
    lo, hi = np.array([5000, 2000, 2000]), np.array([5100, 2050, 2050])
    o = items.resample(read, (15000, 5000, 5000), l, lo, hi)
    g = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1)[..., ::-1]
    assert np.allclose(o, l.inverse()(g)[..., 2], atol=0.01)


def test_links_prints_the_old_to_new_matrix(capsys):
    assert cli.main(["links", "pherc0814"]) == 0
    m = np.array([[float(v) for v in r.split()] for r in capsys.readouterr().out.strip().splitlines()])
    l = next(l for l in link.catalogue() if l.info["scroll"] == "PHerc0814")
    p = np.array([3000., 3500, 9000])
    q = m[:, :3] @ p + m[:, 3]
    assert np.allclose(np.asarray(l.matrix)[:3, :3] @ q + np.asarray(l.matrix)[:3, 3], p, atol=1e-3)


def test_a_local_folder_named_like_the_scroll_does_not_hide_the_open_data(tmp_path, monkeypatch):
    from carryover.volume import Store
    (tmp_path / "PHerc0814").mkdir()
    monkeypatch.chdir(tmp_path)
    assert Store("PHerc0814/volumes/x.zarr/0").remote
    (tmp_path / "PHerc0814/volumes/x.zarr/0").mkdir(parents=True)
    assert not Store("PHerc0814/volumes/x.zarr/0").remote


def test_the_scan_and_its_counterpart_are_found_by_themselves(tmp_path):
    ids = {"20250804134230", "20261223201937", "20250521151220"}
    d = tmp_path / "20250925182632-on-20250804134230-9.362um.tifxyz"
    d.mkdir()
    assert cli._source(str(d), ids) == "20250804134230"
    (d / "meta.json").write_text('{"target_volume": "20250521151220"}')
    assert cli._source(str(d), ids) == "20250521151220"                    # meta.json is right when the name says otherwise
    assert cli._source(str(tmp_path / "mine"), ids) is None


def test_a_folder_goes_on_after_a_bad_surface(tmp_path, capsys):
    import json, shutil
    import numpy as np, tifffile
    from carryover import cli, link
    l = [l for l in link.catalogue() if l.info["scroll"] == "PHerc0814"][0]
    for n, v in (("a", l.dst), ("b", "20250728140407"), ("c", l.dst)):
        d = tmp_path / "in" / n
        d.mkdir(parents=True)
        for k, a in enumerate("xyz"):
            tifffile.imwrite(d / f"{a}.tif", np.full((4, 4), 3000 + 10 * k, np.float32))
        json.dump(dict(target_volume=v), open(d / "meta.json", "w"))
    assert cli.main(["surface", str(tmp_path / "in"), str(tmp_path / "out"), "--from", l.dst[:14]]) == 1
    assert (tmp_path / "out/a/x.tif").exists() and (tmp_path / "out/c/x.tif").exists() and not (tmp_path / "out/b").exists()


def test_points_far_outside_get_a_warning_and_other_json_a_clear_error(tmp_path, capsys):
    import json
    from carryover import cli
    p = tmp_path / "p.json"
    json.dump(dict(control_points=[dict(x=3000, y=3000, z=999999)]), open(p, "w"))
    assert cli.main(["points", str(p), str(tmp_path / "o.json"), "--from", "20250804134230"]) == 0
    assert "warning" in capsys.readouterr().err
    json.dump(dict(other=1), open(p, "w"))
    assert cli.main(["points", str(p), str(tmp_path / "q.json"), "--from", "20250804134230"]) == 1
    assert "control_points" in capsys.readouterr().err


def test_register_keeps_existing_files(tmp_path):
    from carryover import cli
    f = tmp_path / "l.info.json"
    f.write_text("keep")
    assert cli.main(["register", "a", "b", str(tmp_path / "l.json")]) == 1
    assert f.read_text() == "keep"
