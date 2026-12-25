import json
import struct

import numcodecs
import numpy as np
import pytest
import tifffile

from carryover import dataset
from carryover.volume import Volume, write_ome


def test_canvas_rule_and_area_average():
    # vc_render_tifxyz: the middle of the canvas lies on node nodes / 2, one pixel is nodes / pixels
    assert dataset.grid(99.5, 200, 10) == 5
    assert np.isclose(dataset.grid(120, 200, 10) - dataset.grid(100, 200, 10), 1)
    a = np.zeros((90, 120), np.uint8)
    a[30:60, 40:80] = 255                                               # 3 source pixels per output pixel, and 2.5
    assert np.allclose(dataset.window(a, (0, 30, 0, 40), (30, 40), rows=7)[10:20, 13:27].mean(), 1, atol=0.06)
    for size in (30, 40), (36, 48):
        w = dataset.window(a, (0, size[0], 0, size[1]), size, rows=7)
        assert np.isclose(w.mean(), a.mean() / 255, atol=1e-3)
        assert np.allclose(dataset.window(a, (5, 21, 6, 33), size), w[5:21, 6:33], atol=1e-6)


def test_layers_follow_the_surface_and_run_against_the_normal(tmp_path):
    # the value of the volume is its x. The sheet lies at x = 30 + z / 10, rows run along z and columns along y
    v = np.broadcast_to(np.arange(80, dtype=np.uint8), (96, 96, 80)).copy()
    write_ome(str(tmp_path / "v.zarr"), lambda a, b: v[a[0]:b[0], a[1]:b[1], a[2]:b[2]], v.shape, np.uint8, chunk=32, levels=1)
    r, c = np.mgrid[0:5, 0:5] * 20.0
    p = np.stack([30 + r / 10, c + 4, r + 4], -1)
    n, ok = dataset.normals(p, np.ones((5, 5), bool))
    assert ok.all() and np.allclose(np.abs(n[2, 2]), [0.995, 0, 0.0995], atol=1e-3)
    size, box, L = (100, 100), (8, 72, 8, 72), 9
    x, valid = np.zeros((L, 64, 64), np.uint8), np.zeros((64, 64), bool)
    dataset.render(Volume(str(tmp_path / "v.zarr")), p, n, ok, size, box, L, x, valid, tile=32)
    assert valid.all()
    row = 30 + dataset.grid(np.arange(8, 72), 100, 5) * 2               # x of the sheet at each pixel row
    want = row[None] - n[2, 2, 0] * (np.arange(L) - 4)[:, None]
    assert np.abs(x.astype(float) - want[:, :, None]).max() <= 0.55


def test_label_files(tmp_path):
    m = np.zeros((200, 300), bool)
    m[130:140, 20:290] = True
    dataset.write_label(str(tmp_path / "p_inklabels.zarr"), m, 9.362)
    v = Volume(str(tmp_path / "p_inklabels.zarr"), 0)
    b = v.block((0, 0, 0), v.shape)
    assert v.shape == (65, 200, 300) and np.array_equal(b[32] == 255, m) and not b[:32].any() and not b[33:].any()
    assert Volume(str(tmp_path / "p_inklabels.zarr"), 5).shape == (65, 7, 10)
    assert np.array_equal(tifffile.imread(tmp_path / "p_inklabels.tif") == 255, m)


def test_reviewed_label_arrays():
    # one shard of 2 x 2 blocks, 4 x 4 each; the second block is empty
    a = np.arange(64, dtype=np.uint8).reshape(8, 8)
    data, index = b"", b""
    for i, j in np.ndindex(2, 2):
        if (i, j) == (0, 1):
            index += struct.pack("<QQ", 2 ** 64 - 1, 2 ** 64 - 1)
            continue
        c = numcodecs.Blosc(cname="zstd").encode(a[i * 4:i * 4 + 4, j * 4:j * 4 + 4].copy())
        index += struct.pack("<QQ", len(data), len(c))
        data += c
    inner = dict(chunk_shape=[4, 4], codecs=[dict(name="bytes"), dict(name="blosc")])
    meta = dict(shape=[8, 7], data_type="uint8", chunk_grid=dict(configuration=dict(chunk_shape=[8, 8])), codecs=[dict(name="sharding_indexed", configuration=inner)])
    files = {"k/zarr.json": json.dumps(meta), "k/c/0/0": data + index + b"crc4"}
    s = dataset.Shards("k", files.get)
    want = a[:, :7].copy()
    want[:4, 4:] = 0
    assert np.array_equal(s[0:8, 0:7], want) and np.array_equal(s[3:6, 2:5], want[3:6, 2:5])
    meta["codecs"] = [dict(name="bytes")]
    with pytest.raises(ValueError, match="not a label"):
        dataset.Shards("k", {"k/zarr.json": json.dumps(meta)}.get)
