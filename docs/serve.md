# The new scan in old voxels, without converting anything

```
carryover serve PHerc0814
```

prints an address on your computer. Behind it is the new scan as a normal OME-Zarr, on the voxel grid of the **old** scan. Every surface, patch, label or prediction made on the old scan fits it as it is. Chunks are computed when a program asks for them, and the once-per-turn jump is taken out on the way.

| Switch | What it does |
|---|---|
| `--frame new` | the other way round: the old scan in the voxels of the new one |
| `--cubic` | cubic instead of linear interpolation: keeps the finest detail, two to five times the computing |
| `--port`, `--host` | default 8740, and only this computer can connect |
| `--cache DIR`, `--cache-gb N` | finished chunks are kept in `~/.cache/carryover`, up to 10 GB, the least recently used deleted first |
| `--cors` | lets web pages such as Neuroglancer read it |
| `--link FILE --old VOLUME --new VOLUME` | your own scan pair, with a link from `carryover register` |
| `--save OUT --box Z0 Z1 Y0 Y1 X0 X1` | writes that region to disk instead of serving |

**VC3D:** File, Attach Remote Zarr, paste the address. VC3D knows it as a volume of its own. If your surfaces do not show on it, choose Register Transform in the Transforms panel, pick the old volume and enter `1 0 0 0`, `0 1 0 0`, `0 0 1 0` as the matrix. This is from its source code; we have not clicked through it.

**Python**, no server needed:

```
from carryover import aligned
v = aligned.open("PHerc0814")                # also frame="new", level=2, cubic=True
v[9000:9128, 2600:2728, 2600:2728]           # numpy array; v.shape is that of the old volume
```

It can be passed to PyTorch workers. A voxel has the same value however you ask for it, and the same as over http.

## Exactly what you get

- **Levels:** each pyramid level is computed from the same level of the source. The open data makes each level as the mean of 2×2×2 voxels, on the old and the new scans (we checked levels 0 to 3 of both PHerc 0814 scans), so voxel i of level n is centred at (i + ½)·2ⁿ − ½. We use that and write it in `.zattrs`.
- **Mask and edges:** 0 where the scan you see is blanked or has ended. It is the mask of the scan shown, not of the grid: where the two masks differ, you can see papyrus where the old scan was blank, or the reverse. Next to a mask, values fade to 0 within one voxel.
- **The jump:** every voxel is taken from its own side, a clean cut with no blending. In old voxels, about 2.5 slices of the new scan are left out at the jump, because the old scan has no room for them. With `--frame new`, about 2.5 slices of the old scan show twice.
- **Errors:** an empty chunk is a 404, as zarr expects. A chunk that could not be computed (no network, damaged source) is a 502 with the reason, never a silent hole.
- **Another link has another address**, because viewers keep chunks by address.

## Measured (25 December 2026)

One published surface per scroll, 9 layers, drawn by the organisers' `vc_render_tifxyz` (their `edge` image, a build of May 2026), with every volume read over http from this server. "Served": the old surface, untouched, on the served volume. "Moved": the surface after `carryover surface`, on the new scan. Numbers are correlations of the pictures; 1 is identical.

| | Served against moved | Served against old scan | Moved against old scan | Not moved, new scan |
|---|---|---|---|---|
| PHerc 0814, 800² pixels | 0.991 | 0.974 | 0.951 | 0.055 |
| PHerc 0009B, 1200² pixels | 0.990 | 0.945 | 0.930 | 0.318 |
| – over 100 slices from the jump | 0.993 | 0.966 | 0.953 | 0.338 |
| – within 10 slices of the jump | 0.923 | 0.842 | 0.835 | 0.258 |

- Both ways agree. Near the jump both get worse, neither clearly better: there the link itself is less certain.
- "Served against old scan" is higher only because interpolating twice smooths. Linear serving loses about 23% of the finest detail (below about 1 voxel) in these pictures. With `--cubic` it is 4%, and the agreement with "moved" is 0.994 (PHerc 0009B). Even linear keeps more fine detail than the old scan.
- Papyrus of the served and the old volume lay 0.04 to 0.4 voxels of that level apart, at 5 places, levels 0 to 2, both frames.
- **Speed**, full-size chunks of 128³ not seen before, download included, on a busy 4-core machine: 2.4 to 3.3 per second with one thread, 5 to 8 with four. From the cache: about 400 per second.
- The reader VC3D uses today (villa's `vc_reader`, built from its source of 25 December) got the same voxels as Python at levels 0, 1 and 3 on both scrolls, and the right voxel size. So does `zarr` 3.5, on a small test volume at all levels.

**Not tested:** the VC3D window itself, Neuroglancer, several people on one server, the other 19 scrolls, and work made on 2.4 µm scans.
