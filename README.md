# Carryover

**Use the work you already have on the new scroll scans.**

On 23 December 2026 most Herculaneum scrolls got a sharper reconstruction (`vctomo` in the volume name). Its voxels do not line up with the older ones: positions drift along the scroll, by up to 73 voxels. A surface traced on the old scan, opened on the new one, cuts through the wrong sheets.

![Cuts through the sheet](docs/cuts.png)

*PHerc 0814, a published surface at three random places. Left: the old scan. Middle: the new scan with the surface (orange) as it was. Right: the new scan with the surface moved.*

Carryover holds a measured link between the old and the new scan for all 21 scrolls that have both, and moves your files across it:

| You have | Command |
|---|---|
| Surfaces (tifxyz) | `carryover surface` |
| Surface, fibre or label predictions (OME-Zarr) | `carryover volume` |
| Point collections, umbilicus | `carryover points` |
| Ink labels, and you want to train on the new scan | `carryover dataset PHerc0814` |
| Anything on the old scan, and you do not want to convert it | `carryover serve PHerc0814` |
| Nothing yet: every published surface of a scroll | `carryover published PHerc0814 out/` |

The grid of a surface does not change, so **ink labels and flattened images keep fitting it**. That turns the published labels into training data for the new scans.

Work made on the finer 2.4 µm scans moves too: Carryover joins its links with the organisers' links (give both `--from` and `--to`).

**Ready to load:** [149 published surfaces of eight scrolls on the new scans](https://github.com/vidigoat/carryover/tree/surfaces), each with its measured fit, and the 8,371 [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) patches (Samir Lerognon, MIT) that lie on 19 of these scrolls, checked one by one: 0.15 voxels off in the median, 95% within 0.47.

## Install

```
pip install git+https://github.com/vidigoat/carryover
```

Python 3.12 or newer, no GPU. Scans are read from the open data as needed.

## Use

```
carryover surface mine.tifxyz moved.tifxyz
```

That is all for a surface from VC3D or the open data: it says which scan it was made on, and Carryover picks the new one. Try it on a published surface, then measure the result against both scans and draw the picture above (about half a minute):

```
S=PHerc0814/segments/20250925182632-auto_grown_20250925182632715/mesh/20250925182632-on-20250804134230-9.362um.tifxyz/
carryover surface $S moved.tifxyz
carryover surface moved.tifxyz back.tifxyz          # and back again
carryover check back.tifxyz moved.tifxyz --picture cuts.png
```

The input can be a tifxyz folder, a folder of them, or a key in the open data bucket. If a file does not say its scan, add `--from`; `carryover links` lists all pairs and their error.

`offset` is the distance left between the same papyrus in both scans, in voxels; `across_sheet` is the part of it that crosses the sheet, which is what ink reading suffers from. Below 1 is good.

Move part of a surface prediction. The box is `z0 z1 y0 y1 x0 x1` in voxels of the new scan, rounded out to chunks of 128. A 512³ box takes about half a minute; without `--box` the whole scroll is written, which takes hours and a lot of disk.

```
P=PHerc0814/representations/predictions/surfaces/20250804134230-surface-20260413222639-surface-m7-L0-th0.2.zarr
carryover volume $P moved.zarr --box 3000 3512 2000 2512 2000 2512
```

Values are interpolated. Add `--labels` for class labels, or to keep a 0/255 mask at two values.

```
carryover points umbilicus.json moved.json --from 20250804134230
carryover published PHerc0814 out/ --check 16          # every published surface of a scroll
carryover register OLD_VOLUME NEW_VOLUME link.json     # a scan pair we do not have, about 3 minutes
carryover dataset PHerc0814 20260226000000 out/        # layers of the new scan with their ink label, to train on
carryover surface mine.tifxyz moved.tifxyz --link link.json --to NEW_ID
```

- **Without moving anything:** `carryover serve PHerc0814` shows the new scan in the voxels of the old one as an OME-Zarr on your computer, so old surfaces, labels and predictions fit as they are. In Python: `aligned.open("PHerc0814")[z0:z1, y0:y1, x0:x1]`. [How to use it, and what was tested](docs/serve.md).
- **Training data:** `carryover dataset PHerc0814` lists the pieces with an ink label and says what kind of label each has. [What the labels are, and what is in the files](docs/dataset.md).
- **Volumes** are given as an id of a linked scroll, a bucket key, an https address or a local folder. Plain OME-Zarr and `.vcd3d.zarr` both work.
- **Going back:** swap `--from` and `--to`, or add `--inverse`.
- **Safety:** a surface that says it belongs to another volume is refused, and so is a wrong target or an output that holds other data.

## How well it works

<!--r-->
**The links.** Without a link, matched papyrus is 7 to 37 voxels away (median per scroll) and up to 73 at worst. With ours, the median error on held-out bands is 0.1 to 0.6 voxels (20 scrolls). 16 of them bend: there the bend predicted unseen bands better than one matrix, and is stored in the organisers' spline format. 11 have the step. For two of the 21 scan pairs, PHerc 0172 and 0306B, the organisers have published their own link (checked 25 December 2026). For 19 pairs two other people have published links as well, see [Other tools](#other-tools).

**Against the organisers.** On PHerc 0306B they published the same surface on both scans. We measured both versions at the same 80 random places: theirs is 0.78 voxels off (95% within 1.15), ours 0.41 (95% within 0.55). Most of that is along the sheet: across it, which matters most for ink, both are about 0.2 off. Over the whole scroll their link leaves 0.81 voxels and ours 0.32, but near the jump described below ours has more large errors (95% within 1.81, against 1.53).

**On published surfaces.** We moved 149 published surface files, all we found on these scrolls except PHerc 0172, which the organisers moved themselves. We then measured the distance left between the same papyrus in both scans, at random places on them. A place counts as measured when the two scans match clearly there: 2,260 of 2,384 did. The rest say nothing either way, for example because they lie outside the scan or in a gap. Some files are two versions of one surface. The places are new, but the matching method is the one that made the links:

| Scroll | Surfaces | Places measured | Distance left, median (voxels) | Worst surface | Places over 2 voxels off across the sheet |
|---|---|---|---|---|---|
| PHerc 0009B | 18 | 275 of 288 | 0.14 | 0.21 | 0.7% |
| PHerc 0139 | 76 | 1216 of 1216 | 0.15 | 0.34 | 0.0% |
| PHerc 0211 | 1 | 16 of 16 | 0.17 | 0.17 | 0.0% |
| PHerc 0306B | 1 | 16 of 16 | 0.40 | 0.40 | 0.0% |
| PHerc 0343 | 1 | 16 of 16 | 0.21 | 0.21 | 0.0% |
| PHerc 0343P | 8 | 124 of 128 | 0.15 | 0.27 | 0.0% |
| PHerc 0814 | 26 | 416 of 416 | 0.11 | 0.15 | 0.0% |
| PHerc 1447 | 18 | 181 of 288 | 0.17 | 0.25 | 0.0% |

**Ink reading.** Ten published pieces on these scrolls have ink labels that the organisers republished after a review. The same public ink model ([Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), unchanged) read 142 blocks of about 2.5 mm on them. Blocks and rules were fixed before scoring. Average precision against the reviewed label, 1 is perfect:

| Pieces | Old scan | New scan, surface as it was | New scan, surface moved |
|---|---|---|---|
| PHerc 0814 (1 piece, 6 blocks) | 0.84 | 0.50 | **0.84** |
| PHerc 0139 (8 pieces, 112 blocks) | 0.81 | 0.79 | **0.83** |
| PHerc 0009B (1 piece, 24 blocks) | 0.89 | 0.90 | **0.90** |
| Mean of the ten pieces | 0.82 | 0.77 | **0.84** |

![Reviewed label and ink readings](docs/ink.png)

Moving the surface gains 0.064 on the new scan (95% interval 0.049 to 0.078). Where the two scans happen to lie close together, as on the PHerc 0009B piece, it changes little. The interval covers other places on these pieces, not other scrolls. The model was trained on all ten pieces on the old scan, and at least five of the labels were drawn on it, which favours the old scan.

**On a scroll the models never saw.** By their authors' account, [Reader V3](https://github.com/DomRusso2/reader-v3) and [Argus V3](https://github.com/ruiconte/ink-swarm) were not trained on PHerc 1447. We scored both on 24 blocks of its windings 58 and 60, against ink labels by Youssef Nader:

| Model | Old scan | New scan, surface as it was | New scan, surface moved |
|---|---|---|---|
| Reader V3 | 0.68 | 0.46 | **0.72** |
| Argus V3 | 0.70 | 0.48 | **0.74** |

A third of the area is ink, so a random reading scores about 0.32. This is two windings of one scroll, and the unmoved readings were added after the first scores were known. A newer model, Reader V5, scores the same on both scans (0.74).

**Is the new scan worth it?** A little, so far. On the ten pieces above the new scan scores 0.014 higher than the old one (0.006 to 0.021). On 19 pieces with ink-model maps as reference, it scores 0.031 higher on average on the 17 whose map comes from a finer scan, and lower on PHerc 0211 and 0306B, whose map comes from the old scan. That second comparison was not planned beforehand. [All 19 pieces](docs/ink-old-new.md).

This is one area per scroll, so read it as a demonstration, not a benchmark. How much is lost without moving depends on how far the scans have drifted at that height: PHerc 0814 loses nearly everything, PHerc 0139 little.
<!--/r-->

## How it works

1. A coarse search at 1/8 size finds the drift along the scroll.
2. At up to 700 places on papyrus, spread over the whole height, blocks of 96³ voxels from both scans are matched by phase correlation, to a fraction of a voxel.
3. A matrix is fitted with outliers removed. The error we report is measured on height bands the fit never saw, outliers included.
4. Two corrections are added where they predict unseen bands better: a smooth bend, and the step described below.

Links are stored in the organisers' `transform.json` format (schema 1.1 and 1.3). All 21 files pass their schema, and for the smooth part of a link their own code gives the same positions as ours. Carryover also reads the bent (thin-plate spline) links of that format, in both directions, and refuses a bent link that has no inverse instead of ignoring the bend.

## A hidden step in the 8.6 µm scans

![The step](docs/step.png)

*Each dot is one patch of papyrus matched between the old and the new scan. After the best matrix and with the jump left in, its position along the scroll drifts by about 2.5 voxels and then snaps back, once per turn of the scan.*

Eleven of the older 8.6 µm scans show this jump against their new reconstruction: PHerc 0009B, 0175B, 0268, 0306B, 0343, 0343P, 0483A, 0490A, 0490B, 1218 and 1447. A turn is about 1,054 slices, and the jump lies on a spiral surface, so it is easy to miss. We found it on our own, but [vctomo-align](https://github.com/AndreasHad04/vctomo-align) published the same pattern first, with one formula for all these scans. The older 9.4 µm scans we compared do not show it. Three of them (PHerc 0125, 0211 and 0257) instead miss single slices, a shift of one voxel that Carryover does not correct; [vctomo-align](https://github.com/AndreasHad04/vctomo-align) found this, and our landmarks agree.

Carryover fits the spiral and takes the jump out. On published surfaces that brings PHerc 0009B from 0.76 to 0.14 voxels, and PHerc 1447 from 0.70 to 0.17. The code is in `carryover/helix.py`, and the pitch, centre, phase and size are stored with each link.

**Where it comes from.** The scanner lifted the scroll slightly further per turn than the scan's record says. The organisers measured this from the raw images of one of these scrolls, PHerc 0343P: 0.32% too far, or 3.4 slices per turn ([their report](https://github.com/ScrollPrize/villa/blob/main/foundation/vc_tomography/docs/explained/helical_pair.html)). Our link for that scroll, measured only from the two finished volumes, gives 0.33%. The new reconstructions use the corrected travel. In the old ones, part of the mismatch shows up as stretch and the rest as the jump. That the old ones used the recorded travel is our conclusion from these numbers.

The jump is not perfectly sharp. Within about 100 slices of it, a fifth of the scroll's height, the old scan seems to blend two turns, and a second, independent matching method finds a median error of 0.5 to 1 voxel there on PHerc 0009B and 0343P, against 0.2 farther away. Right at the jump a place can end up on its wrong side and be off by the full 2.5 voxels.

## Other tools

Two public repositories solve the same problem for 19 of the 21 pairs, and both were public before this one; we found them only afterwards:

- [vctomo-align](https://github.com/AndreasHad04/vctomo-align) moves meshes, their labels and points in both directions and has 103 moved segments to download. It found the same once-per-turn pattern in the 8.64 µm scans, with one formula for all of them.
- [scroll-relink](https://github.com/milosontheGIT/scroll-relink) measures links by itself, moves traces, and also links four other scan pairs.

What Carryover has besides: the new scan shown live in old voxels (`carryover serve`), whole prediction and label volumes (OME-Zarr), links from the 2.4 µm scans joined with the organisers' ones, PHerc 0172 and 0306B, a link fitted per scroll in the format's own spline, and training pieces for ink models with a position grade.

`foundation/volume-registration` in the villa repository measures links with a person in the loop, starting from a rough transform, and VC3D can show or render a surface through such a link. Use them when you need a reviewed link. Carryover adds the measured links for these 21 pairs, a start that needs no rough transform, and file conversion in bulk. For PHerc 0172 Carryover ships the organisers' own link, because it is better than ours. For PHerc 0306B it ships ours, because it takes out the step.

## Using the links in VC3D

The simplest way is to open the moved surface: it is a normal tifxyz folder in the voxels of the new scan.

To show an old surface on the new scan without moving it, open the new volume and the Transforms panel, choose "Register Transform", pick the old volume and paste the output of:

```
carryover links PHerc0814
```

To render one directly, give the link file to `vc_render_tifxyz` as `--affine LINK.json:inv`.

Both read only the matrix, without the bend and the step. For our 20 links the median error is then 0.2 to 1.0 voxels instead of 0.1 to 0.6. We read this from their source code and have not run VC3D itself.

## Limits

- **Moved surfaces are not refitted.** We tried to pull them onto the sheet edge in the new scan. It helped clearly on PHerc 0139 but not on PHerc 0814 and 0343P, so it failed the rule we had set beforehand and is not included.
- **A wrong trace stays wrong.** Carryover moves a surface with its papyrus; it does not fix sheet jumps.
- **PHerc 0172 uses the organisers' link.** Over the whole height it leaves 0.81 voxels at 953 places we matched; our own reached 0.93.
- **The step is not in the organisers' format.** It sits in the `.info.json` file beside the link. Their tools read the smooth part only, which leaves about 0.8 voxels.
- **Links cover papyrus we could match.** Near the ends of a scroll they are extrapolated; `moving_z_covered` in each `.info.json` gives the range.
- **No person has reviewed the links.** The checks above are automatic.
- **The old PHerc 0343P volume has damaged files.** 555 of its 8,543 full-size chunks have the wrong size (checked 25 December 2026). Carryover skips them when it matches scans and stops with a clear message elsewhere.

## Tests

`pip install pytest`, then `python -m pytest tests`. They run offline in about a minute.

## Credits

Scans, surfaces, predictions and the links for PHerc 0172 and the finer scans: Vesuvius Challenge and its open data contributors. Code, tests and text were written with Claude (Anthropic).

Code and the links we measured: MIT. The link for PHerc 0172 is the organisers' own file, and the pictures show their scans: both keep the licence of the open data (CC BY-NC 4.0). So do surfaces, predictions and labels that you move.
