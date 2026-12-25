# Ink training pieces: dataset card

`carryover dataset` builds training pieces for ink models: the flattened layers of the new scan, with the ink label the organisers published for the same surface on the same pixels. It needs only this package and the open data bucket.

```
carryover dataset PHerc0814                                  # list the pieces and the kind of label of each
carryover dataset PHerc0814 20260226000000 out/              # build one
carryover dataset PHerc0343P 20250904233748 out/ --max-mpx 4 # only the 4 million pixels with the most ink
```

Four million pixels take about a minute and a half and 1.4 GB of memory. The layers fill about 20 MB per million pixels.

## No label here is proven ink

No scroll in this set has an infrared photo or a transcription to check against. `metadata.json` in each piece names its kind of label:

| Kind | What it is |
|---|---|
| `reviewed` | Annotations the organisers republished after a review. By their documentation such labels start as hand-drawn strokes and are refined with models; how much of one piece is by hand is not stated. Ten pieces have one: eight on PHerc 0139, one on 0814, one on 0009B |
| `model, finer scan` | Output of an ink model that read a finer scan. Not a human reading |
| `model, old scan` | Output of an ink model that read the old scan at the same voxel size. The weakest kind: a model trained on it learns to copy another model |
| `model, new scan` | Output of an ink model that read this new scan. Says nothing the layers do not |

Without `--label` the first kind that exists is used. Model output counts as ink above 50%; the values before that cut are kept in a separate file.

## Files

```
pherc0814-20260226000000/
  surface-volume.zarr                the layers, zarr v2: layers x height x width, 8 bit
  ..._inklabels.zarr, .tif           ink, 0 or 255
  ..._supervision_mask.zarr, .tif    where the label counts and the scan has data: train and score only here
  ..._validation_mask.zarr, .tif     the organisers' held-out area, where they give one
  ..._ink_map.tif                    model output before the cut, model kinds only
  ..._valid.tif                      where surface and scan have data
  surface.tifxyz/                    the whole moved surface, in voxels of the new scan
  metadata.json                      scans, link, label source, licences, quality
```

The labels follow villa's layout for `vesuvius.ink_detection`: 65 planes with the label in plane 32, six levels. In its config, point `surface_volume_paths` at each `surface-volume.zarr` and set `volume_scale` to 0.

**Geometry.** One pixel is one voxel of the new scan, and layers are one voxel apart. The surface is the middle layer (10 of 0 to 20). The layer number grows in front of the sheet, towards the reader, as in the published layers. A model trained on published layers needs no flip.

## Quality

`metadata.json` gives, in voxels or pixels of the new scan:

- `label_shift`: the picture the label was made on against the new layers, in up to 12 windows. This one matters most for training.
- `residual`: how far the same papyrus lies apart in the old and the new scan after the move.
- `link_error`: error of matched places near the piece, each predicted by a fit that had not seen it.
- `grade`: A if all three are at most 1, B if the first two are at most 2.5, else C. **It grades position only, not whether the ink is right.**

## Splitting and scoring

- **Split by scroll.** Pieces of one scroll can show the same papyrus twice. PHerc 0343 and 0343P share an inventory number: keep them on one side.
- **Public models have seen most of this.** The public Studio ink model was trained on all ten reviewed pieces, on the old scans. A good score there shows alignment, not new reading.
- **Labels made on the old scan favour the old scan.** `annotated_on` gives the scan where the organisers state it.

## Licence

The code is MIT. Scans and labels keep the licence of the open data, CC BY-NC 4.0; `metadata.json` repeats what is stated for each source.
