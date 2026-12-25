# ATLAS-15k patches on the new scans

The 8,371 patches of [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (Samir Lerognon, MIT) that lie on 19 scrolls with a December 2026 reconstruction, moved to it with Carryover. One parquet file per scroll, one row per patch, with the columns of the original. The tracing is entirely the author's work.

What differs from the original:

- `x`, `y`, `z` are in voxels of the new scan; `scan` names it and `old_scan` the one the patch was traced on. No node: -1.
- Every fourth node is kept (`node_step_vx` = 8) and positions are rounded to 1/32 voxel. In a sample of 80 patches, filling in the nodes between by straight lines is off by 0.14 voxels in the median, but by about 2 voxels at the worst 1% of nodes, at sharp folds. For every node, move the original yourself.
- `offset_vx`, `across_sheet_vx`: distance between the same papyrus in the old and the new scan after the move, measured at the middle of each patch. All 8,371 could be measured: 0.15 voxels in the median, 95% within 0.47, the worst 2.6.
- `3DINK_PRIZE_ALLOWED` is copied from the original; its rule is defined on the old scan.
- `area_cm2` is copied from the original.
