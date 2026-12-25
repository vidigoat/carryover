# Reading ink on the old and the new scan

The same public ink model ([Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), unchanged) read 19 published pieces on both scans, along the same surface moved across. Scores are average precision against a published ink map, on up to 1,500 windows per piece; the interval is 95%.

| Piece | Reference map made from | Windows | Old scan | New scan | Change |
|---|---|---|---|---|---|
| PHerc 0009B 20250510172639 | a finer scan (1.1 to 2.4 µm) | 400 | 0.021 | 0.041 | +0.020 [+0.000, +0.051] |
| PHerc 0009B 20250919064353 | a finer scan (1.1 to 2.4 µm) | 400 | 0.870 | 0.888 | +0.018 [+0.006, +0.031] |
| PHerc 0009B 20250919124917 | a finer scan (1.1 to 2.4 µm) | 400 | 0.132 | 0.192 | +0.060 [-0.015, +0.119] |
| PHerc 0009B 20250919125754 | a finer scan (1.1 to 2.4 µm) | 400 | 0.894 | 0.897 | +0.003 [-0.007, +0.013] |
| PHerc 0009B 20250919131642 | a finer scan (1.1 to 2.4 µm) | 400 | 0.613 | 0.640 | +0.026 [+0.002, +0.051] |
| PHerc 0009B 20250919135433 | a finer scan (1.1 to 2.4 µm) | 400 | 0.119 | 0.193 | +0.074 [+0.025, +0.134] |
| PHerc 0139 w041 | a finer scan (1.1 to 2.4 µm) | 400 | 0.524 | 0.552 | +0.029 [+0.006, +0.050] |
| PHerc 0139 w049 | a finer scan (1.1 to 2.4 µm) | 1500 | 0.281 | 0.345 | +0.064 [-0.004, +0.125] |
| PHerc 0211 | the old scan itself | 393 | 0.556 | 0.489 | -0.067 [-0.092, -0.040] |
| PHerc 0306B | the old scan itself | 600 | 0.580 | 0.548 | -0.031 [-0.054, -0.010] |
| PHerc 0343P 20250511003658 | a finer scan (1.1 to 2.4 µm) | 400 | 0.413 | 0.473 | +0.060 [-0.012, +0.105] |
| PHerc 0343P 20250902170435 | a finer scan (1.1 to 2.4 µm) | 400 | 0.353 | 0.380 | +0.027 [-0.000, +0.061] |
| PHerc 0343P 20250902170441 | a finer scan (1.1 to 2.4 µm) | 400 | 0.281 | 0.325 | +0.044 [+0.003, +0.078] |
| PHerc 0343P 20250902170447 | a finer scan (1.1 to 2.4 µm) | 400 | 0.228 | 0.242 | +0.015 [-0.009, +0.040] |
| PHerc 0343P 20250902171202 | a finer scan (1.1 to 2.4 µm) | 400 | 0.243 | 0.244 | +0.000 [-0.042, +0.027] |
| PHerc 0343P 20250902171204 | a finer scan (1.1 to 2.4 µm) | 558 | 0.037 | 0.049 | +0.012 [-0.010, +0.064] |
| PHerc 0343P 20250904233748 | a finer scan (1.1 to 2.4 µm) | 613 | 0.262 | 0.292 | +0.030 [-0.001, +0.064] |
| PHerc 0343P 20250905172054 | a finer scan (1.1 to 2.4 µm) | 451 | 0.151 | 0.170 | +0.019 [-0.003, +0.046] |
| PHerc 0814 182632 | a finer scan (1.1 to 2.4 µm) | 338 | 0.307 | 0.334 | +0.027 [-0.017, +0.075] |

- On the 17 pieces with a reference from a finer scan, the new scan scored higher on 16 and the same on one (PHerc 0343P 20250902171202).
- It scored lower on PHerc 0211 and 0306B. Their reference comes from the old scan, which may favour the old scan. That is a possible reason, not a proven one.
- We did not plan this comparison beforehand, so treat it as exploratory.
- The model was trained on these scrolls, so it says nothing yet about a scroll that is new to it.
- The references are ink-model maps, not human readings, and some show mostly scattered dots.
- The surfaces were moved with a shift measured for each piece, before the links in this repository were final.
