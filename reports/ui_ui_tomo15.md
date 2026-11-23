# Regression: tomo15

Run at 2026-11-21T07:40:00+00:00

| stage | metric | value |
|---|---|---|
| voxel | Dice | 0.795 |
| voxel | recall | 0.951 |
| voxel | precision | 0.683 |
| voxel | surface Dice | n/a |
| bodies | GT / predicted | 21 / 27 |
| bodies | interior volume ratio | 1.17 |
| instance @0.5 | TP / FP / FN | 17 / 10 / 4 |
| instance @0.5 | precision | 0.630 |
| instance @0.5 | recall | 0.810 |
| instance @0.5 | F1 | 0.708 |
| instance @0.5 | volume bias | 0.031 |
| instance @0.3 | F1 | 0.750 |
| instance @0.3 | volume bias | 0.036 |
| false positives | per um^3 (patches) | 320 |
| false positives | per um^3 (bodies) | 80 |

## Against baseline

- dice: 0.639 -> 0.795 (+0.156) improved
- recall: 0.625 -> 0.951 (+0.326) improved
- instance_f1_0.5: 0.423 -> 0.708 (+0.286) improved

