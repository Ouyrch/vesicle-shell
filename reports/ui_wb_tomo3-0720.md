# Regression: tomo3-0720

Run at 2026-11-21T07:45:02+00:00

| stage | metric | value |
|---|---|---|
| voxel | Dice | 0.791 |
| voxel | recall | 0.941 |
| voxel | precision | 0.683 |
| voxel | surface Dice | n/a |
| bodies | GT / predicted | 13 / 25 |
| bodies | interior volume ratio | 1.06 |
| instance @0.5 | TP / FP / FN | 12 / 13 / 1 |
| instance @0.5 | precision | 0.480 |
| instance @0.5 | recall | 0.923 |
| instance @0.5 | F1 | 0.632 |
| instance @0.5 | volume bias | 0.041 |
| instance @0.3 | F1 | 0.632 |
| instance @0.3 | volume bias | 0.041 |
| false positives | per um^3 (patches) | 551 |
| false positives | per um^3 (bodies) | 152 |

## Against baseline

- dice: 0.639 -> 0.791 (+0.152) improved
- recall: 0.625 -> 0.941 (+0.316) improved
- instance_f1_0.5: 0.423 -> 0.632 (+0.209) improved

