# Regression: tomo11

Run at 2026-11-06T03:37:35+00:00

| stage | metric | value |
|---|---|---|
| voxel | Dice | 0.639 |
| voxel | recall | 0.625 |
| voxel | precision | 0.654 |
| voxel | surface Dice | n/a |
| bodies | GT / predicted | 60 / 63 |
| bodies | interior volume ratio | 0.99 |
| instance @0.5 | TP / FP / FN | 26 / 37 / 34 |
| instance @0.5 | precision | 0.413 |
| instance @0.5 | recall | 0.433 |
| instance @0.5 | F1 | 0.423 |
| instance @0.5 | volume bias | 0.059 |
| instance @0.3 | F1 | 0.520 |
| instance @0.3 | volume bias | 0.087 |
| false positives | per um^3 (patches) | 646 |
| false positives | per um^3 (bodies) | 73 |

## Against baseline

- no metric moved beyond its tolerance (changes inside this band are noise)

