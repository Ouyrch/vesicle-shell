# Block benchmark

blocks of 64x320x320, interior margin 8 voxels, pooled counts per volume

## tomo11

| model | Dice | Recall | Precision | Surface Dice | blocks | threshold |
|---|---|---|---|---|---|---|
| v2 | 0.683 | 0.588 | 0.814 | 0.547 | 7 | 0.5 |
| v1 | 0.507 | 0.349 | 0.930 | 0.364 | 7 | 0.5 |
| tool1_3d | 0.579 | 0.426 | 0.902 | 0.440 | 7 | 0.25 |

## tomo15

| model | Dice | Recall | Precision | Surface Dice | blocks | threshold |
|---|---|---|---|---|---|---|
| v2 | 0.853 | 0.932 | 0.787 | 0.786 | 6 | 0.5 |
| v1 | 0.896 | 0.913 | 0.879 | 0.866 | 6 | 0.5 |
| tool1_3d | 0.869 | 0.898 | 0.842 | 0.820 | 6 | 0.25 |

> Dice/Surface Dice are pooled over all blocks of the volume (not a mean of ratios).
> A volume used for training yields an upper bound, not a result; read the
> held-out volume to judge generalization.
