# Block benchmark

blocks of 64x320x320, interior margin 8 voxels, pooled counts per volume

## tomo11

| model | Dice | Recall | Precision | Surface Dice | blocks | threshold |
|---|---|---|---|---|---|---|
| s42 | 0.671 | 0.560 | 0.835 | 0.507 | 7 | 0.5 |
| s7 | 0.690 | 0.632 | 0.759 | 0.544 | 7 | 0.5 |
| s13 | 0.688 | 0.596 | 0.812 | 0.525 | 7 | 0.5 |
| e1_3d | 0.648 | 0.527 | 0.839 | 0.510 | 7 | 0.5 |

## tomo15

| model | Dice | Recall | Precision | Surface Dice | blocks | threshold |
|---|---|---|---|---|---|---|
| s42 | 0.877 | 0.929 | 0.831 | 0.809 | 6 | 0.5 |
| s7 | 0.814 | 0.939 | 0.718 | 0.674 | 6 | 0.5 |
| s13 | 0.860 | 0.924 | 0.805 | 0.775 | 6 | 0.5 |
| e1_3d | 0.859 | 0.937 | 0.793 | 0.796 | 6 | 0.5 |

> Dice/Surface Dice are pooled over all blocks of the volume (not a mean of ratios).
> A volume used for training yields an upper bound, not a result; read the
> held-out volume to judge generalization.
