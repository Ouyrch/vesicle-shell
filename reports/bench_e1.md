# Block benchmark

blocks of 64x320x320, interior margin 8 voxels, pooled counts per volume

## tomo11

| model | Dice | Recall | Precision | Surface Dice | blocks | threshold |
|---|---|---|---|---|---|---|
| e1_2p5d | 0.671 | 0.560 | 0.835 | 0.507 | 7 | 0.5 |
| e1_3d | 0.648 | 0.527 | 0.839 | 0.510 | 7 | 0.5 |
| v2 | 0.683 | 0.588 | 0.814 | 0.547 | 7 | 0.5 |

## tomo15

| model | Dice | Recall | Precision | Surface Dice | blocks | threshold |
|---|---|---|---|---|---|---|
| e1_2p5d | 0.877 | 0.929 | 0.831 | 0.809 | 6 | 0.5 |
| e1_3d | 0.859 | 0.937 | 0.793 | 0.796 | 6 | 0.5 |
| v2 | 0.853 | 0.932 | 0.787 | 0.786 | 6 | 0.5 |

> Dice/Surface Dice are pooled over all blocks of the volume (not a mean of ratios).
> A volume used for training yields an upper bound, not a result; read the
> held-out volume to judge generalization.
