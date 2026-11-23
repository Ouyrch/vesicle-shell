# Leave-one-out cross-validation

Base config: `configs\e1_2p5d.yaml`. Every fold retrains from scratch on the other 6 volumes.

| held out | Dice | recall | precision | bodies (GT/pred) | instance F1 | volume bias |
|---|---|---|---|---|---|---|
| tomo11 | 0.627 | 0.621 | 0.632 | 60 / 79 | 0.374 | 0.070 |
| tomo15 | 0.760 | 0.874 | 0.673 | 21 / 35 | 0.571 | 0.079 |
| tomo2-0720 | 0.804 | 0.895 | 0.729 | 20 / 25 | 0.756 | 0.021 |
| tomo2-0726 | 0.798 | 0.836 | 0.763 | 64 / 67 | 0.519 | 0.050 |
| tomo3-0720 | 0.811 | 0.932 | 0.718 | 13 / 23 | 0.611 | 0.063 |
| tomo4-0720-01 | 0.868 | 0.944 | 0.803 | 13 / 17 | 0.733 | 0.045 |
| tomo4-0720-bin2 | 0.851 | 0.958 | 0.766 | 13 / 16 | 0.828 | 0.033 |

**Held-out Dice: 0.788 +- 0.080** (n=7, range 0.627-0.868)

## What this changes

**The number to quote is 0.79, not 0.64.** The 0.639 quoted everywhere so far was a
single fold, and it is the worst of the seven. Median held-out Dice is 0.804; six of
seven folds sit in 0.76-0.87.

| statistic | Dice | instance F1 | volume bias |
|---|---|---|---|
| mean | 0.788 | 0.627 | - |
| sd | 0.080 | 0.157 | - |
| median | 0.804 | 0.611 | 0.050 |
| range | 0.627-0.868 | 0.374-0.828 | 0.021-0.079 |

So the "0.16 overfitting gap" reported earlier (in-sample 0.80 vs held-out 0.64) was
an artefact of holding out one atypical volume: the same model, when a different
volume is held out, lands at 0.76-0.87. Generalisation is fine; tomo11 is the outlier.

## Why tomo11

Its annotation is drawn **21.2 voxels thick** (175 A) against a median of 12.8 across
the other six (9.1-17.7). It is the thickest label in the set *and* the worst fold.
Two explanations fit the data equally well and one volume cannot separate them:

1. annotation convention differs (thickness), so the model predicts the thickness it
   learned from the other six and scores poorly against a label 8 voxels thicker;
2. that tomogram differs in contrast/noise, independent of the label.

Recall and precision are balanced there (0.621 / 0.632), which argues against a pure
"too thin" failure and leaves the question open.

## What to do with it

- Quote 0.79 +- 0.08 (n=7) as the held-out performance; keep tomo11's 0.63 as the
  documented worst case.
- The seven fold checkpoints (`runs/loo/<id>/ckpt/best.pt`) each saw a different six
  volumes; averaging them is a candidate deployment ensemble trained on *all* data.
- To settle the tomo11 question, the cheapest test is a model trained with tomo11 in
  the training set and evaluated on tomo15: if the ~0.21 gap follows the label
  thickness, it moves with the volume; if it follows the volume, it stays.
