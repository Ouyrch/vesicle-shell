# A/B: tomo11

| config | thr | Dice | recall | precision | bodies | TP/FP/FN | inst P | inst R | inst F1 | vol bias | FP/um3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| loo7@0.45 | 0.45 | 0.655 | 0.734 | 0.591 | 60/88 | 28/60/32 | 0.318 | 0.467 | 0.378 | 0.044 | 601 |
| loo7@0.35 | 0.35 | 0.634 | 0.775 | 0.536 | 60/103 | 27/76/33 | 0.262 | 0.450 | 0.331 | 0.045 | 723 |

## INVALID AS A HELD-OUT MEASUREMENT — do not quote

The seven fold checkpoints are **not** independent held-out models for tomo11. Only
the checkpoint from the fold that held tomo11 out never saw it; the other six trained
on it (in their manifests tomo11 is a training volume). Averaging all seven and
scoring tomo11 is therefore contaminated: the +0.028 Dice over the single held-out
model (0.627 -> 0.655) and the volume-bias improvement (0.070 -> 0.044) are mostly
"seen it", not generalisation.

What the table is still good for: it is a legitimate *deployment* ensemble (every
volume is covered by six of the seven members), but no held-out number exists for it.

A clean version of this experiment needs several seeds per fold (7 folds x 3 seeds =
21 trainings, about seven hours), so that the members that did not see the held-out
volume can be averaged together.
