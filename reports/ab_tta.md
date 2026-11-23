# A/B: tomo11

| config | thr | Dice | recall | precision | bodies | TP/FP/FN | inst P | inst R | inst F1 | vol bias | FP/um3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s7+tta@0.45 | 0.45 | 0.617 | 0.686 | 0.561 | 60/71 | 25/46/35 | 0.352 | 0.417 | 0.382 | 0.063 | 668 |

## Versus the other two options (same yardstick, tomo11)

| config | passes | Dice | recall | precision | inst F1 | vol bias | FP/um3 | inference |
|---|---|---|---|---|---|---|---|---|
| s7 @0.50 | 1 | 0.601 | 0.657 | 0.553 | 0.394 | 0.073 | 830 | 160 s |
| s7 + TTA @0.45 | 4 | 0.617 | 0.686 | 0.561 | 0.382 | 0.063 | 668 | 639 s |
| ens3 @0.45 | 3 | **0.639** | 0.625 | **0.654** | **0.423** | **0.059** | **646** | 536 s |

## Decision: not adopted as default

- TTA buys +0.016 Dice, which is inside the +-0.02 seed noise floor, and it costs 4x
  inference (639 s vs 160 s for the same single model).
- It does help the two things TTA is supposed to help: recall +0.029 and false
  positives -20% (830 -> 668), and it slightly reduces the volume bias (0.073 -> 0.063).
- Instance F1 goes down (0.394 -> 0.382): smoother probabilities close fewer contours,
  so fewer bodies form.
- The three-model ensemble reaches a higher Dice *and* a higher instance F1 with three
  passes instead of four. Stacking both (3 models x 4 flips = 12 passes, ~36 min per
  volume) was not tested because the measured headroom is inside the noise band.

Keep `--tta` available for the case where a single checkpoint must be used (e.g. a
new model whose seeds were not trained yet).
