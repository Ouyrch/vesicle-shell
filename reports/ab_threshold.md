# A/B: tomo11

| config | thr | Dice | recall | precision | bodies | TP/FP/FN | inst P | inst R | inst F1 | vol bias | FP/um3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s7@0.50 | 0.50 | 0.601 | 0.657 | 0.553 | 60/67 | 25/42/35 | 0.373 | 0.417 | 0.394 | 0.073 | 830 |
| ens2@0.45 | 0.45 | 0.622 | 0.662 | 0.586 | 60/74 | 27/47/33 | 0.365 | 0.450 | 0.403 | 0.060 | 771 |
| ens2@0.50 | 0.50 | 0.628 | 0.640 | 0.616 | 60/70 | 27/43/33 | 0.386 | 0.450 | 0.415 | 0.064 | 660 |
| ens3@0.45 | 0.45 | 0.639 | 0.625 | 0.654 | 60/63 | 26/37/34 | 0.413 | 0.433 | 0.423 | 0.059 | 646 |
| ens3@0.50 | 0.50 | 0.639 | 0.605 | 0.678 | 60/64 | 25/39/35 | 0.391 | 0.417 | 0.403 | 0.056 | 577 |

## Reading

- Each row: identical scoring code (`tools/regress.py::score`), identical GT bodies,
  identical body derivation (`closing_radius=4`, `min_voxels=1500`).
- Ensemble size, 1 -> 2 -> 3 models: Dice 0.601 -> 0.628 -> 0.639 and instance F1
  0.394 -> 0.415 -> 0.423. Both levels move in the same direction; the Dice gain
  (+0.038) is twice the seed noise floor, the instance-F1 gain (+0.029) is inside the
  tolerance (0.06) and is only suggestive.
- Threshold at ens3: Dice is identical (0.639), so the choice is recall vs precision.
  0.45 gives instance F1 0.423 / recall 0.625 / FP 646; 0.50 gives 0.403 / 0.605 / 577.
  Default stays 0.45 because the deliverable is a membrane mask a human reviews and
  missed membrane is more expensive than an extra speck.
- `ens3@0.45` reproduces the frozen baseline exactly (0.639 / 26-37-34 / 0.423 / 0.059),
  which is the check that the sweep is wired the same way as the regression.
