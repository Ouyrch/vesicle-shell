# Leave-one-out cross-validation

Base config: `configs\e1_2p5d.yaml`. Every fold retrains from scratch on the other 6 volumes.

| held out | Dice | recall | precision | bodies (GT/pred) | instance F1 | volume bias |
|---|---|---|---|---|---|---|
| tomo11 | 0.408 | 0.664 | 0.294 | 60 / 81 | 0.227 | 0.073 |

**Held-out Dice: 0.408 +- 0.000** (n=1, range 0.408-0.408)
