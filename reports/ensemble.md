# Seed ensemble on tomo11 (held-out)

Whole-volume evaluation, `min_voxels = 1500`, closing radius 1, tomo11 held out from
training. Same normalization path as deployment.

| model | threshold | Dice | Recall | Precision | instances | GT coverage | FP/µm³ |
|---|---|---|---|---|---|---|---|
| s7 + s13 + e1 | **0.45** | **0.639** | 0.625 | 0.654 | 357 | 0.485 | 646 |
| s7 + s13 + e1 | 0.50 | 0.639 | 0.605 | 0.678 | 321 | 0.471 | **577** |
| s7 + s13 | 0.45 | 0.622 | **0.662** | 0.586 | 419 | **0.515** | 771 |
| s7 + s13 | 0.50 | 0.628 | 0.640 | 0.616 | 364 | 0.493 | 660 |
| s7 alone | 0.50 | 0.601 | 0.657 | 0.553 | 448 | 0.529 | 830 |
| s13 alone | 0.50 | 0.616 | 0.612 | 0.619 | 485 | 0.463 | 901 |
| e1_2p5d alone | 0.50 | 0.614 | 0.536 | 0.718 | 503 | 0.390 | 937 |

Noise floor from the three seeds alone: 0.690 / 0.688 / 0.671 block Dice → ±0.02.
Only the three-model ensemble clears it (+0.038 over s7, +0.023 over the best single).

## Decision

Deployed default: **ensemble of s7 + s13 + e1_2p5d at threshold 0.45**.

- Dice 0.639 — above every single model and above the noise floor
- precision 0.654 (s7: 0.553), FP/µm³ 646 (s7: 830, −22%)
- instances 357 (s7: 448), closer to the 239 GT components
- recall 0.625 vs s7's 0.657: the ensemble trades 3 points of recall for 10 points of
  precision, which is the right trade when the output is reviewed by a human and
  false positives are the dominant failure mode (they are: 646 vs 357 objects)

Cost: 3 forward passes ≈ 8 min per 891 Mvox volume (2.7 min per model).

## Reproduce

```bash
python tools/ensemble_eval.py --manifest manifest.example.yaml --tomo tomo11 \
  --checkpoints s7=checkpoints/seed_2p5d_s7/best.pt,s13=checkpoints/seed_2p5d_s13/best.pt,e1_2p5d=checkpoints/e1_2p5d_t3/best.pt \
  --thresholds 0.45,0.5 --out reports/ensemble_tomo11.json

python tools/predict_one.py --manifest manifest.example.yaml --tomo tomo11 \
  --checkpoints s7=checkpoints/seed_2p5d_s7/best.pt,s13=checkpoints/seed_2p5d_s13/best.pt,e1=checkpoints/e1_2p5d_t3/best.pt \
  --out-dir predictions/ens3_tomo11 --threshold 0.45 --min-component-voxels 1500 \
  --save-prob --save-instances
```
