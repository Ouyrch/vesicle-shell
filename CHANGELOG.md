# Changelog

## 2.0.0 — 2026-11

First packaged release.

**Tooling**
- Amira-style desktop GUI (`app/workbench.py`, `app/index.html`): project tree, 2D/3D viewer,
  properties panel, console; console-free desktop shortcut; napari hand-off.
- One-click pipeline: train → predict → threshold scan → score, as a single job.
- Import-time screening: membrane polarity (auto-flip) and pixel-size mismatch warnings,
  so the two failure modes that silently produce Dice 0.00 are caught before training.
- Threshold scanning on saved probability maps (`tools/thr_scan.py`) — worth +0.10–0.15 Dice
  after a retrain, more than adding a training volume in our tests.
- `tools/import_public.py` / `fetch_public.py`: register EMPIAR tomograms (with resampling,
  mask cropping, silver-standard labelling) for cross-dataset checks.

**Data handling**
- MRC mode 12 (float16) read support — IMOD/Warp denoised tomograms use it.
- Masks cropped tighter than their tomogram are aligned at import instead of raising later.
- Per-volume `invert: true` honoured consistently by training, validation and inference.

**Fixes**
- Validation scored inverted volumes without flipping, so early stopping and best-checkpoint
  selection ran on a meaningless metric (validation Dice read 0.010 while training loss fell).
- Double polarity inversion on the cached-data path.
- Empty image paths could be registered silently.
- Threshold-scan JSON name did not match what the GUI read.

**Measured baselines** (recorded in `reports/`)
- Own data, held-out volume, 3-seed ensemble: Dice 0.639 / recall 0.625 / precision 0.654.
- Cross-dataset zero-shot: 0.08–0.23 → retrained 0.34–0.64.
- VPP vs defocus imaging: validation +0.09, held-out −0.01 (so contrast is not the bottleneck).

## 1.x — pre-packaging

Development history: 2.5D vs 3D comparison, missing-wedge augmentation and Fourier amplitude
matching experiments (both rejected), clDice (rejected), instance derivation from membrane
shells, regression harness with seed-derived tolerances, seven-volume cohort runs.
