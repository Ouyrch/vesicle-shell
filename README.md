# Vesicle Shell

Membrane segmentation and vesicle-instance derivation for cryo-electron tomograms,
with a desktop GUI modelled on Amira's project tree / slice viewer / properties layout.

Trained and validated on isoNet-denoised, missing-wedge-restored tomograms at 8.28 Å,
but the pipeline is dataset-agnostic: import your own volumes, train, predict, score.

> **Read this before using it for numbers:**
> [`docs/capability_and_limits.md`](docs/capability_and_limits.md).
> Membrane-level quantification is validated (held-out Dice 0.639 on our data);
> **vesicle counts and size distributions are not yet validated against independent
> ground truth** — the annotations available to us are open membrane traces, not closed
> lumina. The document states exactly what may and may not be reported.

---

## What it looks like

| 2D slice with the prediction overlaid | 3D surface view |
|---|---|
| ![](docs/screenshots/ui_overview.png) | ![](docs/screenshots/ui_3d.png) |
| Project tree (left), slice viewer (centre), editable parameters (right), job log (bottom). Overlay colours: **green** = matches the annotation, **red** = extra membrane the model found, **yellow** = missed. | Voxel shell rendered as a surface with a 100 nm scale bar; azimuth/elevation are draggable, and the z-clip slider cuts into the volume. |

*(The interface is in Chinese; the numbers behind it are the ones in `reports/`.)*

---

## What it does

```
tomogram (MRC/TIFF) + optional IMOD seg  ->  membrane probability  ->  binary shell
                                                     |
                                                     +-> vesicle bodies (close shell, take
                                                         enclosed background, grow back)
                                                     +-> per-object CSV (volume, diameter,
                                                         surface area) + STL mesh
```

* **2.5D U-Net** (3 adjacent slices as channels) — faster and slightly better than the
  3D U-Net arm on our data (0.671 vs 0.648 Dice in the A/B);
* Handles TIFF and MRC, int8/int16/float32/**float16 (mode 12)**, 8/16-bit labels;
* Membrane polarity is detected at import (some reconstructions render membranes dark,
  others bright — a model fitted on one finds nothing on the other);
* Pixel-size mismatch is reported at import, because a network counts voxels, not Å;
* Threshold scanning on a saved probability map after every retrain (worth +0.10–0.15 Dice
  in our experiments, more than adding a training volume).

## Install (Windows, lab machines)

```powershell
git clone https://github.com/Ouyrch/vesicle-shell.git
cd vesicle-shell
powershell -ExecutionPolicy Bypass -File install.ps1
```

`install.ps1` creates a conda environment (`tomo`, Python 3.10), installs the CUDA build of
PyTorch (pass `-Cpu` for a CPU-only machine), and puts a **vesicle-shell** shortcut on the
desktop that starts the GUI without a console window.

Step-by-step, from a machine with nothing installed — with the expected output of every
command and what to do when it does not appear:
**[`docs/DEPLOYMENT_GUIDE.md`](docs/DEPLOYMENT_GUIDE.md)** (printable:
[`docs/DEPLOYMENT_GUIDE.pdf`](docs/DEPLOYMENT_GUIDE.pdf)). Short version:
[`START_HERE.txt`](START_HERE.txt).

**Weights are not in the repository** (210 MB). Download `vesicle-shell-<ver>-with-weights.zip` from the
GitHub release page (it unpacks straight into a working folder), or train your own (see below).

## Quick start

```bash
# 1. describe your data (voxel size and preprocessing id are mandatory)
cp manifest.template.yaml manifest.yaml
#    edit manifest.yaml: id / image / seg / split / voxel_size_angstrom

# 2. launch the GUI
python app/workbench.py 8765 --open-browser
```

Then, in the GUI: **文件 · 导入数据** → **流程 · 一键跑通** (train → predict → scan
threshold → score, one job), or use the CLI:

```bash
python -m vesicle_shell manifest --manifest manifest.yaml      # validate the manifest
python -m vesicle_shell train    --config configs/e1_2p5d.yaml
python -m vesicle_shell predict  --config configs/e1_2p5d.yaml
python -m vesicle_shell evaluate --manifest manifest.yaml --tomo my_volume \
    --pred predictions/run/my_volume_shell.mrc
python -m vesicle_shell bodies   --manifest manifest.yaml --tomo my_volume \
    --prob predictions/run/my_volume_prob.npy --out exports/my_volume_instances.csv
```

## Using it on a new dataset

1. **Import** — polarity and pixel size are checked automatically;
2. **Label at least 3 volumes** (2 train + 1 val; a 4th as hold-out is better). One volume
   inflates the validation score by 0.2–0.3 in our tests;
3. **Train** (60 epochs, ~15–25 min on an RTX 4060 Ti);
4. **Scan the threshold on the held-out volume** — the optimum ranged from 0.45 to 0.90
   across our datasets, so never inherit a threshold;
5. **Score**, then spot-check 3–5 slices before shipping anything.

Zero-shot transfer does **not** work: 0.08–0.23 Dice on two public datasets. Retraining is
part of the workflow, not an optimisation.

## Repository layout

| path | contents |
|---|---|
| `vesicle_shell/` | library: io, manifest, data, model, train, inference, postprocess, instances, bodies, evaluate, export, screen, cli |
| `app/` | GUI: `workbench.py` (HTTP API) + `index.html` (Amira-style front end) |
| `tools/` | `predict_one.py`, `regress.py`, `thr_scan.py`, `import_public.py`, `fetch_public.py`, `batch.py`, `spotcheck.py`, `preview.py`, `make_package.py` |
| `configs/` | training recipes (2.5D baseline, 3D arm, ablations, public-data runs) |
| `docs/` | capability statement, install guide, lumen annotation guide |
| `tests/` | synthetic unit tests (no data required) |

## Reproducibility

Every reported number is regenerated by one command against a frozen baseline:

```bash
python tools/regress.py --manifest manifest.yaml --tomo tomo11 \
    --pred predictions/ens3_tomo11/tomo11_shell.mrc
# -> "no metric moved beyond its tolerance"
```

Tolerances come from the measured seed spread (Dice ±0.02, recall/precision ±0.03,
instance F1 ±0.06, volume bias ±0.05), so a change is only "real" when it clears noise.

## Citation

If this helps your work, cite the capability document together with the numbers you used,
and state the convention (whole-volume vs block-based, held-out vs training volume,
single model vs ensemble). A paper reference will be added when available.

## License

MIT — see [LICENSE](LICENSE).
