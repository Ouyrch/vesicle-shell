"""Scan thresholds on a saved probability map and report the best one.

The optimal threshold is domain-specific -- 0.45 on our own data, 0.85 on EMPIAR-13270,
0.65+ on EMPIAR-10988 -- so after every retrain it has to be re-measured, not inherited.

    python tools/thr_scan.py --prob predictions/run/tomo_prob.npy \
        --manifest manifest.yaml --tomo tomo11

Prints a table and the threshold with the best Dice (and the best by surface-free F1),
then writes JSON next to the probability map for the GUI to read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.io import read_label_volume  # noqa: E402
from vesicle_shell.label_qa import _thickness  # noqa: E402
from vesicle_shell.manifest import load_manifest  # noqa: E402
from vesicle_shell.metrics import binary_metrics  # noqa: E402
from vesicle_shell.postprocess import clean_shell  # noqa: E402


def scan(prob: np.ndarray, target: np.ndarray, thresholds, min_voxels: int) -> list[dict]:
    rows = []
    for threshold in thresholds:
        mask = clean_shell(prob, threshold=float(threshold),
                           min_component_voxels=int(min_voxels), closing_radius=1) > 0.5
        metrics = binary_metrics(mask.astype(np.float32), target.astype(np.float32))
        rows.append({
            "threshold": float(threshold),
            "dice": float(metrics["dice"]),
            "recall": float(metrics["recall"]),
            "precision": float(metrics["precision"]),
            "foreground": float(mask.mean()),
            "thickness": float(_thickness(mask, mask.size)[0] or 0.0),
        })
        print(f"{threshold:5.2f} {metrics['dice']:6.3f} {metrics['recall']:7.3f} "
              f"{metrics['precision']:10.3f} {mask.mean():8.2%} {rows[-1]['thickness']:7.1f}",
              flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prob", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tomo", required=True)
    parser.add_argument("--thresholds", default="0.35,0.45,0.55,0.65,0.75,0.85")
    parser.add_argument("--min-voxels", type=int, default=1500)
    parser.add_argument("--out", type=Path, default=None, help="JSON path (default next to --prob)")
    parser.add_argument("--gt", type=Path, default=None, help="override the annotation path")
    args = parser.parse_args(argv)

    entry = load_manifest(args.manifest, require_train=False).get(args.tomo)
    gt_path = args.gt or entry.seg
    if not gt_path:
        raise SystemExit(f"{args.tomo} has no annotation; a threshold scan needs one")

    prob = np.load(args.prob).astype(np.float32)
    target = np.asarray(read_label_volume(gt_path, mmap=True)) > 0.5
    print(f"{args.tomo}: prob {prob.shape}, annotation foreground {target.mean():.2%}, "
          f"median thickness {_thickness(target, target.size)[0]:.1f} vox")
    print(f"{'thr':>5} {'dice':>6} {'recall':>7} {'precision':>10} {'fg':>8} {'thick':>7}")

    thresholds = [float(item) for item in args.thresholds.split(",")]
    rows = scan(prob, target, thresholds, args.min_voxels)
    best = max(rows, key=lambda row: row["dice"])
    print(f"\nbest threshold {best['threshold']:.2f}  dice {best['dice']:.3f}  "
          f"recall {best['recall']:.3f}  precision {best['precision']:.3f}")

    # name it after the volume, so the GUI can find it next to the probability map
    out = args.out or args.prob.parent / f"{args.tomo}_prob_thrscan.json"
    out.write_text(json.dumps({"tomo": args.tomo, "best": best, "rows": rows}, indent=2),
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
