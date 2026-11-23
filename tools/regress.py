"""One-command regression for this project: membrane + vesicle-body metrics.

Every previous experiment was judged by hand against a half-remembered number, and
repeatedly a difference inside the seed noise floor (+-0.02 Dice) was read as an
improvement. This script fixes the yardstick:

- voxel Dice / recall / precision / surface Dice on the held-out volume
- derived-body counts on both sides and their interior volume ratio
- instance precision/recall/F1 at IoU 0.5 and 0.3, with the volume bias of matches
- comparison against a frozen baseline, flagged when a change exceeds tolerance

    python tools/regress.py --manifest manifest.example.yaml --tomo tomo11 \
        --pred predictions/ens3_tomo11/tomo11_shell.mrc \
        --baseline reports/regression_baseline.json [--update-baseline]

Without ``--pred`` (and without a cached probability map) it runs inference on the
checkpoints given by ``--checkpoints``; with ``--pred`` it only scores, which takes
a few minutes instead of fifteen.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.bodies import derive_bodies  # noqa: E402
from vesicle_shell.evaluate import evaluate_instance_volumes, evaluate_volume  # noqa: E402
from vesicle_shell.io import read_label_volume, read_volume  # noqa: E402
from vesicle_shell.manifest import load_manifest  # noqa: E402

# Anything smaller is inside the seed-to-seed spread measured on this dataset.
TOLERANCE = {
    "dice": 0.02,
    "recall": 0.03,
    "precision": 0.03,
    "surface_dice": 0.03,
    "instance_f1_0.5": 0.06,
    "volume_bias_0.5": 0.05,
}


def _cached_gt_bodies(gt_path: Path, gt: np.ndarray, closing_radius: int, min_voxels: int):
    """GT bodies never change for a frozen annotation: cache them on disk.

    Recomputing costs a full per-slice fill pass (~4 min on 891 Mvox) on every
    regression run, which made iterating on a model painful.
    """
    stat = gt_path.stat()
    key = f"{gt_path.stem}_c{closing_radius}_m{min_voxels}_{stat.st_size}_{int(stat.st_mtime)}"
    cache = Path("cache") / "bodies" / f"{key}.npy"
    stats_path = cache.with_suffix(".json")
    if cache.exists() and stats_path.exists():
        print(f"  GT bodies from cache {cache.name}", flush=True)
        return np.load(cache, mmap_mode="r"), json.loads(stats_path.read_text(encoding="utf-8"))

    bodies, stats = derive_bodies(gt > 0.5, closing_radius=closing_radius, min_voxels=min_voxels)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, bodies.astype(np.int16))
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    return bodies, stats


def score(shell: np.ndarray, gt: np.ndarray, voxel, min_voxels: int, closing_radius: int,
          gt_path: Path | None = None, surface: bool = False) -> dict:
    section = time.time()
    voxel_result = evaluate_volume(
        shell,
        gt,
        voxel_size_zyx=voxel,
        min_voxels=min_voxels,
        coverage_threshold=0.5,
        surface=surface,
        coverage=False,
    )
    print(f"  voxel + patch objects: {time.time()-section:.0f}s", flush=True)
    section = time.time()

    started = time.time()
    if gt_path is not None:
        gt_bodies, gt_stats = _cached_gt_bodies(gt_path, gt, closing_radius, min_voxels)
    else:
        gt_bodies, gt_stats = derive_bodies(gt > 0.5, closing_radius=closing_radius, min_voxels=min_voxels)
    pred_bodies, pred_stats = derive_bodies(shell > 0.5, closing_radius=closing_radius, min_voxels=min_voxels)
    print(f"  bodies derived in {time.time()-started:.0f}s: GT {gt_stats['bodies']}, "
          f"pred {pred_stats['bodies']}", flush=True)

    metrics = {
        "dice": float(voxel_result["voxel"]["dice"]),
        "recall": float(voxel_result["voxel"]["recall"]),
        "precision": float(voxel_result["voxel"]["precision"]),
        "surface_dice": (
            None if voxel_result["voxel"].get("surface_dice") is None
            else float(voxel_result["voxel"]["surface_dice"])
        ),
        "gt_bodies": gt_stats["bodies"],
        "pred_bodies": pred_stats["bodies"],
        "interior_voxel_ratio": float(pred_stats["total_interior_voxels"]
                                      / max(gt_stats["total_interior_voxels"], 1)),
        "fp_per_um3_patch": float(voxel_result["fp_per_um3"]),
    }

    for iou in (0.5, 0.3):
        section = time.time()
        result = evaluate_instance_volumes(
            pred_bodies, gt_bodies, voxel_size_zyx=voxel, iou_threshold=iou, min_voxels=min_voxels
        )
        objects = result["objects"]
        metrics[f"instance_tp_{iou}"] = int(objects["true_positive"])
        metrics[f"instance_fp_{iou}"] = int(objects["false_positive"])
        metrics[f"instance_fn_{iou}"] = int(objects["false_negative"])
        metrics[f"instance_precision_{iou}"] = float(objects["precision"])
        metrics[f"instance_recall_{iou}"] = float(objects["recall"])
        metrics[f"instance_f1_{iou}"] = float(objects["f1"])
        bias = result["volume_bias_median"]
        metrics[f"volume_bias_{iou}"] = None if bias is None else float(bias)
        metrics[f"fp_per_um3_bodies_{iou}"] = float(result["fp_per_um3"])
        print(f"  instance @{iou}: {time.time()-section:.0f}s", flush=True)
    return metrics


def compare(current: dict, baseline: dict) -> list[str]:
    notes = []
    for key, tolerance in TOLERANCE.items():
        if key not in baseline or key not in current:
            continue
        old, new = baseline[key], current[key]
        if old is None or new is None:
            continue
        delta = new - old
        if abs(delta) > tolerance:
            direction = "improved" if (delta > 0) == (key != "volume_bias_0.5") else "regressed"
            notes.append(f"{key}: {old:.3f} -> {new:.3f} ({delta:+.3f}) {direction}")
    return notes


def render(metrics: dict, tomo: str, notes: list[str], baseline: dict | None) -> str:
    def fmt(value, digits=3):
        return "n/a" if value is None else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))

    lines = [
        f"# Regression: {tomo}",
        "",
        f"Run at {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "| stage | metric | value |",
        "|---|---|---|",
        f"| voxel | Dice | {fmt(metrics['dice'])} |",
        f"| voxel | recall | {fmt(metrics['recall'])} |",
        f"| voxel | precision | {fmt(metrics['precision'])} |",
        f"| voxel | surface Dice | {fmt(metrics['surface_dice'])} |",
        f"| bodies | GT / predicted | {metrics['gt_bodies']} / {metrics['pred_bodies']} |",
        f"| bodies | interior volume ratio | {fmt(metrics['interior_voxel_ratio'], 2)} |",
        f"| instance @0.5 | TP / FP / FN | {metrics['instance_tp_0.5']} / {metrics['instance_fp_0.5']} / {metrics['instance_fn_0.5']} |",
        f"| instance @0.5 | precision | {fmt(metrics['instance_precision_0.5'])} |",
        f"| instance @0.5 | recall | {fmt(metrics['instance_recall_0.5'])} |",
        f"| instance @0.5 | F1 | {fmt(metrics['instance_f1_0.5'])} |",
        f"| instance @0.5 | volume bias | {fmt(metrics['volume_bias_0.5'])} |",
        f"| instance @0.3 | F1 | {fmt(metrics['instance_f1_0.3'])} |",
        f"| instance @0.3 | volume bias | {fmt(metrics['volume_bias_0.3'])} |",
        f"| false positives | per um^3 (patches) | {metrics['fp_per_um3_patch']:.0f} |",
        f"| false positives | per um^3 (bodies) | {metrics['fp_per_um3_bodies_0.5']:.0f} |",
        "",
    ]
    if baseline:
        lines.append("## Against baseline")
        lines.append("")
        if notes:
            for note in notes:
                lines.append(f"- {note}")
        else:
            lines.append("- no metric moved beyond its tolerance (changes inside this band are noise)")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--tomo", required=True)
    parser.add_argument("--pred", type=Path, help="existing predicted label volume (skips inference)")
    parser.add_argument("--baseline", type=Path, default=Path("reports/regression_baseline.json"))
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--min-voxels", type=int, default=1500)
    parser.add_argument("--closing-radius", type=int, default=4)
    parser.add_argument("--surface", action="store_true",
                        help="also recompute surface Dice (two EDTs, ~4 min on 891 Mvox)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if not args.pred:
        raise SystemExit(
            "give --pred with an existing prediction; run tools/predict_one.py first "
            "(this keeps the scoring path identical to deployment)"
        )

    entry = load_manifest(args.manifest, require_train=False).get(args.tomo)
    print(f"{args.tomo}: scoring {args.pred}", flush=True)
    pred = np.asarray(read_volume(args.pred, mmap=True))
    gt = np.asarray(read_label_volume(entry.seg, mmap=True))

    metrics = score(
        pred,
        gt,
        entry.voxel_size_angstrom,
        args.min_voxels,
        args.closing_radius,
        gt_path=Path(entry.seg),
        surface=args.surface,
    )

    baseline = None
    notes: list[str] = []
    if args.baseline.exists():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8")).get("metrics")
        if baseline:
            notes = compare(metrics, baseline)

    report = render(metrics, args.tomo, notes, baseline)
    print()
    print(report)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
        print(f"report written to {args.out}")

    if args.update_baseline:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "tomo": args.tomo,
            "source": str(args.pred),
            "frozen": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tolerance": TOLERANCE,
            "metrics": metrics,
        }
        args.baseline.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"baseline frozen at {args.baseline}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
