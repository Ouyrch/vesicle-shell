"""End-to-end evaluation of a predicted label volume against the ground truth.

Reports both scales that matter:

* voxel level — Dice / IoU / precision / recall / surface Dice (already used by
  the block benchmark);
* object level — one-to-one matching at IoU >= threshold, so "missed 40 % of the
  vesicles" is visible even when Dice looks acceptable, plus false positives per
  um^3 so a noisy model cannot hide behind a good recall.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .instances import (
    coverage_metrics,
    instance_table,
    label_instances,
    match_instances,
    match_pairs,
    pair_counts,
    pairs_from_counts,
)
from .io import read_label_volume, read_volume_header
from .metrics import shell_metrics


def evaluate_volume(
    prediction,
    target,
    voxel_size_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    threshold: float = 0.5,
    iou_threshold: float = 0.5,
    min_voxels: int = 16,
    split_instances: bool = False,
    min_distance: int = 6,
    coverage_threshold: float = 0.5,
    surface: bool = True,
    coverage: bool = True,
) -> dict:
    pred_mask = np.asarray(prediction) > threshold
    gt_mask = np.asarray(target) > 0.5
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(
            f"shape mismatch: prediction {pred_mask.shape} vs target {gt_mask.shape}"
        )

    voxel = shell_metrics(
        pred_mask.astype(np.float32), gt_mask.astype(np.float32), surface=surface
    )

    pred_labels = label_instances(
        pred_mask, min_voxels=min_voxels, split=split_instances, min_distance=min_distance
    )
    gt_labels = label_instances(gt_mask, min_voxels=min_voxels, split=split_instances,
                                min_distance=min_distance)
    objects = match_instances(pred_labels, gt_labels, iou_threshold=iou_threshold)
    # Coverage-based object metrics: IoU matching is unfair to thin shells, where a
    # correctly centred 2-voxel shell against a 13-voxel GT scores IoU ~0.15.
    if coverage:
        coverage_result = coverage_metrics(
            pred_mask, gt_mask, gt_labels, pred_labels, coverage=coverage_threshold
        )
    else:
        # Two full _label_overlap passes and another pair pass: skipped when the
        # caller only needs Dice and false positives.
        coverage_result = {"object_recall_coverage": None}

    volume_um3 = float(np.prod(voxel_size_zyx)) / 1e12 * float(gt_mask.size)
    pred_table = instance_table(pred_labels, voxel_size_zyx, min_voxels=min_voxels)

    return {
        "voxel": voxel,
        "objects": objects,
        "coverage": coverage_result,
        "volume_um3": volume_um3,
        "fp_per_um3": objects["false_positive"] / max(volume_um3, 1e-9),
        "n_pred_instances": len(pred_table),
        "iou_threshold": iou_threshold,
        "voxel_size_zyx": list(voxel_size_zyx),
    }


def _fmt_surface(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _fmt_pct(value) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _fmt_int(value) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def render_report(result: dict, title: str) -> str:
    voxel = result["voxel"]
    objects = result["objects"]
    cov = result.get("coverage") or {}
    lines = [
        f"## {title}",
        "",
        "| scale | metric | value |",
        "|---|---|---|",
        f"| voxel | Dice | {voxel['dice']:.3f} |",
        f"| voxel | IoU | {voxel['iou']:.3f} |",
        f"| voxel | precision | {voxel['precision']:.3f} |",
        f"| voxel | recall | {voxel['recall']:.3f} |",
        f"| voxel | surface Dice | {_fmt_surface(voxel.get('surface_dice'))} |",
        f"| object | GT instances | {int(objects['n_gt'])} |",
        f"| object | predicted instances | {int(objects['n_pred'])} |",
        f"| object | TP / FP / FN | {int(objects['true_positive'])} / "
        f"{int(objects['false_positive'])} / {int(objects['false_negative'])} |",
        f"| object | precision @ IoU {result['iou_threshold']} | {objects['precision']:.3f} |",
        f"| object | recall @ IoU {result['iou_threshold']} | {objects['recall']:.3f} |",
        f"| object | F1 | {objects['f1']:.3f} |",
        f"| object | false positives per um^3 | {result['fp_per_um3']:.2f} |",
        f"| coverage | GT objects with >= {_fmt_pct(cov.get('coverage_threshold'))} coverage | "
        f"{_fmt_surface(cov.get('object_recall_coverage'))} |",
        f"| coverage | predicted components >= {_fmt_pct(cov.get('coverage_threshold'))} on GT | "
        f"{_fmt_surface(cov.get('object_precision_purity'))} |",
        f"| coverage | predicted components | {_fmt_int(cov.get('pred_components'))} |",
        f"| coverage | median fragments per GT object | "
        f"{_fmt_int(cov.get('fragments_per_gt_median'))} |",
        f"| coverage | median GT size (voxels) | "
        f"{_fmt_int(cov.get('gt_size_median_voxels'))} |",
        f"| coverage | median predicted size (voxels) | "
        f"{_fmt_int(cov.get('pred_size_median_voxels'))} |",
        f"| volume | scanned volume (um^3) | {result['volume_um3']:.3f} |",
        "",
    ]
    return "\n".join(lines)


def evaluate_files(
    prediction_path: str | Path,
    target_path: str | Path,
    threshold: float = 0.5,
    iou_threshold: float = 0.5,
    min_voxels: int = 16,
    split_instances: bool = False,
    min_distance: int = 6,
    voxel_size_zyx: tuple[float, float, float] | None = None,
) -> dict:
    prediction = read_label_volume(prediction_path, mmap=True)
    target = read_label_volume(target_path, mmap=True)
    header = read_volume_header(target_path)
    voxel = voxel_size_zyx or header.voxel_size_zyx or (1.0, 1.0, 1.0)
    return evaluate_volume(
        prediction,
        target,
        voxel_size_zyx=voxel,
        threshold=threshold,
        iou_threshold=iou_threshold,
        min_voxels=min_voxels,
        split_instances=split_instances,
        min_distance=min_distance,
    )

def evaluate_instance_volumes(
    prediction,
    target,
    voxel_size_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    iou_threshold: float = 0.5,
    min_voxels: int = 1,
) -> dict:
    """Instance-to-instance evaluation (predicted instance ids vs lumen truth).

    One pass over the volume produces the pair table; object counts come from the
    label histograms and the volume bias from the same histograms, so nothing is
    recomputed per metric.
    """
    pred = np.asarray(prediction, dtype=np.int32)
    gt = np.asarray(target, dtype=np.int32)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")

    table = pair_counts(pred, gt)
    pairs = pairs_from_counts(table, iou_threshold)

    pred_sizes = table["pred_area"]
    gt_sizes = table["gt_area"]
    n_pred = float((pred_sizes > 0).sum() - 1)
    n_gt = float((gt_sizes > 0).sum() - 1)
    tp = float(len(pairs))
    fp = n_pred - tp
    fn = n_gt - tp
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    volume_errors = [
        abs(float(pred_sizes[row["pred"]]) - float(gt_sizes[row["gt"]])) / float(gt_sizes[row["gt"]])
        for row in pairs
        if gt_sizes[row["gt"]] > 0
    ]

    volume_um3 = float(np.prod(voxel_size_zyx)) / 1e12 * float(gt.size)
    return {
        "objects": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "pairs": pairs,
        "n_pred": n_pred,
        "n_gt": n_gt,
        "volume_bias_median": float(np.median(volume_errors)) if volume_errors else None,
        "fp_per_um3": fp / max(volume_um3, 1e-9),
        "iou_threshold": iou_threshold,
        "volume_um3": volume_um3,
    }


def render_instance_report(result: dict, title: str) -> str:
    objects = result["objects"]
    bias = result["volume_bias_median"]
    lines = [
        f"## {title}",
        "",
        "| metric | value |",
        "|---|---|",
        f"| GT instances | {int(result['n_gt'])} |",
        f"| predicted instances | {int(result['n_pred'])} |",
        f"| TP / FP / FN @ IoU {result['iou_threshold']} | "
        f"{int(objects['true_positive'])} / {int(objects['false_positive'])} / "
        f"{int(objects['false_negative'])} |",
        f"| object precision | {objects['precision']:.3f} |",
        f"| object recall | {objects['recall']:.3f} |",
        f"| object F1 | {objects['f1']:.3f} |",
        f"| false positives per um^3 | {result['fp_per_um3']:.1f} |",
        f"| median abs volume error (matched) | "
        f"{'n/a' if bias is None else f'{bias:.2%}'} |",
        "",
    ]
    return chr(10).join(lines)
