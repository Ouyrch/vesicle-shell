"""Instance separation, object matching and the eval report."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vesicle_shell.evaluate import evaluate_volume, render_report  # noqa: E402
from vesicle_shell.instances import (  # noqa: E402
    instance_table,
    label_instances,
    match_instances,
    remove_small,
)


def _sphere(shape, center, radius) -> np.ndarray:
    zz, yy, xx = np.meshgrid(
        *[np.arange(s) - c for s, c in zip(shape, center)], indexing="ij"
    )
    return (zz**2 + yy**2 + xx**2) <= radius**2


def test_instances_and_matching(tmp_path: Path) -> None:
    shape = (40, 64, 64)
    gt = np.zeros(shape, dtype=np.uint8)
    gt[_sphere(shape, (10, 20, 20), 5)] = 1
    gt[_sphere(shape, (10, 45, 45), 5)] = 1

    pred = np.zeros(shape, dtype=np.uint8)
    pred[_sphere(shape, (10, 20, 20), 5)] = 1          # matched
    pred[_sphere(shape, (30, 20, 45), 5)] = 1           # spurious

    gt_labels = label_instances(gt, min_voxels=16)
    pred_labels = label_instances(pred, min_voxels=16)
    assert gt_labels.max() == 2 and pred_labels.max() == 2

    objects = match_instances(pred_labels, gt_labels, iou_threshold=0.5)
    assert objects["true_positive"] == 1
    assert objects["false_positive"] == 1
    assert objects["false_negative"] == 1
    assert abs(objects["precision"] - 0.5) < 1e-6
    assert abs(objects["recall"] - 0.5) < 1e-6
    print("  instance matching (1 TP / 1 FP / 1 FN): OK")

    table = instance_table(gt_labels, (8.28, 8.28, 8.28))
    assert len(table) == 2
    assert all(row.voxels > 0 and row.volume_um3 > 0 for row in table)
    print(f"  instance table: OK ({len(table)} objects, "
          f"r_eq={table[0].equivalent_radius_voxels:.1f} voxels)")


def test_remove_small(tmp_path: Path) -> None:
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[2:6, 2:6, 2:6] = True      # 64 voxels
    mask[15, 15, 15] = True         # 1 voxel
    cleaned = remove_small(mask, min_voxels=10)
    assert cleaned.sum() == 64
    print("  remove_small: OK")


def test_evaluate_volume_report(tmp_path: Path) -> None:
    shape = (32, 48, 48)
    gt = _sphere(shape, (16, 24, 24), 6).astype(np.uint8)
    pred = _sphere(shape, (16, 24, 24), 5).astype(np.uint8)
    result = evaluate_volume(
        pred, gt, voxel_size_zyx=(8.28, 8.28, 8.28), min_voxels=16
    )
    assert 0.4 < result["voxel"]["dice"] < 1.0, result["voxel"]
    assert result["objects"]["n_gt"] == 1
    assert result["fp_per_um3"] >= 0.0
    report = render_report(result, "synthetic")
    assert "surface Dice" in report and "per um^3" in report
    print(f"  evaluate + report: OK (dice={result['voxel']['dice']:.3f}, "
          f"FP/um3={result['fp_per_um3']:.2f})")


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        test_instances_and_matching(tmp_path)
        test_remove_small(tmp_path)
        test_evaluate_volume_report(tmp_path)
    print("instance / eval checks passed")


if __name__ == "__main__":
    main()
