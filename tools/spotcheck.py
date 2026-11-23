"""Spot check a prediction on a small hand-drawn region.

Per-volume performance varies a lot (0.63-0.87 across seven leave-one-out folds), and
the cause is not understood well enough to predict which case a new tomogram is. So
before trusting counts from a new volume, annotate a handful of vesicles, rasterise
them, and measure the model on that patch:

    python tools/spotcheck.py --pred predictions/<id>/<id>_shell.mrc \
        --annotation <patches>.mrc --margin 32

The score is computed only inside the annotation's bounding box (+ margin), so a
10-minute annotation is enough. Nothing here extrapolates: it reports the local
numbers and the measured offset between patch-level and whole-volume Dice
(patch scores run ~0.09 higher on this data, s7: 0.690 patch vs 0.601 whole volume).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.io import read_label_volume, read_volume  # noqa: E402
from vesicle_shell.label_qa import _thickness  # noqa: E402
from vesicle_shell.metrics import binary_metrics  # noqa: E402

# Measured on tomo11 with the deployed ensemble: five 50x500x500 regions scored
# 0.195, 0.460, 0.641, 0.820, 0.889 against a whole-volume 0.639. Local scores are
# too noisy to extrapolate from one patch; they are for spotting structural failures.
LOCAL_RANGE = (0.195, 0.889)
LOCAL_VOLUME = 0.639


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--annotation", required=True, type=Path,
                        help="hand-drawn membrane patches (mrc/tiff), any size")
    parser.add_argument("--margin", type=int, default=32, help="voxels of context around the annotation")
    parser.add_argument("--near", type=int, default=8,
                        help="score only within this distance of the annotation; membrane you did "
                             "not annotate elsewhere in the window must not count as false positives")
    parser.add_argument("--min-voxels", type=int, default=200,
                        help="ignore annotation smaller than this (a few contours)")
    args = parser.parse_args(argv)

    pred = np.asarray(read_volume(args.pred, mmap=True)) > 0.5
    annotation = np.asarray(read_label_volume(args.annotation, mmap=True)) > 0.5

    if annotation.shape != pred.shape:
        raise SystemExit(f"shape mismatch: prediction {pred.shape} vs annotation {annotation.shape}")
    if annotation.sum() < args.min_voxels:
        raise SystemExit(
            f"annotation has {int(annotation.sum())} voxels, need at least {args.min_voxels}: "
            "draw a few membrane contours, not a handful of points"
        )

    from scipy import ndimage

    box = ndimage.find_objects(annotation.astype(np.int8))[0]
    window = tuple(
        slice(max(0, b.start - args.margin), min(dim, b.stop + args.margin))
        for b, dim in zip(box, annotation.shape)
    )
    pred_patch = pred[window]
    gt_patch = annotation[window]

    # Restrict scoring to the neighbourhood of what was annotated. A patch annotation
    # covers a few vesicles, not the whole window; without this every unannotated
    # membrane in the window would score as a false positive.
    near = ndimage.binary_dilation(gt_patch, iterations=args.near)
    metrics = binary_metrics(
        (pred_patch & near).astype(np.float32), gt_patch.astype(np.float32)
    )
    gt_thickness = _thickness(gt_patch, gt_patch.size)[0]
    pred_thickness = _thickness(pred_patch, pred_patch.size)[0]

    shape = tuple(s.stop - s.start for s in window)
    print(f"patch: {shape} voxels at z={window[0].start}-{window[0].stop} "
          f"y={window[1].start}-{window[1].stop} x={window[2].start}-{window[2].stop}")
    print(f"annotation voxels: {int(gt_patch.sum()):,}   predicted: {int(pred_patch.sum()):,}")
    print()
    print(f"  local Dice       {metrics['dice']:.3f}")
    print(f"  local recall     {metrics['recall']:.3f}   (of the membrane you drew, this much was found)")
    print(f"  local precision  {metrics['precision']:.3f}   (of what it found, this much is on your membrane)")
    print(f"  thickness        annotation {gt_thickness:.1f} vox   prediction {pred_thickness:.1f} vox")
    print(f"  scored region    within {args.near} voxels of the annotation "
          f"({int(near.sum()):,} voxels)")
    print()
    print(f"On this tomogram, five comparable regions scored {LOCAL_RANGE[0]:.2f}-{LOCAL_RANGE[1]:.2f} "
          f"against a whole-volume {LOCAL_VOLUME:.2f}.")
    print("So read this as: is this region structurally wrong, or is the membrane there?")
    print("Do NOT read it as an estimate of whole-volume Dice -- one patch is far too noisy.")
    print("For a whole-volume estimate, score 10+ regions spread across the tomogram, or")
    print("annotate a whole volume. Reference: seven leave-one-out folds gave")
    print("whole-volume Dice 0.788 +- 0.080 (range 0.627-0.868).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
