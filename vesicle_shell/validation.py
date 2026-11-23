from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .blocks import select_dense_blocks, select_uniform_blocks
from .data import VolumePair, estimate_normalization
from .inference import predict_probabilities, predict_probabilities_2p5d
from .io import read_volume, read_volume_header
from .metrics import surface_counts


def evaluate_volumes(
    model: torch.nn.Module,
    pairs: Iterable[VolumePair],
    patch_size_zyx: tuple[int, int, int],
    slab_size_zyx: tuple[int, int, int],
    slabs_per_volume: int,
    threshold: float,
    tolerance_voxels: float,
    device: torch.device,
    amp: bool,
    normalize: bool = True,
    normalization_stride: int = 8,
    batch_size: int = 1,
    seed: int = 0,
    thickness: int = 1,
    sampling: str = "dense",
    margin: int = 0,
) -> dict[str, float]:
    """Evaluate held-out tomograms at volume level.

    Each tomogram is sampled with a fixed set of large 3D blocks that are
    spread over the whole volume; predictions come from the same sliding-window
    inference used for deployment, and all blocks of all volumes are pooled into
    a single confusion matrix. That makes the reported Dice a volume-level
    number instead of a mean over small random patches.
    """
    model.eval()
    true_positive = 0.0
    false_positive = 0.0
    false_negative = 0.0
    surface_matched = 0.0
    surface_total = 0.0

    for pair in pairs:
        header = read_volume_header(pair.image_path)
        shape = header.shape_zyx
        slab = tuple(
            min(int(block), int(size))
            for block, size in zip(slab_size_zyx, shape)
        )

        image = read_volume(pair.image_path, mmap=True)
        label = read_volume(pair.label_path, mmap=True)

        if sampling == "dense":
            blocks = select_dense_blocks(label, slabs_per_volume, slab)
            if not blocks:
                blocks = select_uniform_blocks(
                    shape, slabs_per_volume, slab, seed, pair.name
                )
        else:
            blocks = select_uniform_blocks(shape, slabs_per_volume, slab, seed, pair.name)

        if normalize:
            mean, scale = estimate_normalization(
                Path(pair.image_path),
                sample_stride=normalization_stride,
                low_percentile=0.5,
                high_percentile=99.5,
            )
        else:
            mean, scale = 0.0, 1.0
        # match the training loader: inverted volumes are flipped before scoring, or the
        # model is graded on a polarity it never saw and every metric reads ~0
        inverted = getattr(pair, "invert", False)
        if inverted:
            mean = -mean

        for z0, y0, x0 in blocks:
            crop = np.asarray(
                image[z0 : z0 + slab[0], y0 : y0 + slab[1], x0 : x0 + slab[2]],
                dtype=np.float32,
            )
            target = (
                np.asarray(
                    label[z0 : z0 + slab[0], y0 : y0 + slab[1], x0 : x0 + slab[2]],
                    dtype=np.float32,
                )
                > 0.5
            )
            if inverted:
                crop = -crop
            if normalize:
                crop = np.clip((crop - mean) / scale, -8.0, 8.0).astype(np.float32)

            if thickness > 1:
                probability = predict_probabilities_2p5d(
                    model,
                    crop,
                    thickness=thickness,
                    tile=int(patch_size_zyx[1]),
                    overlap=0.5,
                    batch_size=max(batch_size, 4),
                    device=device,
                    amp=amp,
                )
            else:
                probability = predict_probabilities(
                    model,
                    crop,
                    patch_size_zyx=patch_size_zyx,
                    overlap=0.5,
                    batch_size=batch_size,
                    device=device,
                    amp=amp,
                )
            predicted = probability > threshold
            if margin > 0:
                predicted = predicted[margin:-margin, margin:-margin, margin:-margin]
                target = target[margin:-margin, margin:-margin, margin:-margin]

            true_positive += float(np.count_nonzero(predicted & target))
            false_positive += float(np.count_nonzero(predicted & ~target))
            false_negative += float(np.count_nonzero(~predicted & target))

            matched, total = surface_counts(
                predicted.astype(np.float32),
                target.astype(np.float32),
                threshold=0.5,
                tolerance_voxels=tolerance_voxels,
            )
            surface_matched += matched
            surface_total += total

    eps = 1e-9
    dice = (2.0 * true_positive + eps) / (
        2.0 * true_positive + false_positive + false_negative + eps
    )
    iou = (true_positive + eps) / (
        true_positive + false_positive + false_negative + eps
    )
    precision = (true_positive + eps) / (true_positive + false_positive + eps)
    recall = (true_positive + eps) / (true_positive + false_negative + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)
    surface = surface_matched / surface_total if surface_total > 0 else 0.0

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "surface_dice": float(surface),
    }
