from __future__ import annotations

import numpy as np
from scipy import ndimage


def binary_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    predicted = np.asarray(prediction) > threshold
    expected = np.asarray(target) > 0.5

    true_positive = float(np.logical_and(predicted, expected).sum())
    false_positive = float(np.logical_and(predicted, ~expected).sum())
    false_negative = float(np.logical_and(~predicted, expected).sum())

    dice = (2.0 * true_positive + 1e-5) / (
        2.0 * true_positive + false_positive + false_negative + 1e-5
    )
    iou = (true_positive + 1e-5) / (
        true_positive + false_positive + false_negative + 1e-5
    )
    precision = (true_positive + 1e-5) / (true_positive + false_positive + 1e-5)
    recall = (true_positive + 1e-5) / (true_positive + false_negative + 1e-5)
    f1 = (2.0 * precision * recall + 1e-5) / (
        precision + recall + 1e-5
    )
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _surface(mask: np.ndarray) -> np.ndarray:
    structure = ndimage.generate_binary_structure(3, 1)
    eroded = ndimage.binary_erosion(mask, structure=structure, iterations=1)
    return np.logical_and(mask, ~eroded)


def surface_counts(
    prediction: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5,
    tolerance_voxels: float = 1.5,
) -> tuple[float, float]:
    """Return (matched surface voxels, total surface voxels) so callers can
    aggregate a single surface-Dice over many blocks instead of averaging
    per-block ratios."""
    predicted = np.asarray(prediction) > threshold
    expected = np.asarray(target) > 0.5
    if not predicted.any() and not expected.any():
        return 0.0, 0.0
    if not predicted.any() or not expected.any():
        # Count the missed/predicted-only surface so the aggregate is penalised.
        surface = _surface(predicted) if predicted.any() else _surface(expected)
        return 0.0, float(surface.sum())

    predicted_surface = _surface(predicted)
    expected_surface = _surface(expected)
    if not predicted_surface.any() or not expected_surface.any():
        return 0.0, float(predicted_surface.sum() + expected_surface.sum())

    distance_to_expected = ndimage.distance_transform_edt(~expected_surface)
    distance_to_predicted = ndimage.distance_transform_edt(~predicted_surface)
    matched_predicted = np.count_nonzero(
        predicted_surface & (distance_to_expected <= tolerance_voxels)
    )
    matched_expected = np.count_nonzero(
        expected_surface & (distance_to_predicted <= tolerance_voxels)
    )
    denominator = predicted_surface.sum() + expected_surface.sum()
    return float(matched_predicted + matched_expected), float(denominator)


def surface_dice(
    prediction: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5,
    tolerance_voxels: float = 1.5,
) -> float:
    if not np.asarray(target).any() and not (np.asarray(prediction) > threshold).any():
        return 1.0
    matched, denominator = surface_counts(
        prediction,
        target,
        threshold=threshold,
        tolerance_voxels=tolerance_voxels,
    )
    if denominator <= 0:
        return 0.0
    return float(matched / denominator)


def shell_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5,
    tolerance_voxels: float = 1.5,
    surface: bool = True,
) -> dict[str, float]:
    metrics = binary_metrics(prediction, target, threshold=threshold)
    if surface:
        metrics["surface_dice"] = surface_dice(
            prediction,
            target,
            threshold=threshold,
            tolerance_voxels=tolerance_voxels,
        )
    else:
        # Two EDTs on a 900 Mvox volume dominate the runtime; regression runs skip
        # them unless the surface is what is being changed.
        metrics["surface_dice"] = None
    return metrics
