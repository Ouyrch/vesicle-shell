"""Instance separation and per-object statistics.

Voxel Dice hides the two things a biologist actually cares about: how many
vesicles were missed, and how many spurious ones appear. This module turns a
binary shell mask into instances and reports their geometry.

Shell masks are usually already separated (each vesicle wall is its own
component), so connected components are the default. ``split_touching`` adds a
distance-transform watershed for the merged cases.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Instance:
    label: int
    voxels: int
    volume_um3: float
    surface_voxels: int
    equivalent_radius_voxels: float
    centroid_voxels: tuple[float, float, float]


def _structure(connectivity: int = 1) -> np.ndarray:
    return ndimage.generate_binary_structure(3, connectivity)


def remove_small(mask: np.ndarray, min_voxels: int, connectivity: int = 1) -> np.ndarray:
    if min_voxels <= 1 or not mask.any():
        return mask
    labels, count = ndimage.label(mask, structure=_structure(connectivity))
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    return keep[labels]


def split_touching(
    mask: np.ndarray,
    min_distance: int = 6,
    probability: np.ndarray | None = None,
) -> np.ndarray:
    """Watershed-split merged blobs using EDT peaks as markers."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)

    distance = ndimage.distance_transform_edt(mask)
    coordinates = peak_local_max(
        distance, min_distance=max(1, int(min_distance)), labels=mask, exclude_border=False
    )
    markers = np.zeros(mask.shape, dtype=np.int32)
    for index, (z, y, x) in enumerate(coordinates, start=1):
        markers[z, y, x] = index
    if markers.max() == 0:
        labels, _ = ndimage.label(mask, structure=_structure(1))
        return labels.astype(np.int32)

    elevation = -probability if probability is not None else -distance
    labels = watershed(elevation, markers=markers, mask=mask)
    return labels.astype(np.int32)


def label_instances(
    mask: np.ndarray,
    min_voxels: int = 16,
    split: bool = False,
    min_distance: int = 6,
    probability: np.ndarray | None = None,
) -> np.ndarray:
    """Connected components with the small ones dropped.

    One labeling pass, not two: dropping small components goes through a lookup
    table, because a second ``ndimage.label`` on a 900 Mvox volume costs minutes
    and changes nothing except the ids.
    """
    binary = np.asarray(mask) > 0.5
    if not binary.any():
        return np.zeros(binary.shape, dtype=np.int32)

    labels, count = ndimage.label(binary, structure=_structure(1))
    if count == 0:
        return np.zeros(binary.shape, dtype=np.int32)

    if min_voxels > 1:
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        keep = sizes >= min_voxels
        keep[0] = False
        if not keep.any():
            return np.zeros(binary.shape, dtype=np.int32)
        lut = np.zeros(sizes.size, dtype=np.int32)
        lut[keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
        labels = lut[labels]
        count = int(keep.sum())
        if count == 0:
            return np.zeros(binary.shape, dtype=np.int32)

    if split:
        return split_touching(labels > 0, min_distance=min_distance, probability=probability)
    return labels.astype(np.int32)


def instance_table(
    labels: np.ndarray,
    voxel_size_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_voxels: int = 1,
) -> list[Instance]:
    count = int(labels.max())
    if count == 0:
        return []
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    voxel_um3 = float(np.prod(voxel_size_zyx)) / 1e12  # A^3 -> um^3
    structure = _structure(1)
    rows: list[Instance] = []
    objects = ndimage.find_objects(labels)
    for label_id in range(1, count + 1):
        voxels = int(sizes[label_id])
        if voxels < min_voxels:
            continue
        box = objects[label_id - 1]
        component = labels[box] == label_id
        eroded = ndimage.binary_erosion(component, structure=structure)
        surface = int(np.count_nonzero(component & ~eroded))
        centroid = ndimage.center_of_mass(component)
        rows.append(
            Instance(
                label=label_id,
                voxels=voxels,
                volume_um3=voxels * voxel_um3,
                surface_voxels=surface,
                equivalent_radius_voxels=float((3.0 * voxels / (4.0 * np.pi)) ** (1.0 / 3.0)),
                centroid_voxels=(
                    float(centroid[0] + box[0].start),
                    float(centroid[1] + box[1].start),
                    float(centroid[2] + box[2].start),
                ),
            )
        )
    return rows


def pair_counts(
    prediction: np.ndarray,
    target: np.ndarray,
    chunk_voxels: int = 8_000_000,
) -> dict:
    """Single pass over the volume: count voxels per (pred_label, gt_label) pair.

    Both the matching and the coverage metrics need exactly this table, and every
    duplicate pass costs a 7 GB int64 temporary on a 900 Mvox tomogram. Codes stay
    in int32 whenever the label grid allows it.
    """
    pred = np.ascontiguousarray(prediction)
    gt = np.ascontiguousarray(target)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")

    pred_area = np.bincount(pred.ravel().astype(np.int64, copy=False))
    gt_area = np.bincount(gt.ravel().astype(np.int64, copy=False))
    stride = int(gt_area.size)
    n_codes = stride * int(pred_area.size)
    dtype = np.int32 if n_codes < 2**31 - 1 else np.int64

    rows, cols = pred.shape[1], pred.shape[2]
    chunk = max(1, chunk_voxels // max(1, rows * cols))
    counts = np.zeros(n_codes, dtype=np.int64)
    for z0 in range(0, pred.shape[0], chunk):
        block = (
            pred[z0 : z0 + chunk].ravel().astype(dtype, copy=False) * dtype(stride)
            + gt[z0 : z0 + chunk].ravel().astype(dtype, copy=False)
        )
        counts += np.bincount(block, minlength=n_codes)
        del block

    return {
        "counts": counts,
        "stride": stride,
        "pred_area": pred_area,
        "gt_area": gt_area,
    }


def pairs_from_counts(table: dict, iou_threshold: float = 0.5) -> list[dict[str, float]]:
    counts = table["counts"]
    stride = table["stride"]
    pred_area = table["pred_area"]
    gt_area = table["gt_area"]
    candidates = []
    for code in np.flatnonzero(counts):
        p_id = int(code // stride)
        g_id = int(code % stride)
        if p_id == 0 or g_id == 0:
            continue
        intersection = counts[code]
        union = pred_area[p_id] + gt_area[g_id] - intersection
        iou = float(intersection / union) if union else 0.0
        if iou >= iou_threshold:
            candidates.append({"pred": p_id, "gt": g_id, "iou": iou})
    candidates.sort(key=lambda row: row["iou"], reverse=True)
    used_pred: set[int] = set()
    used_gt: set[int] = set()
    matched: list[dict[str, float]] = []
    for row in candidates:
        if row["pred"] in used_pred or row["gt"] in used_gt:
            continue
        used_pred.add(row["pred"])
        used_gt.add(row["gt"])
        matched.append(row)
    return matched


def match_pairs(
    prediction: np.ndarray,
    target: np.ndarray,
    iou_threshold: float = 0.5,
) -> list[dict[str, float]]:
    """Greedy one-to-one matches as a list of {pred, gt, iou} records."""
    return pairs_from_counts(pair_counts(prediction, target), iou_threshold)


def match_pairs(
    prediction: np.ndarray,
    target: np.ndarray,
    iou_threshold: float = 0.5,
) -> list[dict[str, float]]:
    """Greedy one-to-one matches as a list of {pred, gt, iou} records."""
    pred = np.asarray(prediction, dtype=np.int64)
    gt = np.asarray(target, dtype=np.int64)
    pred_area = np.bincount(pred.ravel())
    gt_area = np.bincount(gt.ravel())
    stride = int(gt.max()) + 1
    rows, cols = pred.shape[1], pred.shape[2]
    chunk = max(1, 4_000_000 // max(1, rows * cols))
    counts_total = None
    for z0 in range(0, pred.shape[0], chunk):
        block = (
            pred[z0 : z0 + chunk].ravel().astype(np.int64) * stride
            + gt[z0 : z0 + chunk].ravel()
        )
        block_counts = np.bincount(block)
        if counts_total is None:
            counts_total = block_counts
        else:
            if block_counts.size > counts_total.size:
                counts_total = np.pad(
                    counts_total, (0, block_counts.size - counts_total.size)
                )
            counts_total[: block_counts.size] += block_counts
        del block, block_counts

    candidates = []
    for code in np.flatnonzero(counts_total):
        p_id = int(code // stride)
        g_id = int(code % stride)
        if p_id == 0 or g_id == 0:
            continue
        intersection = counts_total[code]
        union = pred_area[p_id] + gt_area[g_id] - intersection
        iou = float(intersection / union) if union else 0.0
        if iou >= iou_threshold:
            candidates.append({"pred": p_id, "gt": g_id, "iou": iou})
    candidates.sort(key=lambda row: row["iou"], reverse=True)

    used_pred: set[int] = set()
    used_gt: set[int] = set()
    matched: list[dict[str, float]] = []
    for row in candidates:
        if row["pred"] in used_pred or row["gt"] in used_gt:
            continue
        used_pred.add(row["pred"])
        used_gt.add(row["gt"])
        matched.append(row)
    return matched


def match_instances(
    prediction: np.ndarray,
    target: np.ndarray,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Greedy one-to-one matching by IoU, counted as object TP/FP/FN."""
    pred = np.asarray(prediction)
    gt = np.asarray(target)
    if pred.max() == 0 and gt.max() == 0:
        return {"true_positive": 0.0, "false_positive": 0.0, "false_negative": 0.0,
                "precision": 1.0, "recall": 1.0, "f1": 1.0, "n_pred": 0.0, "n_gt": 0.0}

    table = pair_counts(pred, gt)
    matched = pairs_from_counts(table, iou_threshold)

    n_pred = float((table["pred_area"] > 0).sum() - 1)
    n_gt = float((table["gt_area"] > 0).sum() - 1)
    tp = float(len(matched))
    fp = n_pred - tp
    fn = n_gt - tp
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_pred": n_pred,
        "n_gt": n_gt,
    }


def _label_overlap(labels: np.ndarray, mask: np.ndarray, chunk_voxels: int = 8_000_000):
    """Per-label count of ``mask`` voxels inside each label (chunked bincount)."""
    labels = np.asarray(labels)
    mask = np.asarray(mask)
    n_labels = int(labels.max()) + 1
    total = np.zeros(n_labels, dtype=np.float64)
    rows, cols = labels.shape[1], labels.shape[2]
    chunk = max(1, chunk_voxels // max(1, rows * cols))
    for z0 in range(0, labels.shape[0], chunk):
        block_labels = labels[z0 : z0 + chunk].ravel()
        block_mask = mask[z0 : z0 + chunk].ravel()
        total += np.bincount(
            block_labels, weights=block_mask.astype(np.float64), minlength=n_labels
        )
    return total


def coverage_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
    coverage: float = 0.5,
    fragment_overlap: float = 0.1,
) -> dict[str, float]:
    """Object metrics that behave sensibly on thin shells.

    IoU matching punishes a 1-voxel shell against a 13-voxel shell even when it is
    perfectly centred, and a fragmented prediction that still covers the membrane
    scores near-zero. These metrics answer the questions a biologist asks instead:

    * object recall — share of GT vesicles with >= ``coverage`` of their voxels hit;
    * object precision — share of predicted components that are mostly on GT;
    * fragmentation — how many predicted components each GT object is spread over.
    """
    gt_sizes = np.bincount(gt_labels.ravel())
    pred_sizes = np.bincount(pred_labels.ravel())
    gt_hit = _label_overlap(gt_labels, pred_mask)
    pred_on_gt = _label_overlap(pred_labels, gt_mask)

    gt_objects = np.flatnonzero(gt_sizes[1:]) + 1
    pred_objects = np.flatnonzero(pred_sizes[1:]) + 1
    gt_cov = gt_hit[gt_objects] / np.maximum(gt_sizes[gt_objects], 1)
    pred_purity = pred_on_gt[pred_objects] / np.maximum(pred_sizes[pred_objects], 1)

    # Fragmentation: predicted components covering >= fragment_overlap of a GT object.
    # Pack (gt, pred) into one integer; the multiplier must be the PRED label
    # count, not the GT count, otherwise codes collide when a fragmented
    # prediction has more components than the GT has objects.
    stride = int(pred_labels.max()) + 1
    fragments: dict[int, int] = {}
    labels_f = gt_labels.ravel().astype(np.int64)
    preds_f = pred_labels.ravel().astype(np.int64)
    rows, cols = gt_labels.shape[1], gt_labels.shape[2]
    chunk = max(1, 8_000_000 // max(1, rows * cols))
    for z0 in range(0, gt_labels.shape[0], chunk):
        g = labels_f[z0 * rows * cols : (z0 + chunk) * rows * cols]
        p = preds_f[z0 * rows * cols : (z0 + chunk) * rows * cols]
        pair = np.bincount(g * stride + p)
        idx = np.flatnonzero(pair)
        for code in idx:
            gi = int(code // stride)
            pi = int(code % stride)
            if gi == 0 or pi == 0:
                continue
            intersection = pair[code]
            if intersection >= fragment_overlap * gt_sizes[gi]:
                fragments[gi] = fragments.get(gi, 0) + 1

    fragment_counts = np.array(list(fragments.values())) if fragments else np.array([0.0])
    return {
        "object_recall_coverage": float((gt_cov >= coverage).mean()) if len(gt_cov) else 0.0,
        "object_precision_purity": float((pred_purity >= coverage).mean()) if len(pred_purity) else 0.0,
        "gt_objects": float(len(gt_objects)),
        "pred_components": float(len(pred_objects)),
        "fragments_per_gt_median": float(np.median(fragment_counts)),
        "fragments_per_gt_max": float(np.max(fragment_counts)),
        "coverage_threshold": float(coverage),
        "gt_size_median_voxels": float(np.median(gt_sizes[gt_objects])) if len(gt_objects) else 0.0,
        "pred_size_median_voxels": float(np.median(pred_sizes[pred_objects])) if len(pred_objects) else 0.0,
    }

def _ball(radius: int) -> np.ndarray:
    radius = max(int(radius), 0)
    grid = np.mgrid[-radius : radius + 1, -radius : radius + 1, -radius : radius + 1]
    return (grid**2).sum(axis=0) <= radius * radius


def interiors_from_shell(
    shell: np.ndarray,
    closing_radius: int = 3,
    min_voxels: int = 1500,
    keep_shell: bool = True,
) -> np.ndarray:
    """Turn a membrane *shell* into *vesicle* instances.

    A shell only bounds a vesicle; quantification needs the body. The standard
    trick: seal small gaps, label the background, and treat every background
    component that does not touch the volume border as one vesicle interior.
    With ``keep_shell`` the instance is grown back over the membrane ring so the
    object's volume matches the annotated envelope.
    """
    shell = np.asarray(shell) > 0.5
    if not shell.any():
        return np.zeros(shell.shape, dtype=np.int32)

    sealed = ndimage.binary_closing(shell, structure=_ball(closing_radius)) if closing_radius > 0 else shell
    background = ~sealed
    labels, count = ndimage.label(background, structure=_structure(1))
    if count == 0:
        return np.zeros(shell.shape, dtype=np.int32)

    border_labels = set()
    for face in (labels[0], labels[-1], labels[:, 0], labels[:, -1], labels[:, :, 0], labels[:, :, -1]):
        border_labels.update(int(v) for v in np.unique(face) if v != 0)

    instances = np.zeros(shell.shape, dtype=np.int32)
    next_id = 0
    objects = ndimage.find_objects(labels)
    for label_id in range(1, count + 1):
        if label_id in border_labels:
            continue
        box = objects[label_id - 1]
        if box is None:
            continue
        component = labels[box] == label_id
        if int(component.sum()) < min_voxels:
            continue
        next_id += 1
        instances[box][component] = next_id

    if keep_shell and next_id:
        # Grow each interior over the membrane ring: dilate the instance mask
        # within the shell voxels so volumes include the annotated envelope.
        grown = np.zeros_like(instances)
        for label_id in range(1, next_id + 1):
            mask = instances == label_id
            ring = ndimage.binary_dilation(mask, structure=_structure(1), iterations=max(closing_radius, 1)) & shell
            grown[mask | ring] = label_id
        instances = grown
    return instances
