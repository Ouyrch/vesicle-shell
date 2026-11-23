"""Sanity checks for a lumen / vesicle-body annotation volume.

A lumen set is only usable as instance truth if every object is (a) non-leaking
(its interior does not connect to the volume border), (b) big enough to be a real
vesicle, (c) not accidentally painted over the membrane, and (d) roughly convex.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _touches_border(mask: np.ndarray) -> bool:
    faces = (mask[0], mask[-1], mask[:, 0], mask[:, -1], mask[:, :, 0], mask[:, :, -1])
    return any(bool(face.any()) for face in faces)


def check_lumen(
    lumen: np.ndarray,
    membrane: np.ndarray | None = None,
    voxel_size_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_voxels: int = 500,
    max_membrane_overlap: float = 0.3,
    max_aspect: float = 4.0,
) -> dict:
    labels = np.asarray(lumen)
    if labels.ndim != 3:
        raise ValueError(f"expected (z, y, x) lumen volume, got {labels.shape}")
    unique = [int(v) for v in np.unique(labels) if v != 0]

    voxel_volume = float(np.prod(voxel_size_zyx))
    objects = []
    problems: list[str] = []

    # Individual objects are connected components of the whole foreground, so a
    # lumen material that encodes many vesicles as one value still works.
    foreground = labels > 0
    components, count = ndimage.label(foreground, structure=ndimage.generate_binary_structure(3, 1))
    boxes = ndimage.find_objects(components)

    for index in range(1, count + 1):
        component = components == index
        voxels = int(component.sum())
        if voxels == 0:
            continue
        box = boxes[index - 1]
        extent = tuple((s.stop - s.start) for s in box)
        aspect = float(max(extent) / max(min(extent), 1))
        radius = float((3.0 * voxels / (4.0 * np.pi)) ** (1.0 / 3.0))
        leaks = _touches_border(component)

        overlap = 0.0
        if membrane is not None:
            overlap = float((component & membrane).sum() / max(voxels, 1))

        objects.append(
            {
                "label": len(objects) + 1,
                "voxels": voxels,
                "volume_um3": voxels * voxel_volume / 1e12,
                "radius_voxels": radius,
                "aspect_ratio": aspect,
                "touches_border": leaks,
                "membrane_overlap": overlap,
            }
        )
        if voxels < min_voxels:
            problems.append(f"object {len(objects)}: only {voxels} voxels (< {min_voxels})")
        if leaks:
            problems.append(f"object {len(objects)}: reaches the volume border")
        if overlap > max_membrane_overlap:
            problems.append(
                f"object {len(objects)}: {overlap:.0%} of it lies inside the membrane label"
            )
        if aspect > max_aspect:
            problems.append(f"object {len(objects)}: aspect ratio {aspect:.1f} > {max_aspect}")

    radii = [row["radius_voxels"] for row in objects]
    summary = (
        f"{len(objects)} lumen objects; "
        f"radius {min(radii):.1f}-{max(radii):.1f} voxels (median {np.median(radii):.1f})"
        if radii
        else "no lumen objects found"
    )
    return {"objects": objects, "problems": problems, "summary": summary}
