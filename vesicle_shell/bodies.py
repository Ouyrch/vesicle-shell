"""Recover vesicle bodies (instances) from an open membrane annotation.

The annotations are membrane traces: in 3D they almost never enclose a cavity, so
``binary_fill_holes`` on the volume does nothing. Slice by slice they often *do*
close, because each slice was drawn as a contour. Filling every slice in 2D and
then stacking therefore recovers a body wherever the contour is closed on that
slice — no extra annotation needed.

What it cannot do is invent the part of a contour that was never drawn: a sweep of
in-plane closing radius (0-4 voxels) and z bridging (0-6 slices) moves the count
from 57 to at most 60 bodies out of 136 large annotated objects, i.e. ~44%. The
remaining objects are open arcs, and no morphology or thickness model recovers
"which vesicle is this arc part of".

Usage::

    from vesicle_shell.bodies import derive_bodies
    bodies = derive_bodies(shell, closing_radius=4, min_voxels=1500)
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _disk(radius: int) -> np.ndarray:
    r = max(int(radius), 0)
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return (y * y + x * x) <= r * r


def derive_bodies(
    shell: np.ndarray,
    closing_radius: int = 4,
    min_voxels: int = 1500,
    include_membrane: bool = True,
    membrane_grow: int = 2,
) -> tuple[np.ndarray, dict]:
    """Turn a membrane trace volume into labelled vesicle bodies.

    Parameters
    ----------
    shell : (z, y, x) bool array
        Membrane annotation or prediction.
    closing_radius : int
        In-plane closing before filling, to bridge sub-voxel gaps in a contour.
    min_voxels : int
        Bodies smaller than this are dropped (they are gaps between membrane
        leaflets, not vesicles).
    include_membrane : bool
        Grow each body over the membrane band so that its volume is the annotated
        envelope rather than only the empty lumen (the membrane is ~1e4 voxels,
        which matters for volume statistics).
    """
    shell = np.asarray(shell) > 0.5
    interior = np.zeros_like(shell)
    footprint = _disk(closing_radius) if closing_radius > 0 else None
    closed_slices = 0
    for z in range(shell.shape[0]):
        sl = shell[z]
        if not sl.any():
            continue
        if footprint is not None:
            sl = ndimage.binary_closing(sl, structure=footprint)
        filled = ndimage.binary_fill_holes(sl)
        added = filled & ~shell[z]
        if added.any():
            closed_slices += 1
        interior[z] = added

    labels, count = ndimage.label(interior, structure=ndimage.generate_binary_structure(3, 1))
    if count == 0:
        return np.zeros(shell.shape, dtype=np.int32), {
            "bodies": 0,
            "closed_slices": closed_slices,
            "dropped": 0,
        }

    sizes = np.bincount(labels.ravel())
    keep = [i for i in range(1, count + 1) if sizes[i] >= min_voxels]

    bodies = np.zeros(shell.shape, dtype=np.int32)
    for new_id, old_id in enumerate(keep, start=1):
        bodies[labels == old_id] = new_id

    if include_membrane and keep:
        # Grow inside each body's own bounding box. Dilating over the whole volume
        # once per body cost 63 full 900 Mvox passes (~5 min) for a 2-voxel ring.
        grown = np.zeros_like(bodies)
        boxes = ndimage.find_objects(bodies)
        for body_id, box in enumerate(boxes, start=1):
            if box is None:
                continue
            padded = tuple(
                slice(max(0, s.start - membrane_grow), min(dim, s.stop + membrane_grow))
                for s, dim in zip(box, bodies.shape)
            )
            mask = bodies[padded] == body_id
            ring = ndimage.binary_dilation(mask, iterations=membrane_grow) & shell[padded]
            grown[padded][mask | ring] = body_id
        bodies = grown

    stats = {
        "bodies": len(keep),
        "closed_slices": closed_slices,
        "dropped": count - len(keep),
        "total_interior_voxels": int(interior.sum()),
    }
    return bodies, stats
