from __future__ import annotations

import numpy as np
from scipy import ndimage


def clean_shell(
    probability: np.ndarray,
    threshold: float = 0.5,
    min_component_voxels: int = 16,
    closing_radius: int = 0,
    hysteresis_low: float = 0.0,
) -> np.ndarray:
    """Convert shell probabilities to a binary membrane shell mask.

    The membrane target is intentionally not hole-filled. Hole filling would
    convert the shell annotation into a filled vesicle volume.
    """

    mask = np.asarray(probability) > float(threshold)
    if hysteresis_low > 0.0:
        # Hysteresis ("weak edge linking"): keep weak voxels only where they are
        # connected to a strong seed. Bridges the gaps that split one vesicle
        # into fragments without promoting isolated weak signal into new objects.
        from skimage.filters import apply_hysteresis_threshold

        mask = apply_hysteresis_threshold(
            np.asarray(probability, dtype=np.float32),
            float(hysteresis_low),
            float(threshold),
        )
    if closing_radius > 0:
        structure = ndimage.generate_binary_structure(3, 1)
        mask = ndimage.binary_closing(
            mask,
            structure=structure,
            iterations=int(closing_radius),
        )

    if min_component_voxels > 1 and mask.any():
        labeled, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
        if count > 0:
            sizes = np.bincount(labeled.ravel())
            keep = sizes >= int(min_component_voxels)
            keep[0] = False
            mask = keep[labeled]

    return mask.astype(np.float32)
