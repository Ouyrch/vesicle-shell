"""Screen an imported volume before the user trains or predicts on it.

Two failure modes have already cost whole afternoons here:

* wrong polarity -- membranes bright in one reconstruction, dark in another. A model
  fitted on one finds nothing (Dice 0.000) on the other until the volume is flipped;
* wrong scale -- 10 A and 13.48 A volumes fed to a model trained at 8.28 A come out
  1.5x too thick, because the network counts voxels, not nanometres.

Both are cheap to detect from the data, so they are checked at import time instead of
being discovered in the scoring report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TRAINED_VOXEL_ANGSTROM = 8.28


def detect_polarity(image_path: Path, mask_path: Path, stride: int = 6) -> dict:
    """Compare intensity inside and outside the label.

    Returns the measured contrast and whether the volume needs flipping to match the
    convention our models were trained on (membranes darker than background).
    """
    from .io import read_label_volume, read_volume

    image = np.asarray(read_volume(image_path, mmap=True)[::stride, ::stride, ::stride],
                       dtype=np.float32)
    mask = np.asarray(read_label_volume(mask_path, mmap=True)[::stride, ::stride, ::stride])
    inside = mask > 0.5
    if inside.sum() < 100 or (~inside).sum() < 100:
        return {"ok": False, "reason": "标注太小或全为背景，无法判断极性"}

    membrane = float(np.median(image[inside]))
    background = float(np.median(image[~inside]))
    spread = float(np.std(image[~inside])) or 1e-9
    contrast = (membrane - background) / spread
    brighter = membrane > background
    return {
        "ok": True,
        "membrane_median": membrane,
        "background_median": background,
        "contrast": contrast,
        "membranes_bright": brighter,
        "invert_required": brighter,          # our models expect dark membranes
        "confident": abs(contrast) > 0.05,
    }


def voxel_note(voxel_angstrom: float, reference: float = TRAINED_VOXEL_ANGSTROM) -> dict:
    """Flag a pixel-size mismatch with the resolution the models were trained at."""
    ratio = float(voxel_angstrom) / float(reference)
    message = None
    if ratio >= 1.15 or ratio <= 0.87:
        direction = "更粗" if ratio > 1 else "更细"
        message = (
            f"体素 {voxel_angstrom:.2f} Å，比模型训练的 {reference:.2f} Å {direction} "
            f"{ratio:.2f} 倍。零样本会明显偏移（膜厚按体素算，物理厚度会差 {ratio:.2f} 倍）："
            f"要么重采样，要么在这份数据上重训。"
        )
    return {"ratio": ratio, "message": message}
