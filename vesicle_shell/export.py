"""Export segmentations: instance tables to CSV, surfaces to binary STL.

Downstream users need numbers (CSV) and geometry (STL/GLB) without installing
anything else here, so the writers are plain numpy: ``skimage`` produces the
marching-cubes surface and this module packs the binary STL.

Voxel coordinates are converted to Angstrom using the volume's voxel size, so the
surface is directly usable in IMOD/ChimeraX/Blender at the right scale.
"""

from __future__ import annotations

import csv
import struct
from pathlib import Path

import numpy as np
from skimage import measure

from .instances import Instance


def instances_to_csv(instances: list[Instance], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "label",
                "voxels",
                "volume_um3",
                "surface_voxels",
                "equivalent_radius_voxels",
                "centroid_z",
                "centroid_y",
                "centroid_x",
            ]
        )
        for row in instances:
            writer.writerow(
                [
                    row.label,
                    row.voxels,
                    f"{row.volume_um3:.6f}",
                    row.surface_voxels,
                    f"{row.equivalent_radius_voxels:.3f}",
                    f"{row.centroid_voxels[0]:.2f}",
                    f"{row.centroid_voxels[1]:.2f}",
                    f"{row.centroid_voxels[2]:.2f}",
                ]
            )
    return path


def _write_binary_stl(path: Path, triangles: np.ndarray, normals: np.ndarray) -> None:
    """Minimal binary STL: 80-byte header, uint32 count, 50 bytes per triangle."""
    with path.open("wb") as handle:
        handle.write(b"tomoseg binary STL".ljust(80, b" "))
        handle.write(struct.pack("<I", len(triangles)))
        for triangle, normal in zip(triangles, normals):
            handle.write(struct.pack("<3f", *normal))
            for vertex in triangle:
                handle.write(struct.pack("<3f", *vertex))
            handle.write(b"\x00\x00")


def mask_to_stl(
    mask: np.ndarray,
    path: str | Path,
    voxel_size_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    level: float = 0.5,
    step_size: int = 1,
) -> Path:
    """Marching cubes over a binary/one-hot mask -> binary STL in Angstrom."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    volume = np.asarray(mask, dtype=np.float32)
    if step_size > 1:
        volume = volume[::step_size, ::step_size, ::step_size]
        voxel_size_zyx = tuple(v * step_size for v in voxel_size_zyx)
    if volume.max() < level:
        raise ValueError(f"{path}: mask is empty, nothing to surface")

    verts, faces, normals, _ = measure.marching_cubes(volume, level=level, step_size=1)
    scale = np.array(
        [voxel_size_zyx[0], voxel_size_zyx[1], voxel_size_zyx[2]], dtype=np.float64
    )
    verts_scaled = verts * scale
    triangles = verts_scaled[faces]
    _write_binary_stl(path, triangles, normals)
    return path


def label_to_stl(
    labels: np.ndarray,
    path: str | Path,
    label_id: int,
    voxel_size_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    shrink: int = 2,
) -> Path:
    """Surface of a single instance, cropped to its bounding box (memory friendly)."""
    from scipy import ndimage

    mask = labels == int(label_id)
    if not mask.any():
        raise ValueError(f"label {label_id} not found")
    boxes = ndimage.find_objects(mask.astype(np.uint8))
    box = boxes[0]
    if box is None:
        raise ValueError(f"label {label_id} has no bounding box")
    pad = 1
    slices = tuple(
        slice(max(0, s.start - pad), min(size, s.stop + pad))
        for s, size in zip(box, mask.shape)
    )
    crop = mask[slices].astype(np.float32)
    return mask_to_stl(crop, path, voxel_size_zyx=voxel_size_zyx)
