"""Label QA: does the annotation match the target definition?

The question this answers: "the membrane in IMOD was drawn with which brush
width, and is it consistent across tomograms?" A model trained on 13-voxel-thick
envelope labels and evaluated against 2-voxel-thin line labels is not measuring
the same object, and no network swap fixes that.

Thickness is estimated from the Euclidean distance transform: for a shell of
thickness ``t`` the maximum interior distance is about ``t / 2``, so
``thickness ~ 2 * max(EDT)`` inside each connected component.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

# Above this many voxels the EDT is computed on a max-pooled copy to stay fast.
DEFAULT_MAX_EDT_VOXELS = 250_000_000


@dataclass
class LabelQA:
    shape_zyx: tuple[int, int, int]
    voxel_size_zyx: tuple[float, float, float]
    material_voxels: dict[int, int]
    material_components: dict[int, int]
    empty_slices: int
    total_slices: int
    thickness_median_voxels: float | None
    thickness_max_voxels: float | None
    thickness_range_voxels: tuple[float, float] | None
    thickness_eval_stride: int = 1
    equivalent_radius_voxels: float | None = None
    solidity_ratio: float | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def foreground_fraction(self) -> float:
        return sum(self.material_voxels.values()) / float(np.prod(self.shape_zyx))

    @property
    def empty_slice_fraction(self) -> float:
        return self.empty_slices / max(self.total_slices, 1)

    @property
    def thickness_median_angstrom(self) -> float | None:
        if self.thickness_median_voxels is None:
            return None
        return float(np.mean(self.voxel_size_zyx)) * self.thickness_median_voxels

    def as_dict(self) -> dict:
        return {
            "shape_zyx": list(self.shape_zyx),
            "voxel_size_zyx": list(self.voxel_size_zyx),
            "material_voxels": {str(k): int(v) for k, v in self.material_voxels.items()},
            "material_components": {str(k): int(v) for k, v in self.material_components.items()},
            "foreground_fraction": self.foreground_fraction,
            "empty_slice_fraction": self.empty_slice_fraction,
            "thickness_median_voxels": self.thickness_median_voxels,
            "thickness_max_voxels": self.thickness_max_voxels,
            "thickness_median_angstrom": self.thickness_median_angstrom,
            "equivalent_radius_voxels": self.equivalent_radius_voxels,
            "solidity_ratio": self.solidity_ratio,
            "thickness_range_voxels": list(self.thickness_range_voxels or ()),
            "thickness_eval_stride": self.thickness_eval_stride,
            "warnings": self.warnings,
        }


def _max_pool(mask: np.ndarray, stride: int) -> np.ndarray:
    if stride <= 1:
        return mask
    nz, ny, nx = mask.shape
    pad = [(-s) % stride for s in mask.shape]
    padded = np.pad(mask, [(0, p) for p in pad], mode="constant")
    shape = tuple(s // stride for s in padded.shape)
    reduced = padded.reshape(
        shape[0], stride, shape[1], stride, shape[2], stride
    ).max(axis=(1, 3, 5))
    return reduced.astype(bool)


def _thickness(
    mask: np.ndarray, max_voxels: int
) -> tuple[float | None, float | None, int, float | None, float | None]:
    """Return (median thickness, max thickness, stride, median equivalent radius,
    median thickness/diameter ratio).

    The last value separates a shell from a solid object: for a filled sphere the
    "thickness" equals its diameter (ratio -> 1), for a membrane shell it does not.
    """
    if not mask.any():
        return None, None, 1, None, None
    stride = 1
    while mask.size / (stride**3) > max_voxels:
        stride += 1
    pooled = _max_pool(mask, stride)
    if not pooled.any():
        return None, None, stride, None, None

    labels, count = ndimage.label(pooled, structure=ndimage.generate_binary_structure(3, 1))
    if count == 0:
        return None, None, stride, None, None

    per_component: list[float] = []
    radii: list[float] = []
    solidity: list[float] = []
    sizes = np.bincount(labels.ravel())
    order = np.argsort(sizes[1:])[::-1][:20] + 1  # largest 20 components
    for label_id in order:
        component = labels == label_id
        if not component.any():
            continue
        # EDT only inside the component's bounding box keeps this cheap.
        zz, yy, xx = np.nonzero(component)
        bbox = (
            slice(zz.min(), zz.max() + 1),
            slice(yy.min(), yy.max() + 1),
            slice(xx.min(), xx.max() + 1),
        )
        crop = component[bbox]
        # Pad with background: distance_transform_edt only measures to zeroes
        # inside the array, so an unpadded crop inflates the distance of voxels
        # that sit on the crop border (measured: 4.0 vs 2.4 on a 4-voxel shell).
        crop = np.pad(crop, 1, mode="constant", constant_values=False)
        edt = ndimage.distance_transform_edt(crop, sampling=(stride, stride, stride))
        thickness = float(edt.max()) * 2.0
        equivalent_radius = (3.0 * float(component.sum()) * stride**3 / (4.0 * np.pi)) ** (
            1.0 / 3.0
        )
        per_component.append(thickness)
        radii.append(equivalent_radius)
        solidity.append(thickness / max(2.0 * equivalent_radius, 1e-6))

    if not per_component:
        return None, None, stride, None, None
    return (
        float(np.median(per_component)),
        float(np.max(per_component)),
        stride,
        float(np.median(radii)),
        float(np.median(solidity)),
    )


def label_qa(
    volume: np.ndarray,
    voxel_size_zyx: tuple[float, float, float] = (1.0, 1.0, 1.0),
    thickness_range: tuple[float, float] | None = None,
    materials: dict[int, str] | None = None,
    max_edt_voxels: int = DEFAULT_MAX_EDT_VOXELS,
) -> LabelQA:
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"expected a (z, y, x) label volume, got shape {volume.shape}")

    labels_present = np.unique(volume)
    material_voxels: dict[int, int] = {}
    material_components: dict[int, int] = {}
    for value in labels_present:
        value = int(value)
        if value == 0:
            continue
        mask = volume == value
        material_voxels[value] = int(mask.sum())
        _, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
        material_components[value] = int(count)

    foreground = volume > 0
    per_slice = foreground.reshape(foreground.shape[0], -1).any(axis=1)
    empty_slices = int((~per_slice).sum())

    thickness_median, thickness_max, stride, radius, solidity = _thickness(
        foreground, max_edt_voxels
    )

    warnings: list[str] = []
    if not material_voxels:
        warnings.append("label volume has no foreground voxels")
    if solidity is not None and solidity > 0.85:
        warnings.append(
            f"thickness/diameter ratio {solidity:.2f} is close to 1: these labels look "
            "solid rather than shell-like, so 'thickness' here is the object size"
        )
    if thickness_range and thickness_median is not None:
        lo, hi = thickness_range
        if thickness_median < lo * 0.75:
            warnings.append(
                f"median shell thickness {thickness_median:.1f} voxels is well below "
                f"the expected {lo}-{hi}; the brush width or the contour type differs "
                "from the training convention"
            )
        elif thickness_median > hi * 1.25:
            warnings.append(
                f"median shell thickness {thickness_median:.1f} voxels is well above "
                f"the expected {lo}-{hi}; consider a thinner stroke radius"
            )
    if thickness_median is not None and thickness_median < 2.0:
        warnings.append(
            "shell thickness below 2 voxels: voxel-wise Dice becomes unstable and "
            "surface-based metrics should be primary"
        )
    total_slices = int(foreground.shape[0])
    if empty_slices > 0 and empty_slices >= 0.9 * total_slices:
        warnings.append(
            "almost every slice is empty; check the z range of the contours"
        )
    return LabelQA(
        shape_zyx=tuple(int(v) for v in volume.shape),
        voxel_size_zyx=tuple(float(v) for v in voxel_size_zyx),
        material_voxels=material_voxels,
        material_components=material_components,
        empty_slices=empty_slices,
        total_slices=int(volume.shape[0]),
        thickness_median_voxels=thickness_median,
        thickness_max_voxels=thickness_max,
        thickness_range_voxels=thickness_range,
        thickness_eval_stride=stride,
        equivalent_radius_voxels=radius,
        solidity_ratio=solidity,
        warnings=warnings,
    )


def render_markdown(report: LabelQA, title: str, materials: dict[int, str] | None = None) -> str:
    materials = materials or {}
    lines = [f"## {title}", "", "| metric | value |", "|---|---|"]
    lines.append(f"| shape (z,y,x) | {report.shape_zyx} |")
    lines.append(f"| voxel size (Å) | {report.voxel_size_zyx} |")
    lines.append(f"| foreground fraction | {report.foreground_fraction:.4f} |")
    lines.append(f"| empty slices | {report.empty_slices} / {report.total_slices} |")
    if report.thickness_median_voxels is not None:
        angstrom = report.thickness_median_angstrom or 0.0
        lines.append(
            f"| shell thickness (median) | {report.thickness_median_voxels:.1f} voxels "
            f"≈ {angstrom:.0f} Å |"
        )
        lines.append(f"| shell thickness (max) | {report.thickness_max_voxels:.1f} voxels |")
        if report.solidity_ratio is not None:
            lines.append(
                f"| thickness / diameter | {report.solidity_ratio:.2f} "
                "(≈1 means solid, not a shell) |"
            )
        lines.append(f"| thickness EDT stride | {report.thickness_eval_stride} |")
    lines.append("")
    if report.material_voxels:
        lines.append("| material | name | voxels | components |")
        lines.append("|---|---|---|---|")
        for material_id, voxels in sorted(report.material_voxels.items()):
            lines.append(
                f"| {material_id} | {materials.get(material_id, '-')} | {voxels} | "
                f"{report.material_components.get(material_id, 0)} |"
            )
    if report.warnings:
        lines.extend(["", "**warnings**", ""])
        lines.extend(f"- {w}" for w in report.warnings)
    return "\n".join(lines)
