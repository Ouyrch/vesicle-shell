"""Rasterize IMOD contours into a uint8 voxel label volume.

Convention (matches the manifest): the volume is ``(z, y, x)`` uint8, ``0`` is
background/unlabeled, ``1..255`` are materials. IMOD stores points as
``(x, y, z)`` with Z running from ``-0.5`` to ``NZ - 0.5``, so a voxel index is
``round(z + 0.5)``.

Closed contours are filled as polygons inside their slice. Open contours are
stroked as a tube of ``stroke_radius`` voxels — that is how a membrane drawn as
a line in IMOD becomes an annotated shell of a known thickness. Scattered-point
objects become small spheres of ``point_radius``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage import draw

from .mod_reader import ImodModel, ImodObject


@dataclass
class RasterizeResult:
    volume: np.ndarray
    stats: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        items = ", ".join(f"{k}={v}" for k, v in self.stats.items())
        lines = [f"rasterized {self.stats.get('material_voxels_total', 0):.0f} voxels ({items})"]
        lines.extend(f"  ! {w}" for w in self.warnings)
        return "\n".join(lines)


def _resolve_materials(
    model: ImodModel,
    object_materials: dict[int | str, int],
    index_base: str | int = "auto",
) -> tuple[dict[int, int], list[str]]:
    """Map model object index -> material id.

    Keys may be object indices (0-based unless ``index_base`` says otherwise) or
    object names. Names win over indices when both are present.
    """
    warnings: list[str] = []
    by_index: dict[int, int] = {}
    by_name: dict[str, int] = {}
    for key, material in object_materials.items():
        if isinstance(key, str):
            by_name[key.strip().lower()] = int(material)
        else:
            by_index[int(key)] = int(material)

    if index_base == "auto":
        base = 0
        if by_index and 0 not in by_index:
            highest = max(by_index)
            if highest == len(model.objects):
                base = 1
                warnings.append(
                    "object_materials uses 1-based object numbers "
                    f"(highest key {highest} == object count); interpreting as 1-based"
                )
    else:
        base = int(index_base)

    mapping: dict[int, int] = {}
    for obj in model.objects:
        material = by_name.get(obj.name.strip().lower())
        if material is None:
            material = by_index.get(obj.index + base)
        if material is not None:
            if not 0 < material < 256:
                raise ValueError(f"material id {material} out of range 1..255")
            mapping[obj.index] = int(material)

    missing = [
        obj.name for obj in model.objects if obj.index not in mapping and obj.n_points > 0
    ]
    if missing:
        warnings.append(
            "objects with points but no material mapping (skipped): " + ", ".join(missing)
        )
    return mapping, warnings


def _disk(radius: int) -> np.ndarray:
    radius = max(int(radius), 0)
    if radius <= 0:
        return np.ones((1, 1), dtype=bool)
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return (yy * yy + xx * xx) <= radius * radius


def _paint_slice(
    canvas: np.ndarray,
    mask: np.ndarray,
    material: int,
) -> None:
    canvas[mask] = np.where(canvas[mask] == 0, material, canvas[mask])


def _stroke_points(
    slice_mask: np.ndarray,
    rows,
    cols,
    radius: int,
) -> np.ndarray:
    rows = np.atleast_1d(np.asarray(rows))
    cols = np.atleast_1d(np.asarray(cols))
    if rows.size == 0:
        return slice_mask
    rr = np.clip(rows.astype(np.int64), 0, slice_mask.shape[0] - 1)
    cc = np.clip(cols.astype(np.int64), 0, slice_mask.shape[1] - 1)
    slice_mask[rr, cc] = True
    if radius > 0:
        slice_mask = ndimage.binary_dilation(slice_mask, structure=_disk(radius))
    return slice_mask


def rasterize_model(
    model: ImodModel,
    shape_zyx: tuple[int, int, int],
    object_materials: dict[int | str, int],
    *,
    index_base: str | int = "auto",
    stroke_radius: int = 1,
    point_radius: int = 2,
    fill_closed: bool = True,
    z_index_offset: float = 0.5,
) -> RasterizeResult:
    nz, ny, nx = (int(v) for v in shape_zyx)
    if min(nz, ny, nx) <= 0:
        raise ValueError(f"invalid volume shape {shape_zyx}")

    mapping, warnings = _resolve_materials(model, object_materials, index_base)
    canvas = np.zeros((nz, ny, nx), dtype=np.uint8)
    stats = {
        "contours_total": 0.0,
        "contours_filled": 0.0,
        "contours_stroked": 0.0,
        "objects_meshed": 0.0,
        "objects_scattered": 0.0,
        "skipped_no_material": 0.0,
        "skipped_multi_z": 0.0,
        "skipped_too_few_points": 0.0,
        "clipped_slices": 0.0,
    }

    for obj in model.objects:
        stats["contours_total"] += len(obj.contours)
        material = mapping.get(obj.index)
        if obj.is_mesh and obj.mesh_count > 0:
            stats["objects_meshed"] += 1
        if material is None:
            stats["skipped_no_material"] += len(obj.contours)
            continue
        if obj.is_scattered:
            stats["objects_scattered"] += 1
            _paint_scattered(canvas, obj, material, point_radius, stats, z_index_offset)
            continue

        for contour in obj.contours:
            if len(contour.points) == 0:
                continue
            if contour.closed:
                if len(contour.points) < 3:
                    stats["skipped_too_few_points"] += 1
                    continue
                if contour.spans_multiple_z:
                    stats["skipped_multi_z"] += 1
                    warnings.append(
                        f"object {obj.name!r}: closed contour spans "
                        f"{np.ptp(contour.points[:, 2]):.1f} slices; filled at its median slice"
                    )
                z_index = int(round(contour.z_model + z_index_offset))
                if not 0 <= z_index < nz:
                    stats["clipped_slices"] += 1
                    continue
                if not fill_closed:
                    _paint_open(canvas, contour, material, max(stroke_radius, 1), nz, z_index_offset, stats)
                    continue
                rows = contour.points[:, 1].astype(np.float64)
                cols = contour.points[:, 0].astype(np.float64)
                rr, cc = draw.polygon(rows, cols, shape=(ny, nx))
                if len(rr) == 0:
                    stats["skipped_too_few_points"] += 1
                    continue
                _paint_coords(canvas, z_index, rr, cc, material)
                stats["contours_filled"] += 1
            else:
                _paint_open(canvas, contour, material, stroke_radius, nz, z_index_offset, stats)

    counts = np.bincount(canvas.ravel(), minlength=256)
    material_voxels = {int(i): int(c) for i, c in enumerate(counts) if i > 0 and c > 0}
    stats["material_voxels_total"] = float(sum(material_voxels.values()))
    stats["foreground_fraction"] = float(sum(material_voxels.values()) / canvas.size)
    stats["materials_present"] = float(len(material_voxels))
    result_stats: dict[str, float] = dict(stats)
    for material_id, count in sorted(material_voxels.items()):
        result_stats[f"voxels_material_{material_id}"] = float(count)
    return RasterizeResult(volume=canvas, stats=result_stats, warnings=warnings)


def _paint_coords(
    canvas: np.ndarray, z_index: int, rows: np.ndarray, cols: np.ndarray, material: int
) -> None:
    rows = np.clip(rows, 0, canvas.shape[1] - 1)
    cols = np.clip(cols, 0, canvas.shape[2] - 1)
    target = canvas[z_index]
    empty = target[rows, cols] == 0
    target[rows[empty], cols[empty]] = material


def _paint_open(
    canvas: np.ndarray,
    contour,
    material: int,
    radius: int,
    nz: int,
    z_index_offset: float,
    stats: dict[str, float],
) -> None:
    pts = contour.points
    zs = np.round(pts[:, 2] + z_index_offset).astype(np.int64)
    by_slice: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for i in range(len(pts)):
        z = int(zs[i])
        if not 0 <= z < nz:
            stats["clipped_slices"] += 1
            continue
        rows_list, cols_list = by_slice.setdefault(z, ([], []))
        if i > 0 and int(zs[i - 1]) == z:
            rows_list.append(np.array([pts[i - 1, 1], pts[i, 1]]))
            cols_list.append(np.array([pts[i - 1, 0], pts[i, 0]]))
        else:
            rows_list.append(np.array([pts[i, 1]]))
            cols_list.append(np.array([pts[i, 0]]))

    if not by_slice:
        return
    for z, (rows_list, cols_list) in by_slice.items():
        mask = np.zeros((canvas.shape[1], canvas.shape[2]), dtype=bool)
        for r, c in zip(rows_list, cols_list):
            if len(r) == 2:
                rr, cc = draw.line(
                    int(round(r[0])), int(round(c[0])), int(round(r[1])), int(round(c[1]))
                )
            else:
                rr, cc = int(round(r[0])), int(round(c[0]))
            mask = _stroke_points(mask, rr, cc, radius)
        _paint_slice(canvas[z], mask, material)
    stats["contours_stroked"] += 1


def _paint_scattered(
    canvas: np.ndarray,
    obj: ImodObject,
    material: int,
    radius: int,
    stats: dict[str, float],
    z_index_offset: float,
) -> None:
    for contour in obj.contours:
        for point in contour.points:
            z = int(round(float(point[2]) + z_index_offset))
            if not 0 <= z < canvas.shape[0]:
                stats["clipped_slices"] += 1
                continue
            mask = np.zeros((canvas.shape[1], canvas.shape[2]), dtype=bool)
            mask = _stroke_points(
                mask, np.array([point[1]]), np.array([point[0]]), max(radius, 1)
            )
            _paint_slice(canvas[z], mask, material)
