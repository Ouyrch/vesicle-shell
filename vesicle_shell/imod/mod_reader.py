"""Reader for IMOD binary model files (``.mod``).

Implemented against the IMOD binary model specification
(https://bio3d.colorado.edu/imod/doc/binspec.html):

* 8-byte stamp ``IMOD`` + 4-byte version (``V1.2``), then a 232-byte model header.
* Every object carries a 176-byte object header, then ``n_contours`` contours.
* A contour is ``psize, flags, time, surf`` followed by ``psize`` float32 ``(x, y, z)``
  triplets. All values big-endian.
* Model coordinates are image indices in ``(x, y, z)``; Z runs from ``-0.5`` to
  ``NZ - 0.5``, so the voxel index is ``round(z + 0.5)``.

Only what a segmentation pipeline needs is parsed: object names/flags, contour
points, closed/open/scattered/mesh flags. Trailing binary chunks (IMAT, MINX,
...) are ignored on purpose: they describe viewer state, not geometry.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

IMOD_ID = b"IMOD"
MODEL_HEADER_SIZE = 232
OBJECT_HEADER_SIZE = 176

# Object flags (bits numbered from 0, per the spec).
OBJ_FLAG_OPEN = 1 << 3
OBJ_FLAG_SCATTERED = 1 << 9
OBJ_FLAG_MESH = 1 << 10
# Contour flags.
CONT_FLAG_OPEN = 1 << 3
CONT_FLAG_WILD = 1 << 4


class ModFormatError(ValueError):
    """Raised when a .mod file cannot be decoded as the IMOD binary format."""


@dataclass(frozen=True)
class ImodContour:
    """One contour: ``points`` is (N, 3) float32 in IMOD (x, y, z) model coords."""

    points: np.ndarray
    closed: bool
    surface: int = 0
    wild: bool = False

    @property
    def z_model(self) -> float:
        return float(np.median(self.points[:, 2])) if len(self.points) else 0.0

    @property
    def spans_multiple_z(self) -> bool:
        if len(self.points) < 2:
            return False
        return bool(np.ptp(self.points[:, 2]) > 1.01)


@dataclass
class ImodObject:
    index: int
    name: str
    contours: list[ImodContour] = field(default_factory=list)
    flags: int = 0
    mesh_count: int = 0

    @property
    def is_mesh(self) -> bool:
        return bool(self.flags & OBJ_FLAG_MESH) or self.mesh_count > 0

    @property
    def is_scattered(self) -> bool:
        return bool(self.flags & OBJ_FLAG_SCATTERED)

    @property
    def is_open(self) -> bool:
        return bool(self.flags & OBJ_FLAG_OPEN)

    @property
    def n_points(self) -> int:
        return int(sum(len(contour.points) for contour in self.contours))


@dataclass
class ImodModel:
    path: Path
    name: str
    version: str
    xmax: int
    ymax: int
    zmax: int
    objects: list[ImodObject]
    model_flags: int = 0
    pixel_size: float = 1.0
    units: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def shape_xyz(self) -> tuple[int, int, int]:
        return (self.xmax, self.ymax, self.zmax)

    def object_names(self) -> list[str]:
        return [obj.name for obj in self.objects]

    def summary(self) -> str:
        lines = [
            f"{self.path.name}: model '{self.name}', imod {self.version}, "
            f"dims x={self.xmax} y={self.ymax} z={self.zmax}, objects={len(self.objects)}"
        ]
        for obj in self.objects:
            kind = "mesh" if obj.is_mesh else ("scattered" if obj.is_scattered else "contour")
            open_closed = "open" if obj.is_open else "closed"
            lines.append(
                f"  [{obj.index}] {obj.name!r}: {len(obj.contours)} contours, "
                f"{obj.n_points} points, {kind}, {open_closed}"
            )
        for warning in self.warnings:
            lines.append(f"  ! {warning}")
        return "\n".join(lines)


def _cstring(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace").strip()


def _need(raw: bytes, offset: int, size: int, what: str) -> None:
    if offset + size > len(raw):
        raise ModFormatError(
            f"truncated .mod file: need {size} bytes for {what} at offset {offset}, "
            f"file is {len(raw)} bytes"
        )


def read_imod_model(path: str | Path) -> ImodModel:
    path = Path(path)
    raw = path.read_bytes()
    _need(raw, 0, 8 + MODEL_HEADER_SIZE, "model header")
    if raw[:4] != IMOD_ID:
        raise ModFormatError(
            f"{path} does not start with the IMOD stamp (got {raw[:4]!r}); "
            "ASCII .mod files must be converted with `imodtrans -b` first"
        )
    version = raw[4:8].decode("ascii", "replace")

    offset = 8
    name = _cstring(raw[offset : offset + 128])
    offset += 128
    xmax, ymax, zmax, n_objects = struct.unpack_from(">4i", raw, offset)
    offset += 16
    model_flags = struct.unpack_from(">I", raw, offset)[0]
    offset += 4
    offset += 4 * 4  # drawmode, mousemode, blacklevel, whitelevel
    offset += 12  # x/y/z offset
    offset += 12  # x/y/z scale
    offset += 12  # current object/contour/point
    offset += 8  # res, thresh
    pixel_size = struct.unpack_from(">f", raw, offset)[0]
    offset += 4
    units = struct.unpack_from(">i", raw, offset)[0]
    offset += 4
    offset += 4  # csum
    offset += 12  # alpha/beta/gamma

    warnings: list[str] = []
    if n_objects < 0:
        raise ModFormatError(f"{path}: negative object count ({n_objects})")

    objects: list[ImodObject] = []
    for index in range(n_objects):
        _need(raw, offset, OBJECT_HEADER_SIZE, f"object header #{index}")
        obj_name = _cstring(raw[offset : offset + 64])
        offset += 64
        offset += 64  # 16 uint32 of extra data (IOBJ_EX)
        n_contours = struct.unpack_from(">i", raw, offset)[0]
        offset += 4
        obj_flags = struct.unpack_from(">I", raw, offset)[0]
        offset += 4
        offset += 8  # axis, drawmode
        offset += 12  # red/green/blue
        offset += 4  # pdrawsize
        offset += 8  # symbol, symsize, linewidth2, linewidth, linesty, symflags, sympad, trans
        mesh_count = struct.unpack_from(">i", raw, offset)[0]
        offset += 4
        offset += 4  # surfsize

        if n_contours < 0:
            raise ModFormatError(f"{path}: object #{index} has negative contour count")

        obj = ImodObject(
            index=index,
            name=obj_name or f"object_{index}",
            flags=obj_flags,
            mesh_count=max(mesh_count, 0),
        )
        for contour_index in range(n_contours):
            _need(raw, offset, 16, f"contour header #{index}.{contour_index}")
            psize, cflags, _time, surface = struct.unpack_from(">4i", raw, offset)
            offset += 16
            if psize < 0:
                raise ModFormatError(
                    f"{path}: contour #{index}.{contour_index} has negative point count"
                )
            _need(raw, offset, 12 * psize, f"contour points #{index}.{contour_index}")
            points = np.frombuffer(
                raw, dtype=">f4", count=3 * psize, offset=offset
            ).reshape(psize, 3).astype(np.float32)
            offset += 12 * psize
            closed = not (obj_flags & OBJ_FLAG_OPEN or cflags & CONT_FLAG_OPEN)
            obj.contours.append(
                ImodContour(
                    points=points,
                    closed=closed,
                    surface=int(surface),
                    wild=bool(cflags & CONT_FLAG_WILD),
                )
            )

        if obj.is_mesh and not obj.contours:
            warnings.append(
                f"object #{index} ({obj.name!r}) carries mesh data but no contours; "
                "mesh voxelization is not implemented yet, object skipped"
            )
        if obj.is_scattered:
            warnings.append(
                f"object #{index} ({obj.name!r}) is a scattered-point object; "
                "points are rasterized as small spheres, not filled contours"
            )
        objects.append(obj)

    if offset < len(raw) - 8:
        warnings.append(f"{len(raw) - offset} trailing bytes ignored (viewer chunks)")

    return ImodModel(
        path=path,
        name=name or path.stem,
        version=version,
        xmax=int(xmax),
        ymax=int(ymax),
        zmax=int(zmax),
        objects=objects,
        model_flags=int(model_flags),
        pixel_size=float(pixel_size),
        units=int(units),
        warnings=warnings,
    )
