"""IMOD .mod round-trip and rasterization checks.

The synthetic writer below follows the published IMOD binary layout
(https://bio3d.colorado.edu/imod/doc/binspec.html). When a real ``.mod`` exported
from 3dmod is available, add it to ``tests/data/`` and assert the same fields
against it — a synthetic file proves the layout is self-consistent, not that
3dmod agrees.
"""

from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vesicle_shell.imod import rasterize_model, read_imod_model  # noqa: E402


def write_mod(
    path: Path,
    objects: list[dict],
    shape_zyx: tuple[int, int, int],
    model_name: str = "synthetic",
) -> None:
    """Write a minimal but spec-conformant IMOD binary model."""
    nz, ny, nx = shape_zyx
    buffer = bytearray(b"IMOD" + b"V1.2")

    header = bytearray(232)
    header[0 : len(model_name)] = model_name.encode()
    struct.pack_into(">4i", header, 128, nx, ny, nz, len(objects))
    struct.pack_into(">f", header, 208, 1.0)  # pixel size
    buffer += header

    for obj in objects:
        obj_header = bytearray(176)
        name = obj.get("name", "obj").encode()
        obj_header[0 : len(name)] = name
        struct.pack_into(">i", obj_header, 128, len(obj["contours"]))
        struct.pack_into(">I", obj_header, 132, int(obj.get("flags", 0)))
        struct.pack_into(">i", obj_header, 168, int(obj.get("mesh_count", 0)))
        buffer += obj_header
        for contour in obj["contours"]:
            points = np.asarray(contour["points"], dtype=np.float32)
            flags = 1 << 3 if contour.get("open") else 0
            struct.pack_into(
                ">4i", (chunk := bytearray(16)), 0, len(points), flags, 0, int(contour.get("surface", 0))
            )
            buffer += chunk
            buffer += points.astype(">f4").tobytes()

    buffer += b"IEOF"
    path.write_bytes(bytes(buffer))


def _square(cx: float, cy: float, cz: float, half: float = 6.0) -> list[list[float]]:
    return [
        [cx - half, cy - half, cz],
        [cx + half, cy - half, cz],
        [cx + half, cy + half, cz],
        [cx - half, cy + half, cz],
    ]


def test_read_closed_contour(tmp_path: Path) -> None:
    path = tmp_path / "closed.mod"
    write_mod(
        path,
        [{"name": "membrane", "contours": [{"points": _square(20, 20, 10)}]}],
        shape_zyx=(30, 40, 40),
    )
    model = read_imod_model(path)
    assert model.shape_xyz == (40, 40, 30), model.shape_xyz
    assert len(model.objects) == 1
    obj = model.objects[0]
    assert obj.name == "membrane" and len(obj.contours) == 1
    contour = obj.contours[0]
    assert contour.closed and contour.points.shape == (4, 3)
    assert abs(float(np.median(contour.points[:, 2])) - 10.0) < 1e-6
    print("  read closed contour: OK")


def test_rasterize_closed_fills_polygon(tmp_path: Path) -> None:
    path = tmp_path / "closed.mod"
    write_mod(
        path,
        [{"name": "membrane", "contours": [{"points": _square(20, 20, 10, 6)}]}],
        shape_zyx=(30, 40, 40),
    )
    model = read_imod_model(path)
    result = rasterize_model(model, (30, 40, 40), {"membrane": 1})
    volume = result.volume
    assert volume.dtype == np.uint8 and volume.max() == 1
    filled = int(volume.sum())
    # 12x12 axis-aligned square -> 121..144 voxels depending on polygon convention
    assert 100 <= filled <= 169, filled
    assert volume[10].sum() == filled, "all voxels should be in the contour slice"
    z_with_data = np.nonzero(volume.reshape(30, -1).any(axis=1))[0].tolist()
    assert z_with_data == [10], z_with_data
    print(f"  rasterize closed polygon: OK ({filled} voxels at z=10)")


def test_rasterize_open_contour_makes_tube(tmp_path: Path) -> None:
    path = tmp_path / "open.mod"
    line = [[5, 20, 8], [35, 20, 8]]  # 30 points along x at fixed y/z
    write_mod(path, [{"name": "membrane", "contours": [{"points": line, "open": True}]}],
              shape_zyx=(20, 40, 40))
    model = read_imod_model(path)
    assert not model.objects[0].contours[0].closed
    result = rasterize_model(model, (20, 40, 40), {"membrane": 1}, stroke_radius=1)
    slice_mask = result.volume[8]
    rows = np.nonzero(slice_mask.any(axis=1))[0]
    assert rows.size >= 3, rows  # radius 1 -> thickness 3 in y
    cols = np.nonzero(slice_mask.any(axis=0))[0]
    assert cols.min() <= 6 and cols.max() >= 34, (cols.min(), cols.max())
    print(f"  rasterize open contour as tube: OK (thickness {rows.size}, span {cols.min()}..{cols.max()})")


def test_object_name_and_index_mapping(tmp_path: Path) -> None:
    path = tmp_path / "multi.mod"
    write_mod(
        path,
        [
            {"name": "membrane", "contours": [{"points": _square(10, 10, 5, 3)}]},
            {"name": "capsid", "contours": [{"points": _square(30, 30, 15, 4)}]},
        ],
        shape_zyx=(20, 40, 40),
    )
    model = read_imod_model(path)
    by_name = rasterize_model(model, (20, 40, 40), {"membrane": 1, "capsid": 2})
    assert set(np.unique(by_name.volume)) == {0, 1, 2}
    # 1-based object numbers must be detected, not silently shifted
    by_one_based = rasterize_model(model, (20, 40, 40), {1: 1, 2: 2})
    assert set(np.unique(by_one_based.volume)) == {0, 1, 2}
    assert any("1-based" in w for w in by_one_based.warnings)
    unmapped = rasterize_model(model, (20, 40, 40), {"membrane": 1})
    assert set(np.unique(unmapped.volume)) == {0, 1}
    assert any("no material mapping" in w for w in unmapped.warnings)
    print("  object name / index mapping: OK")


def test_out_of_range_slices_are_counted(tmp_path: Path) -> None:
    path = tmp_path / "far.mod"
    write_mod(path, [{"name": "membrane", "contours": [{"points": _square(20, 20, 99, 5)}]}],
              shape_zyx=(20, 40, 40))
    model = read_imod_model(path)
    result = rasterize_model(model, (20, 40, 40), {"membrane": 1})
    assert result.volume.sum() == 0
    assert result.stats["clipped_slices"] >= 1
    print("  out-of-range slices: OK (clipped, counted)")


def test_rejects_non_imod(tmp_path: Path) -> None:
    path = tmp_path / "bad.mod"
    path.write_bytes(b"NOPE" + b"\0" * 400)
    try:
        read_imod_model(path)
    except ValueError as error:
        assert "IMOD stamp" in str(error)
        print("  rejects non-IMOD input: OK")
        return
    raise AssertionError("expected ModFormatError")


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        test_read_closed_contour(tmp_path)
        test_rasterize_closed_fills_polygon(tmp_path)
        test_rasterize_open_contour_makes_tube(tmp_path)
        test_object_name_and_index_mapping(tmp_path)
        test_out_of_range_slices_are_counted(tmp_path)
        test_rejects_non_imod(tmp_path)
    print("imod checks passed")


if __name__ == "__main__":
    main()
