"""Manifest validation and label-QA checks."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vesicle_shell.io import write_mrc  # noqa: E402
from vesicle_shell.label_qa import label_qa, render_markdown  # noqa: E402
from vesicle_shell.manifest import (  # noqa: E402
    ManifestError,
    check_preprocess,
    load_manifest,
)


def _touch_volume(path: Path, shape=(8, 16, 16)) -> None:
    write_mrc(path, np.zeros(shape, dtype=np.float32))


def _manifest(tmp_path: Path, **overrides) -> Path:
    for name in ("a.mrc", "b.mrc"):
        _touch_volume(tmp_path / name)
        _touch_volume(tmp_path / name.replace(".mrc", "_seg.mrc"))
    data = {
        "schema": "tomoseg/manifest/1",
        "preprocess_id": "isonet2-v1",
        "materials": {1: "membrane"},
        "label_thickness_voxels": [3, 6],
        "tomograms": [
            {
                "id": "a",
                "image": "a.mrc",
                "seg": "a_seg.mrc",
                "split": "train",
                "voxel_size_angstrom": [8.28, 8.28, 8.28],
                "object_materials": {"membrane": 1},
            },
            {
                "id": "b",
                "image": "b.mrc",
                "seg": "b_seg.mrc",
                "split": "val",
                "voxel_size_angstrom": [8.28, 8.28, 8.28],
                "missing_wedge_deg": 35,
            },
        ],
    }
    data.update(overrides)
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_manifest_loads(tmp_path: Path) -> None:
    manifest = load_manifest(_manifest(tmp_path))
    assert manifest.preprocess_id == "isonet2-v1"
    assert manifest.split_ids() == {"train": ["a"], "val": ["b"], "test": []}
    assert manifest.get("b").missing_wedge_deg == 35
    assert manifest.get("a").object_materials == {"membrane": 1}
    assert manifest.label_thickness_voxels == (3.0, 6.0)
    print("  manifest loads and resolves paths: OK")


def test_manifest_requires_holdout(tmp_path: Path) -> None:
    path = _manifest(tmp_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["tomograms"] = [data["tomograms"][0]]
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    try:
        load_manifest(path)
    except ManifestError as error:
        assert "held-out" in str(error)
        print("  manifest rejects missing holdout: OK")
        return
    raise AssertionError("expected ManifestError")


def test_manifest_requires_preprocess_id(tmp_path: Path) -> None:
    path = _manifest(tmp_path, preprocess_id="")
    try:
        load_manifest(path)
    except ManifestError as error:
        assert "preprocess_id" in str(error)
        print("  manifest requires preprocess_id: OK")
        return
    raise AssertionError("expected ManifestError")


def test_manifest_rejects_missing_file_and_duplicate(tmp_path: Path) -> None:
    path = _manifest(tmp_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["tomograms"][0]["image"] = "nope.mrc"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    try:
        load_manifest(path)
    except ManifestError as error:
        assert "not found" in str(error)
    else:
        raise AssertionError("expected ManifestError for missing file")

    path = _manifest(tmp_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["tomograms"][1]["id"] = "a"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    try:
        load_manifest(path)
    except ManifestError as error:
        assert "duplicate" in str(error)
        print("  manifest rejects missing files and duplicate ids: OK")
        return
    raise AssertionError("expected ManifestError for duplicate id")


def test_preprocess_guard(tmp_path: Path) -> None:
    manifest = load_manifest(_manifest(tmp_path))
    check_preprocess(manifest, "isonet2-v1")
    try:
        check_preprocess(manifest, "isonet2-v2")
    except ManifestError as error:
        assert "preprocess mismatch" in str(error)
        print("  preprocess guard: OK")
        return
    raise AssertionError("expected ManifestError")


def _shell(shape=(40, 64, 64), inner=10.0, outer=14.0) -> np.ndarray:
    zz, yy, xx = np.meshgrid(
        *[np.arange(s) - s / 2 for s in shape], indexing="ij"
    )
    distance = np.sqrt(zz**2 + yy**2 + xx**2)
    return ((distance >= inner) & (distance < outer)).astype(np.uint8)


def test_label_qa_thickness(tmp_path: Path) -> None:
    volume = _shell()
    report = label_qa(volume, (8.28, 8.28, 8.28), thickness_range=(3, 6))
    assert report.material_voxels == {1: int(volume.sum())}
    assert report.thickness_median_voxels is not None
    # shell of 4 voxels -> EDT max 2 -> estimated thickness 4
    assert 2.5 <= report.thickness_median_voxels <= 6.0, report.thickness_median_voxels
    assert not report.warnings, report.warnings
    markdown = render_markdown(report, "tomo x", {1: "membrane"})
    assert "shell thickness" in markdown and "membrane" in markdown
    print(
        f"  label QA thickness: OK ({report.thickness_median_voxels:.1f} voxels, "
        f"{report.material_components[1]} components)"
    )


def test_label_qa_flags_thin_labels(tmp_path: Path) -> None:
    volume = _shell(inner=12.0, outer=13.0)  # 1-voxel shell
    report = label_qa(volume, (8.28,) * 3, thickness_range=(4, 6))
    assert report.thickness_median_voxels is not None
    assert report.thickness_median_voxels < 3.0
    assert any("below the expected" in w or "below 2 voxels" in w for w in report.warnings)
    print("  label QA flags thin labels: OK", report.warnings[:1])


def test_label_qa_empty(tmp_path: Path) -> None:
    report = label_qa(np.zeros((10, 16, 16), dtype=np.uint8))
    assert report.material_voxels == {}
    assert any("no foreground" in w for w in report.warnings)
    print("  label QA handles empty labels: OK")


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        test_manifest_loads(tmp_path)
        test_manifest_requires_holdout(tmp_path)
        test_manifest_requires_preprocess_id(tmp_path)
        test_manifest_rejects_missing_file_and_duplicate(tmp_path)
        test_preprocess_guard(tmp_path)
        test_label_qa_thickness(tmp_path)
        test_label_qa_flags_thin_labels(tmp_path)
        test_label_qa_empty(tmp_path)
    print("manifest + label QA checks passed")


if __name__ == "__main__":
    main()
