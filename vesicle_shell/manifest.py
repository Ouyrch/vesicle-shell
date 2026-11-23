"""Manifest: the single entry point that lists tomograms, labels and splits.

Replaces the old "everything is files in one folder, matched by name" convention
with an explicit, validated list. See ROADMAP_tomoseg_v2.md §2.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import yaml

SCHEMA = "tomoseg/manifest/1"
VALID_SPLITS = ("train", "val", "test")


class ManifestError(ValueError):
    """Raised when a manifest is internally inconsistent or points at nothing."""


@dataclass(frozen=True)
class TomogramEntry:
    id: str
    image: Path
    seg: Path | None
    split: str
    voxel_size_angstrom: tuple[float, float, float]
    object_materials: dict[int | str, int] = field(default_factory=dict)
    missing_wedge_deg: float | None = None
    index_base: str | int = "auto"
    notes: str = ""
    # Some reconstructions render membranes dark and some bright; a model fitted on
    # one polarity finds nothing on the other, so the flag belongs to the volume.
    invert: bool = False

    @property
    def voxel_size_zyx(self) -> tuple[float, float, float]:
        return self.voxel_size_angstrom


@dataclass
class Manifest:
    path: Path
    preprocess_id: str
    tomograms: list[TomogramEntry]
    materials: dict[int, str] = field(default_factory=dict)
    label_thickness_voxels: tuple[float, float] | None = None
    schema: str = SCHEMA
    warnings: list[str] = field(default_factory=list)

    def by_split(self) -> dict[str, list[TomogramEntry]]:
        out: dict[str, list[TomogramEntry]] = {name: [] for name in VALID_SPLITS}
        for entry in self.tomograms:
            out[entry.split].append(entry)
        return out

    def split_ids(self) -> dict[str, list[str]]:
        return {k: [e.id for e in v] for k, v in self.by_split().items()}

    def get(self, tomogram_id: str) -> TomogramEntry:
        for entry in self.tomograms:
            if entry.id == tomogram_id:
                return entry
        raise ManifestError(f"unknown tomogram id {tomogram_id!r}")

    def material_name(self, material_id: int) -> str:
        return self.materials.get(int(material_id), f"material_{material_id}")


def _resolve(base: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path)


def _parse_voxel_size(raw, tomogram_id: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ManifestError(
            f"tomogram {tomogram_id!r}: voxel_size_angstrom must be three numbers"
        )
    values = tuple(float(v) for v in raw)
    if min(values) <= 0:
        raise ManifestError(f"tomogram {tomogram_id!r}: voxel size must be positive")
    return values  # type: ignore[return-value]


def load_manifest(path: str | Path, require_train: bool = True) -> Manifest:
    path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ManifestError(f"{path}: manifest must be a mapping")
    base = path.parent
    warnings: list[str] = []

    schema = str(raw.get("schema", ""))
    if schema and schema != SCHEMA:
        warnings.append(f"manifest schema {schema!r} != {SCHEMA!r}; parsing anyway")

    preprocess_id = str(raw.get("preprocess_id", "")).strip()
    if not preprocess_id:
        raise ManifestError(
            "manifest is missing preprocess_id (e.g. isonet2-v1); training and "
            "inference must record which upstream denoise/MW-restoration they used"
        )

    materials: dict[int, str] = {}
    for key, value in (raw.get("materials") or {}).items():
        materials[int(key)] = str(value)
    if materials and 0 in materials:
        raise ManifestError("material 0 is reserved for background/unlabeled")

    thickness = raw.get("label_thickness_voxels")
    if thickness is not None:
        if not isinstance(thickness, (list, tuple)) or len(thickness) != 2:
            raise ManifestError("label_thickness_voxels must be [min, max]")
        lo, hi = float(thickness[0]), float(thickness[1])
        if lo <= 0 or hi < lo:
            raise ManifestError("label_thickness_voxels must satisfy 0 < min <= max")
        thickness = (lo, hi)
    else:
        warnings.append(
            "no label_thickness_voxels set; label QA cannot flag a wrong brush width"
        )

    entries: list[TomogramEntry] = []
    seen: set[str] = set()
    for item in raw.get("tomograms") or []:
        if not isinstance(item, dict):
            raise ManifestError("tomograms entries must be mappings")
        tomogram_id = str(item.get("id", "")).strip()
        if not tomogram_id:
            raise ManifestError("every tomogram needs an id")
        if tomogram_id in seen:
            raise ManifestError(f"duplicate tomogram id {tomogram_id!r}")
        seen.add(tomogram_id)

        split = str(item.get("split", "train")).strip().lower()
        if split not in VALID_SPLITS:
            raise ManifestError(
                f"tomogram {tomogram_id!r}: split must be one of {VALID_SPLITS}, got {split!r}"
            )

        image = _resolve(base, item.get("image"))
        if image is None:
            raise ManifestError(f"tomogram {tomogram_id!r}: image is required")
        seg = _resolve(base, item.get("seg"))
        if seg is None and split in ("train", "val"):
            raise ManifestError(
                f"tomogram {tomogram_id!r}: seg (or .mod) is required for split {split!r}"
            )
        for label, target in (("image", image), ("seg", seg)):
            if target is not None and not target.exists():
                raise ManifestError(
                    f"tomogram {tomogram_id!r}: {label} file not found: {target}"
                )

        object_materials: dict[int | str, int] = {}
        for key, value in (item.get("object_materials") or {}).items():
            object_materials[int(key) if str(key).isdigit() else str(key)] = int(value)

        wedge = item.get("missing_wedge_deg")
        entries.append(
            TomogramEntry(
                id=tomogram_id,
                image=image,
                seg=seg,
                split=split,
                voxel_size_angstrom=_parse_voxel_size(
                    item.get("voxel_size_angstrom"), tomogram_id
                ),
                object_materials=object_materials,
                missing_wedge_deg=None if wedge is None else float(wedge),
                index_base=item.get("index_base", "auto"),
                notes=str(item.get("notes", "")),
                invert=bool(item.get("invert", False)),
            )
        )

    if not entries:
        raise ManifestError(f"{path}: no tomograms listed")

    splits = {entry.split for entry in entries}
    # A manifest used only for inference lists test volumes and nothing else, so the
    # training requirements are enforced by the trainer rather than by the parser.
    if require_train:
        if "train" not in splits:
            raise ManifestError("manifest needs at least one tomogram with split: train")
        if "val" not in splits and "test" not in splits:
            raise ManifestError(
                "manifest needs at least one held-out tomogram (split: val or test); "
                "patch-level validation on training volumes is not a validation"
            )

    thickness_values = {entry.voxel_size_angstrom for entry in entries}
    if len(thickness_values) > 1:
        warnings.append(
            "tomograms have different voxel sizes; resample to a common grid before "
            "any 2.5D thickness interpretation (see ROADMAP §2.2)"
        )

    return Manifest(
        path=path,
        preprocess_id=preprocess_id,
        tomograms=entries,
        materials=materials,
        label_thickness_voxels=thickness,  # type: ignore[arg-type]
        schema=schema or SCHEMA,
        warnings=warnings,
    )


def check_preprocess(manifest: Manifest, expected: str | None) -> None:
    """Refuse to mix training and inference data from different upstream versions."""
    if expected is None:
        return
    if expected.strip() != manifest.preprocess_id:
        raise ManifestError(
            f"preprocess mismatch: manifest says {manifest.preprocess_id!r}, "
            f"requested {expected!r}. Mixing denoise/MW-restoration versions shifts "
            "the input distribution and silently costs Dice."
        )


def entries_for(manifest: Manifest, splits: Iterable[str]) -> list[TomogramEntry]:
    wanted = set(splits)
    return [entry for entry in manifest.tomograms if entry.split in wanted]


def to_pairs(entries: Iterable[TomogramEntry]):
    """Convert manifest entries to the VolumePair objects the datasets consume."""
    from .data import VolumePair  # local import avoids a circular import

    pairs = []
    for entry in entries:
        if entry.seg is None:
            continue
        pairs.append(VolumePair(entry.image, entry.seg, entry.id, invert=entry.invert))
    return pairs
