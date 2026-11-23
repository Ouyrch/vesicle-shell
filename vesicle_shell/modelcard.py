"""Model card: everything needed to reproduce or audit a checkpoint.

A checkpoint without its preprocessing (normalization, patch geometry, thickness,
upstream denoiser version) is not reproducible — six months later nobody can say
why the model looks different on new data. The card is written next to the weights
and can be embedded into the checkpoint directory by ``tools/modelcard.py``.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch


def _sha256(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def build_model_card(
    checkpoint_path: str | Path,
    evaluation: dict | None = None,
    notes: str = "",
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    data_config = checkpoint.get("data_config", {}) or {}
    model_config = checkpoint.get("model_config", {}) or {}
    postprocess = checkpoint.get("postprocess", {}) or {}
    metrics = evaluation or checkpoint.get("val_metrics") or {}

    return {
        "schema": "tomoseg/modelcard/1",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights": {
            "path": str(checkpoint_path),
            "sha256": _sha256(checkpoint_path),
            "bytes": checkpoint_path.stat().st_size,
            "epoch": checkpoint.get("epoch"),
        },
        "architecture": model_config,
        "geometry": {
            "patch_size_zyx": checkpoint.get("patch_size_zyx"),
            "thickness": checkpoint.get("thickness", 1),
        },
        "preprocess": {
            "normalize": data_config.get("normalize"),
            "normalization_stride": data_config.get("normalization_stride"),
            "percentiles": [0.5, 99.5],
            "clip": [-8.0, 8.0],
            "expect_preprocess_id": data_config.get("expect_preprocess_id"),
            "manifest": data_config.get("manifest"),
            "note": "normalization statistics are computed per volume from a strided "
                    "subsample; the same code path must be used at inference",
        },
        "postprocess": postprocess,
        "validation": {
            "mode": checkpoint.get("validation_mode"),
            "sampling": checkpoint.get("validation_sampling", "dense"),
            "metrics": metrics,
        },
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "notes": notes,
    }


def write_model_card(checkpoint_path: str | Path, out_path: str | Path | None = None,
                     evaluation: dict | None = None, notes: str = "") -> Path:
    checkpoint_path = Path(checkpoint_path)
    out = Path(out_path) if out_path else checkpoint_path.parent / "model_card.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    card = build_model_card(checkpoint_path, evaluation=evaluation, notes=notes)
    out.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
