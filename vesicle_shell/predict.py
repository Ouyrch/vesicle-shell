from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .config import resolve_path
from .data import estimate_normalization
from .inference import predict_probabilities, predict_probabilities_2p5d
from .instances import label_instances
from .io import (
    MRC_SUFFIXES,
    TIFF_SUFFIXES,
    read_volume,
    read_volume_header,
    write_label_mrc,
    write_mrc,
)
from .model import build_model
from .postprocess import clean_shell


def _input_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    suffixes = MRC_SUFFIXES | TIFF_SUFFIXES
    files = sorted(
        candidate
        for candidate in path.iterdir()
        if candidate.is_file() and candidate.suffix.lower() in suffixes
    )
    if not files:
        raise FileNotFoundError(f"No MRC/TIFF volumes found in {path}")
    return files


def predict(config: dict[str, Any]) -> list[Path]:
    prediction_config = config["predict"]
    data_config = config["data"]
    requested_device = str(prediction_config.get("device", "auto")).lower()
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)
    checkpoint_path = resolve_path(prediction_config["checkpoint"], config)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model_config = checkpoint.get("model_config", config["model"])
    thickness = int(
        checkpoint.get("thickness", config.get("data", {}).get("thickness", 1))
    )
    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    input_path = resolve_path(prediction_config["input"], config)
    output_dir = resolve_path(prediction_config["output_dir"], config)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = _input_files(input_path)

    patch_size = tuple(int(value) for value in prediction_config["patch_size_zyx"])
    overlap = float(prediction_config.get("overlap", 0.5))
    batch_size = int(prediction_config.get("batch_size", 1))
    amp = bool(prediction_config.get("amp", True))
    threshold = float(config["postprocess"].get("threshold", 0.5))
    min_component_voxels = int(
        config["postprocess"].get("min_component_voxels", 16)
    )
    closing_radius = int(config["postprocess"].get("closing_radius", 0))

    outputs: list[Path] = []
    for path in files:
        print(f"Predicting {path.name}")
        header = read_volume_header(path)
        volume = read_volume(path, mmap=True)
        if data_config.get("normalize", True):
            mean, scale = estimate_normalization(
                path,
                sample_stride=int(data_config.get("normalization_stride", 8)),
                low_percentile=0.5,
                high_percentile=99.5,
            )
            normalized = np.clip(
                (np.asarray(volume, dtype=np.float32) - mean) / scale,
                -8.0,
                8.0,
            ).astype(np.float32, copy=False)
        else:
            normalized = np.asarray(volume, dtype=np.float32)

        if thickness > 1:
            probability = predict_probabilities_2p5d(
                model,
                normalized,
                thickness=thickness,
                tile=int(patch_size[1]),
                overlap=overlap,
                batch_size=max(batch_size, 4),
                device=device,
                amp=amp,
            )
        else:
            probability = predict_probabilities(
                model,
                normalized,
                patch_size_zyx=patch_size,
                overlap=overlap,
                batch_size=batch_size,
                device=device,
                amp=amp,
            )
        shell = clean_shell(
            probability,
            threshold=threshold,
            min_component_voxels=min_component_voxels,
            closing_radius=closing_radius,
        )
        output_path = output_dir / f"{path.stem}_shell.mrc"
        write_mrc(output_path, shell, voxel_size_zyx=header.voxel_size_zyx)
        outputs.append(output_path)

        if prediction_config.get("save_probability", False):
            probability_path = output_dir / f"{path.stem}_prob.npy"
            np.save(probability_path, probability.astype(np.float16))
            print(f"Saved probability map {probability_path}")

        if prediction_config.get("save_instances", False):
            labels = label_instances(
                shell > 0.5,
                min_voxels=int(prediction_config.get("instance_min_voxels", 16)),
                split=bool(prediction_config.get("split_touching", False)),
                min_distance=int(prediction_config.get("split_min_distance", 6)),
                probability=probability,
            )
            instance_path = output_dir / f"{path.stem}_instances.mrc"
            write_label_mrc(instance_path, labels, voxel_size_zyx=header.voxel_size_zyx)
            print(f"Saved {int(labels.max())} instances to {instance_path}")
        print(f"Saved {output_path}")
    return outputs
