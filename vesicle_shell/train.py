from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import resolve_path
from .data import PatchDataset, VolumePair, discover_pairs
from .losses import ShellLoss
from .manifest import check_preprocess, entries_for, load_manifest, to_pairs
from .metrics import shell_metrics
from .model import build_model
from .validation import evaluate_volumes


def make_lr_lambda(
    base_lr: float,
    min_lr: float,
    warmup_epochs: int,
    epochs: int,
):
    """Linear warmup from base_lr/warmup to base_lr, then cosine decay to min_lr."""

    def lr_scale(step: int) -> float:
        if warmup_epochs > 0 and step < warmup_epochs:
            return max((step + 1) / warmup_epochs, 1.0 / max(warmup_epochs, 1))
        progress = (step - warmup_epochs) / max(epochs - warmup_epochs, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return (min_lr + (base_lr - min_lr) * cosine) / base_lr

    return lr_scale


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split_pairs(
    pairs: list[VolumePair],
    validation_names: list[str],
) -> tuple[list[VolumePair], list[VolumePair]]:
    validation_set = set(validation_names)
    train_pairs = [pair for pair in pairs if pair.name not in validation_set]
    val_pairs = [pair for pair in pairs if pair.name in validation_set]
    if not train_pairs:
        raise ValueError("No training volumes remain after validation split")
    if not val_pairs:
        available = ", ".join(pair.name for pair in pairs)
        raise ValueError(
            f"No validation volumes matched {sorted(validation_set)}. "
            f"Available volumes: {available}"
        )
    return train_pairs, val_pairs


def _device_from_config(config: dict[str, Any]) -> torch.device:
    requested = str(config.get("device", "auto")).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _evaluate_patches(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: ShellLoss,
    device: torch.device,
    threshold: float,
    tolerance_voxels: float,
    amp: bool,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    sample_count = 0
    loss_total = 0.0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            loss_total += float(loss.item())

            probabilities = torch.sigmoid(logits.float()).cpu().numpy()
            targets = labels.float().cpu().numpy()
            for probability, target in zip(probabilities, targets):
                metrics = shell_metrics(
                    probability[0],
                    target[0],
                    threshold=threshold,
                    tolerance_voxels=tolerance_voxels,
                )
                for key, value in metrics.items():
                    totals[key] = totals.get(key, 0.0) + float(value)
                sample_count += 1

    if sample_count == 0:
        raise RuntimeError("Validation loader produced no samples")
    metrics = {key: value / sample_count for key, value in totals.items()}
    metrics["loss"] = loss_total / max(len(loader), 1)
    return metrics


def train(config: dict[str, Any]) -> Path:
    training_config = config["training"]
    data_config = config["data"]
    model_config = config["model"]
    loss_config = config["loss"]
    validation_config = config.get("validation", {}) or {}
    validation_mode = str(validation_config.get("mode", "patches")).lower()
    seed = int(training_config.get("seed", 42))
    _set_seed(seed)

    manifest_path = data_config.get("manifest")
    if manifest_path:
        manifest = load_manifest(resolve_path(manifest_path, config))
        check_preprocess(manifest, data_config.get("expect_preprocess_id"))
        train_pairs = to_pairs(entries_for(manifest, ["train"]))
        val_pairs = to_pairs(entries_for(manifest, ["val", "test"]))
        if not val_pairs:
            raise ValueError(
                "manifest has no val/test tomograms; patch-level validation on "
                "training volumes is not a validation"
            )
    else:
        pairs = discover_pairs(
            resolve_path(data_config["image_dir"], config),
            resolve_path(data_config["label_dir"], config),
            label_suffix=data_config.get("label_suffix", "-seg32bit"),
        )
        train_pairs, val_pairs = _split_pairs(
            pairs,
            list(data_config.get("val_tomograms", [])),
        )
    patch_size = tuple(int(value) for value in training_config["patch_size_zyx"])
    normalize = bool(data_config.get("normalize", True))
    thickness = int(data_config.get("thickness", 1))
    if str(model_config.get("arch", "unet3d")).lower() in ("unet2d", "2d", "2.5d", "2p5d"):
        if int(model_config.get("in_channels", thickness)) != thickness:
            raise ValueError(
                f"model.in_channels={model_config.get('in_channels')} must equal "
                f"data.thickness={thickness} for 2.5D training"
            )
    augment_config = config.get("augmentation", {}) or {}
    train_dataset = PatchDataset(
        train_pairs,
        patch_size_zyx=patch_size,
        samples_per_epoch=int(training_config["samples_per_epoch"]),
        training=True,
        seed=seed,
        normalize=normalize,
        normalization_stride=int(data_config.get("normalization_stride", 8)),
        foreground_probability=float(
            training_config.get("foreground_probability", 0.65)
        ),
        min_foreground_voxels=int(
            training_config.get("min_foreground_voxels", 64)
        ),
        augment=bool(augment_config.get("enabled", False)),
        flip_probability=float(augment_config.get("flip_probability", 0.5)),
        rotation_probability=float(
            augment_config.get("rotation_probability", 0.5)
        ),
        intensity_scale_sigma=float(
            augment_config.get("intensity_scale_sigma", 0.0)
        ),
        intensity_shift_sigma=float(
            augment_config.get("intensity_shift_sigma", 0.0)
        ),
        noise_sigma=float(augment_config.get("noise_sigma", 0.0)),
        fourier_amp_match=bool(augment_config.get("fourier_amp_match", False)),
        fourier_amp_strength=float(augment_config.get("fourier_amp_strength", 0.5)),
        resample_each_epoch=bool(
            training_config.get("resample_each_epoch", True)
        ),
        cache_in_memory=bool(data_config.get("cache_in_memory", False)),
        thickness=thickness,
    )
    val_dataset = PatchDataset(
        val_pairs,
        patch_size_zyx=patch_size,
        samples_per_epoch=int(training_config["validation_samples"]),
        training=False,
        seed=seed + 10_000,
        normalize=normalize,
        normalization_stride=int(data_config.get("normalization_stride", 8)),
        foreground_probability=0.0,
        resample_each_epoch=False,
        cache_in_memory=bool(
            data_config.get("cache_in_memory", False)
            and validation_mode == "patches"
        ),
    )

    num_workers = int(training_config.get("num_workers", 0))
    loader_kwargs = {
        "batch_size": int(training_config.get("batch_size", 2)),
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_dataset, shuffle=False, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    device = _device_from_config(training_config)
    model = build_model(model_config).to(device)
    criterion = ShellLoss(**loss_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config.get("weight_decay", 1e-4)),
    )
    epochs = int(training_config["epochs"])
    base_lr = float(training_config["learning_rate"])
    min_lr = float(training_config.get("min_learning_rate", 1e-6))
    warmup_epochs = int(training_config.get("warmup_epochs", 0))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=make_lr_lambda(base_lr, min_lr, warmup_epochs, epochs),
    )
    use_amp = bool(training_config.get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    checkpoint_dir = resolve_path(training_config["checkpoint_dir"], config)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best.pt"
    last_path = checkpoint_dir / "last.pt"
    history_path = checkpoint_dir / "history.json"

    validation_interval = max(1, int(validation_config.get("interval", 1)))
    slab_size = tuple(
        int(value)
        for value in validation_config.get("slab_size_zyx", patch_size)
    )
    slabs_per_volume = int(validation_config.get("slabs_per_volume", 6))
    validation_sampling = str(validation_config.get("sampling", "dense")).lower()

    monitor = str(training_config.get("monitor", "surface_dice"))
    best_score = -float("inf")
    patience = int(training_config.get("early_stopping_patience", 30))
    stale_epochs = 0
    history: list[dict[str, float]] = []
    threshold = float(config["postprocess"].get("threshold", 0.5))
    tolerance = float(training_config.get("surface_tolerance_voxels", 1.5))

    for epoch in range(1, epochs + 1):
        model.train()
        train_dataset.set_epoch(epoch)
        train_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(training_config.get("gradient_clip", 1.0)),
            )
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item())
            progress.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        average_train_loss = train_loss / max(len(train_loader), 1)
        should_validate = (epoch % validation_interval == 0) or (epoch == epochs)
        if not should_validate:
            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": average_train_loss,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "validated": False,
                }
            )
            print(
                f"epoch={epoch:03d} train_loss={average_train_loss:.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} (no validation)"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "model_config": model_config,
                    "data_config": data_config,
                    "postprocess": config["postprocess"],
                    "validation_mode": validation_mode,
                    "thickness": thickness,
                    "patch_size_zyx": list(patch_size),
                },
                last_path,
            )
            continue

        if validation_mode == "volume":
            val_metrics = evaluate_volumes(
                model,
                val_pairs,
                patch_size_zyx=patch_size,
                slab_size_zyx=slab_size,
                slabs_per_volume=slabs_per_volume,
                threshold=threshold,
                tolerance_voxels=tolerance,
                device=device,
                amp=use_amp,
                normalize=normalize,
                normalization_stride=int(
                    data_config.get("normalization_stride", 8)
                ),
                batch_size=int(validation_config.get("batch_size", 1)),
                seed=int(validation_config.get("seed", 0)),
                thickness=thickness,
                sampling=validation_sampling,
                margin=int(validation_config.get("margin", 8)),
            )
            val_metrics["loss"] = float("nan")
        else:
            val_metrics = _evaluate_patches(
                model,
                val_loader,
                criterion,
                device,
                threshold,
                tolerance,
                use_amp,
            )
        row = {
            "epoch": float(epoch),
            "train_loss": average_train_loss,
            **val_metrics,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "validated": True,
        }
        history.append(row)
        print(
            f"epoch={epoch:03d} "
            f"train_loss={average_train_loss:.4f} "
            f"dice={val_metrics['dice']:.4f} "
            f"surface_dice={val_metrics['surface_dice']:.4f} "
            f"recall={val_metrics['recall']:.4f} "
            f"precision={val_metrics['precision']:.4f} "
            f"({validation_mode})"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "model_config": model_config,
            "data_config": data_config,
            "postprocess": config["postprocess"],
            "validation_mode": validation_mode,
            "validation_sampling": validation_sampling,
            "thickness": thickness,
            "patch_size_zyx": list(patch_size),
            "val_metrics": val_metrics,
        }
        torch.save(checkpoint, last_path)

        score = float(val_metrics[monitor])
        if score > best_score:
            best_score = score
            stale_epochs = 0
            torch.save(checkpoint, best_path)
            print(f"  saved new best checkpoint: {best_path}")
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping after {epoch} epochs")
                break

    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return best_path
