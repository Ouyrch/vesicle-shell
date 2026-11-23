"""Self-checks for the augmentation / volume-validation / warmup changes.

Run with:  python tests/test_pipeline.py
Exits non-zero on the first failed assertion.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vesicle_shell.data import PatchDataset, VolumePair  # noqa: E402
from vesicle_shell.io import write_mrc  # noqa: E402
from vesicle_shell.metrics import surface_counts, surface_dice  # noqa: E402
from vesicle_shell.train import make_lr_lambda  # noqa: E402
from vesicle_shell.validation import evaluate_volumes  # noqa: E402


def _synthetic_pair(directory: Path, name: str, shape=(16, 32, 32)) -> VolumePair:
    z, y, x = shape
    zz, yy, xx = np.meshgrid(
        np.arange(z), np.arange(y), np.arange(x), indexing="ij"
    )
    label = (
        (zz - z / 2) ** 2 + (yy - y / 2) ** 2 + (xx - x / 2) ** 2 <= 36
    ).astype(np.float32)
    image = (label * 4.0 + np.random.default_rng(0).normal(0, 0.2, label.shape)).astype(
        np.float32
    )
    image_path = directory / f"{name}.mrc"
    label_path = directory / f"{name}-seg32bit.mrc"
    write_mrc(image_path, image)
    write_mrc(label_path, label)
    return VolumePair(image_path, label_path, name)


def test_augmentation_keeps_image_label_aligned(tmp_path: Path) -> None:
    """Geometric transforms must hit image and label identically."""
    pair = _synthetic_pair(tmp_path, "geo")
    # Make the image byte-identical to the label so any divergence between the
    # two transform streams shows up as an array mismatch.
    aligned = np.zeros((16, 32, 32), dtype=np.float32)
    aligned[3:9, 10:22, 6:18] = 1.0
    aligned[12:15, 4:9, 20:28] = 1.0
    write_mrc(pair.image_path, aligned)
    write_mrc(pair.label_path, aligned)
    ds = PatchDataset(
        [pair],
        patch_size_zyx=(8, 8, 8),
        samples_per_epoch=8,
        training=True,
        normalize=False,
        foreground_probability=0.0,
        augment=True,
        flip_probability=0.5,
        rotation_probability=1.0,
        intensity_scale_sigma=0.0,
        intensity_shift_sigma=0.0,
        noise_sigma=0.0,
    )
    base = PatchDataset(
        [pair],
        patch_size_zyx=(8, 8, 8),
        samples_per_epoch=8,
        training=True,
        normalize=False,
        foreground_probability=0.0,
        augment=False,
    )
    changed = 0
    for index in range(8):
        image, label = ds[index]
        ref_image, ref_label = base[index]
        assert image.shape == ref_image.shape == (1, 8, 8, 8)
        assert label.shape == image.shape
        # image == label exactly (label*1.0 is the only signal); augmentation
        # with zero photometric jitter must keep that property.
        assert torch.allclose(image, label, atol=1e-5), "image/label misaligned"
        assert label.unique().numel() <= 2
        if not torch.equal(label, ref_label):
            changed += 1
    assert changed > 0, "rotation/flip augmentation never fired"
    print("  augmentation geometry alignment: OK (changed samples:", changed, ")")


def test_augmentation_is_deterministic_per_epoch(tmp_path: Path) -> None:
    pair = _synthetic_pair(tmp_path, "det")
    ds = PatchDataset(
        [pair],
        patch_size_zyx=(8, 8, 8),
        samples_per_epoch=4,
        training=True,
        normalize=False,
        foreground_probability=0.0,
        augment=True,
    )
    ds.set_epoch(3)
    first = ds[0]
    again = ds[0]
    assert torch.equal(first[0], again[0]), "same epoch/index not reproducible"
    ds.set_epoch(4)
    other = ds[0]
    assert not torch.equal(first[0], other[0]), "epoch resampling has no effect"
    print("  epoch resampling determinism: OK")


def test_25d_stacking(tmp_path: Path) -> None:
    """2.5D: thickness slices in, one supervised plane out; no stride crashes."""
    pair = _synthetic_pair(tmp_path, "p25d")
    ds = PatchDataset(
        [pair],
        patch_size_zyx=(1, 8, 8),
        samples_per_epoch=6,
        training=True,
        normalize=False,
        foreground_probability=0.0,
        augment=True,
        thickness=3,
    )
    for index in range(6):
        image, label = ds[index]
        assert image.shape == (3, 8, 8), image.shape
        assert label.shape == (1, 8, 8), label.shape
    # a flipped size-1 axis must not reach torch as a negative stride
    print("  2.5D stacking: OK")


def test_cldice_prefers_connected(tmp_path: Path) -> None:
    """clDice must punish a fragmented shell more than a connected one."""
    import torch

    from vesicle_shell.losses import soft_cl_dice_loss

    target = torch.zeros(1, 1, 32, 32)
    target[..., 8:24, 14:18] = 1.0
    fragmented = target.clone()
    fragmented[..., 10:14, :] = 0.0
    fragmented[..., 18:22, :] = 0.0

    def as_logits(mask):
        return torch.logit((mask * 0.98 + 0.01).clamp(1e-3, 1 - 1e-3))

    good = float(soft_cl_dice_loss(as_logits(target), target, iterations=5))
    bad = float(soft_cl_dice_loss(as_logits(fragmented), target, iterations=5))
    assert good < 0.05, good
    assert bad > 0.2, bad
    print(f"  clDice connected={good:.3f} fragmented={bad:.3f}: OK")


def test_surface_counts_aggregate(tmp_path: Path) -> None:
    target = np.zeros((8, 8, 8), dtype=np.float32)
    target[2:6, 2:6, 2:6] = 1.0
    assert surface_dice(target, target) > 0.99
    matched, total = surface_counts(target, target)
    assert matched > 0 and abs(matched - total) < 1e-6
    disjoint = np.zeros_like(target)
    disjoint[0:2, 0:2, 0:2] = 1.0
    assert surface_counts(disjoint, target)[0] == 0.0
    print("  surface count aggregation: OK")


def test_volume_validator_matches_confusion(tmp_path: Path) -> None:
    pair = _synthetic_pair(tmp_path, "vol")
    label = np.zeros((16, 32, 32), dtype=np.float32)
    label[4:10, 8:20, 8:20] = 1.0
    write_mrc(pair.label_path, label)

    class AlwaysPositive(torch.nn.Module):
        def forward(self, inputs):  # noqa: D401
            return torch.full(
                (inputs.shape[0], 1) + inputs.shape[2:], 20.0, device=inputs.device
            )

    metrics = evaluate_volumes(
        AlwaysPositive(),
        [pair],
        patch_size_zyx=(8, 8, 8),
        slab_size_zyx=(16, 32, 32),
        slabs_per_volume=1,
        threshold=0.5,
        tolerance_voxels=1.5,
        device=torch.device("cpu"),
        amp=False,
        normalize=False,
    )
    expected_fg = float(label.mean())
    assert abs(metrics["recall"] - 1.0) < 1e-6, metrics
    assert abs(metrics["precision"] - expected_fg) < 1e-4, (metrics, expected_fg)
    assert 0.0 <= metrics["surface_dice"] <= 1.0
    assert abs(metrics["dice"] - 2 * expected_fg / (1 + expected_fg)) < 1e-4
    print("  volume validator confusion math: OK", {k: round(v, 4) for k, v in metrics.items()})


def test_warmup_lambda() -> None:
    fn = make_lr_lambda(base_lr=1e-3, min_lr=1e-6, warmup_epochs=5, epochs=60)
    lrs = [fn(step) for step in range(60)]
    assert lrs[0] < 0.25, lrs[0]
    assert abs(lrs[4] - 1.0) < 1e-9, lrs[4]
    assert lrs[-1] < 0.01, lrs[-1]
    assert all(b <= a + 1e-9 for a, b in zip(lrs[4:], lrs[5:])), "decay not monotone"
    print("  warmup + cosine schedule: OK", [round(v, 4) for v in lrs[:6]], "->", round(lrs[-1], 5))


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        test_augmentation_keeps_image_label_aligned(tmp_path)
        test_augmentation_is_deterministic_per_epoch(tmp_path)
        test_25d_stacking(tmp_path)
        test_cldice_prefers_connected(tmp_path)
        test_surface_counts_aggregate(tmp_path)
        test_volume_validator_matches_confusion(tmp_path)
        test_warmup_lambda()
    print("all self-checks passed")


if __name__ == "__main__":
    main()
