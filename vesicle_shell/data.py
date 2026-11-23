from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import intensity_stats, read_volume, read_volume_header


@dataclass(frozen=True)
class VolumePair:
    image_path: Path
    label_path: Path
    name: str
    # membranes are bright in most reconstructions and dark in some; the flip belongs
    # to the volume, not to the model, so it travels with the pair
    invert: bool = False


def discover_pairs(
    image_dir: str | Path,
    label_dir: str | Path,
    label_suffix: str = "-seg32bit",
) -> list[VolumePair]:
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    images = sorted(image_dir.glob("*.mrc"))
    if not images:
        raise FileNotFoundError(f"No .mrc files found in {image_dir}")

    pairs: list[VolumePair] = []
    missing: list[str] = []
    for image_path in images:
        label_path = label_dir / f"{image_path.stem}{label_suffix}.mrc"
        if not label_path.exists():
            missing.append(str(label_path))
            continue
        pairs.append(VolumePair(image_path, label_path, image_path.stem))

    if missing:
        sample = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing label files:\n{sample}")
    return pairs


def audit_dataset(
    pairs: Iterable[VolumePair],
    sample_stride: int = 4,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for pair in pairs:
        image_header = read_volume_header(pair.image_path)
        label_header = read_volume_header(pair.label_path)
        if image_header.shape_zyx != label_header.shape_zyx:
            raise ValueError(
                f"Shape mismatch for {pair.name}: "
                f"image={image_header.shape_zyx}, label={label_header.shape_zyx}"
            )

        image = read_volume(pair.image_path, mmap=True)
        label = read_volume(pair.label_path, mmap=True)
        image_sample = np.asarray(
            image[::sample_stride, ::sample_stride, ::sample_stride]
        )
        label_sample = np.asarray(
            label[::sample_stride, ::sample_stride, ::sample_stride]
        )
        label_values = np.unique(label_sample)
        image_report = intensity_stats(image, sample_stride=sample_stride)

        reports.append(
            {
                "name": pair.name,
                "shape_zyx": image_header.shape_zyx,
                "image_dtype": str(image_header.dtype),
                "label_dtype": str(label_header.dtype),
                "image_voxel_size_zyx": image_header.voxel_size_zyx,
                "label_voxel_size_zyx": label_header.voxel_size_zyx,
                "image_stats": image_report,
                "label_unique": [float(value) for value in label_values[:20]],
                "foreground_fraction_sample": float(np.mean(label_sample > 0.5)),
            }
        )
    return reports


def estimate_normalization(
    path: Path,
    sample_stride: int,
    low_percentile: float,
    high_percentile: float,
) -> tuple[float, float]:
    volume = read_volume(path, mmap=True)
    sample = np.asarray(volume[::sample_stride, ::sample_stride, ::sample_stride])
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        raise ValueError(f"Input volume contains no finite values: {path}")
    low, high = np.percentile(finite, [low_percentile, high_percentile])
    if high <= low:
        low = float(finite.mean())
        high = low + 1.0
    mean = (low + high) * 0.5
    scale = max((high - low) * 0.5, 1e-6)
    return mean, scale


def _random_start(size: int, patch: int, rng: np.random.Generator) -> int:
    if patch >= size:
        return 0
    return int(rng.integers(0, size - patch + 1))


def _tensor_from(array: np.ndarray) -> torch.Tensor:
    """numpy -> torch, copying only when a negative stride is present.

    A flipped size-1 axis stays "C-contiguous" for numpy but still carries a
    negative stride, which torch.from_numpy refuses; the copy is cheap and only
    happens for those samples.
    """
    if any(stride < 0 for stride in array.strides):
        array = array.copy()
    return torch.from_numpy(array)


class PatchDataset(Dataset):
    """Lazy random 3D patch sampler for large MRC tomograms."""

    def __init__(
        self,
        pairs: Iterable[VolumePair],
        patch_size_zyx: tuple[int, int, int],
        samples_per_epoch: int,
        training: bool,
        seed: int = 0,
        normalize: bool = True,
        normalization_stride: int = 8,
        foreground_probability: float = 0.65,
        min_foreground_voxels: int = 32,
        max_sampling_attempts: int = 6,
        augment: bool = False,
        flip_probability: float = 0.5,
        rotation_probability: float = 0.5,
        intensity_scale_sigma: float = 0.0,
        intensity_shift_sigma: float = 0.0,
        noise_sigma: float = 0.0,
        resample_each_epoch: bool = True,
        cache_in_memory: bool = False,
        thickness: int = 1,
        fourier_amp_match: bool = False,
        fourier_amp_strength: float = 0.5,
        fourier_profile_slices: int = 8,
    ) -> None:
        self.pairs = list(pairs)
        if not self.pairs:
            raise ValueError("PatchDataset requires at least one volume pair")

        self.patch_size_zyx = tuple(int(value) for value in patch_size_zyx)
        if len(self.patch_size_zyx) != 3 or min(self.patch_size_zyx) <= 0:
            raise ValueError("patch_size_zyx must contain three positive integers")

        self.samples_per_epoch = int(samples_per_epoch)
        self.training = bool(training)
        self.seed = int(seed)
        self.normalize = bool(normalize)
        self.foreground_probability = float(foreground_probability)
        self.min_foreground_voxels = int(min_foreground_voxels)
        self.max_sampling_attempts = int(max_sampling_attempts)
        # Geometric/photometric augmentation is only ever applied during training.
        self.augment = bool(augment and training)
        self.flip_probability = float(flip_probability)
        self.rotation_probability = float(rotation_probability)
        self.intensity_scale_sigma = float(intensity_scale_sigma)
        self.intensity_shift_sigma = float(intensity_shift_sigma)
        self.noise_sigma = float(noise_sigma)
        # Without an epoch offset every epoch would re-draw the exact same crops
        # (the generator is seeded from the sample index alone).
        self.resample_each_epoch = bool(resample_each_epoch and training)
        self.thickness = int(thickness)
        if self.thickness < 1:
            raise ValueError("thickness must be >= 1")
        if self.thickness > 1 and self.patch_size_zyx[0] != 1:
            raise ValueError(
                "2.5D sampling needs patch_size_zyx[0] == 1: one supervised slice "
                f"per sample, got {self.patch_size_zyx}"
            )
        self.epoch = 0
        # Fourier amplitude matching: give every volume the dataset-mean radial
        # power spectrum (a fixed per-volume radial gain). Kept off by default;
        # only training datasets use it.
        self.fourier_amp_match = bool(fourier_amp_match and training)
        self.fourier_amp_strength = float(fourier_amp_strength)
        self.fourier_profile_slices = int(fourier_profile_slices)
        self._fourier_gain: list[np.ndarray] = []

        self.shapes: list[tuple[int, int, int]] = []
        self.normalization: list[tuple[float, float]] = []
        for pair in self.pairs:
            header = read_volume_header(pair.image_path)
            label_header = read_volume_header(pair.label_path)
            if header.shape_zyx != label_header.shape_zyx:
                raise ValueError(f"Shape mismatch for {pair.name}")
            if any(
                patch > size
                for patch, size in zip(self.patch_size_zyx, header.shape_zyx)
            ):
                raise ValueError(
                    f"Patch {self.patch_size_zyx} does not fit volume "
                    f"{pair.name} {header.shape_zyx}"
                )
            self.shapes.append(header.shape_zyx)
            if self.normalize:
                mean, scale = estimate_normalization(
                    pair.image_path,
                    normalization_stride,
                    0.5,
                    99.5,
                )
                self.normalization.append((-mean, scale) if pair.invert else (mean, scale))
            else:
                self.normalization.append((0.0, 1.0))

        # Optional RAM cache: on a spinning disk every 64x128x128 crop is ~8k
        # scattered 512-byte reads, which dominates step time (measured ~1.6 s
        # per sample vs 0.2 s per GPU step). Caching costs ~1.2 GB per tomogram.
        self.cache_in_memory = bool(cache_in_memory)
        self._cached_images: list[np.ndarray] = []
        self._cached_labels: list[np.ndarray] = []
        if self.cache_in_memory:
            for pair in self.pairs:
                # keep the cache raw: _normalize_patch applies the polarity flip in one
                # place, otherwise cached patches get negated twice
                self._cached_images.append(
                    np.asarray(read_volume(pair.image_path, mmap=False), dtype=np.float32)
                )
                self._cached_labels.append(
                    (np.asarray(read_volume(pair.label_path, mmap=False)) > 0.5).astype(
                        np.uint8
                    )
                )

        # Must run after the optional RAM cache exists.
        if self.fourier_amp_match:
            self._fourier_gain = self._build_fourier_gains()


    def __len__(self) -> int:
        return self.samples_per_epoch

    def _radial_profile(self, image: np.ndarray, patch: tuple[int, int]) -> np.ndarray:
        """Mean 2D power spectrum in ``bins`` radial bins for one volume."""
        py, px = patch
        yy = np.fft.fftfreq(py)[:, None]
        xx = np.fft.fftfreq(px)[None, :]
        radius = np.sqrt(xx**2 + yy**2)
        edges = np.linspace(0, 0.5, 33)
        index = np.digitize(radius.ravel(), edges)
        accumulator = np.zeros(len(edges) + 1)
        counts = np.zeros(len(edges) + 1)

        slices = np.linspace(
            0,
            max(image.shape[0] - 1, 0),
            num=min(self.fourier_profile_slices, image.shape[0]),
            dtype=int,
        )
        for z in np.unique(slices):
            slice_2d = np.asarray(image[z], dtype=np.float32)
            if slice_2d.shape[0] < py or slice_2d.shape[1] < px:
                continue
            y0 = (slice_2d.shape[0] - py) // 2
            x0 = (slice_2d.shape[1] - px) // 2
            crop = slice_2d[y0 : y0 + py, x0 : x0 + px]
            crop = crop - crop.mean()
            power = np.abs(np.fft.fft2(crop)) ** 2
            flat_index = index
            accumulator += np.bincount(
                flat_index, weights=power.ravel(), minlength=len(edges) + 1
            )
            counts += np.bincount(flat_index, minlength=len(edges) + 1)

        profile = np.where(counts > 0, accumulator / np.maximum(counts, 1), np.nan)
        # Fill empty outer bins with their nearest valid neighbour.
        valid = np.isfinite(profile) & (counts > 0)
        if not valid.any():
            return np.ones(len(edges) + 1)
        profile = np.interp(
            np.arange(len(profile)), np.flatnonzero(valid), profile[valid]
        )
        return profile

    def _build_fourier_gains(self) -> list[np.ndarray]:
        py, px = self.patch_size_zyx[1], self.patch_size_zyx[2]
        profiles = []
        for index, pair in enumerate(self.pairs):
            image = (
                self._cached_images[index]
                if self.cache_in_memory
                else read_volume(pair.image_path, mmap=True)
            )
            profiles.append(self._radial_profile(image, (py, px)))
        target = np.mean(np.array(profiles), axis=0)

        yy = np.fft.fftfreq(py)[:, None]
        xx = np.fft.fftfreq(px)[None, :]
        radius = np.sqrt(xx**2 + yy**2)
        edges = np.linspace(0, 0.5, 33)
        bin_index = np.clip(np.digitize(radius, edges), 0, len(target) - 1)

        gains = []
        for profile in profiles:
            ratio = target / np.maximum(profile, 1e-12)
            gain = np.power(ratio[bin_index], 0.5 * self.fourier_amp_strength)
            gain = np.clip(gain, 0.25, 4.0).astype(np.float32)
            gains.append(gain)
        return gains

    def _apply_fourier_gain(self, patch: np.ndarray, volume_index: int) -> np.ndarray:
        gain = self._fourier_gain[volume_index]
        spectrum = np.fft.fft2(patch, axes=(-2, -1))
        spectrum *= gain[None, :, :]
        return np.fft.ifft2(spectrum, axes=(-2, -1)).real.astype(np.float32)

    def set_epoch(self, epoch: int) -> None:
        """Advance the sampler so each epoch draws different crops/augmentations."""
        self.epoch = int(epoch)

    def _normalize_patch(self, patch: np.ndarray, volume_index: int) -> np.ndarray:
        mean, scale = self.normalization[volume_index]
        values = np.asarray(patch, dtype=np.float32)
        if self.pairs[volume_index].invert:
            values = -values
        normalized = np.clip(
            (values - mean) / scale,
            -8.0,
            8.0,
        )
        return normalized.astype(np.float32, copy=False)

    def _augment(
        self,
        image_patch: np.ndarray,
        label_patch: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply identical geometric transforms to image and label, plus
        photometric jitter to the image only.

        Tomograms in this dataset are isotropic (8.28 A on every axis), so
        axis flips and 90-degree in-plane rotations are anatomically valid and
        never distort vesicle geometry.
        """
        for axis in (0, 1, 2):
            if self.flip_probability > 0.0 and rng.random() < self.flip_probability:
                image_patch = np.flip(image_patch, axis=axis)
                label_patch = np.flip(label_patch, axis=axis)

        if self.rotation_probability > 0.0 and rng.random() < self.rotation_probability:
            turns = int(rng.integers(1, 4))
            image_patch = np.rot90(image_patch, k=turns, axes=(1, 2))
            label_patch = np.rot90(label_patch, k=turns, axes=(1, 2))

        image_patch = np.ascontiguousarray(image_patch, dtype=np.float32)
        label_patch = np.ascontiguousarray(label_patch, dtype=np.float32)

        if self.intensity_scale_sigma > 0.0:
            gain = 1.0 + float(rng.normal(0.0, self.intensity_scale_sigma))
            image_patch = image_patch * max(gain, 0.25)
        if self.intensity_shift_sigma > 0.0:
            offset = float(rng.normal(0.0, self.intensity_shift_sigma))
            image_patch = image_patch + offset
        if self.noise_sigma > 0.0:
            image_patch = image_patch + rng.normal(
                0.0, self.noise_sigma, size=image_patch.shape
            ).astype(np.float32)

        return image_patch.astype(np.float32, copy=False), label_patch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        epoch_offset = (
            self.epoch * 1_000_003 if self.resample_each_epoch else 0
        )
        rng = np.random.default_rng(self.seed + int(index) + epoch_offset)
        volume_index = int(index % len(self.pairs))
        pair = self.pairs[volume_index]
        if self.cache_in_memory:
            image = self._cached_images[volume_index]
            label = self._cached_labels[volume_index]
        else:
            image = read_volume(pair.image_path, mmap=True)
            label = read_volume(pair.label_path, mmap=True)

        pz, py, px = self.patch_size_zyx
        use_foreground = (
            self.training
            and self.foreground_probability > 0.0
            and rng.random() < self.foreground_probability
        )
        attempts = self.max_sampling_attempts if use_foreground else 1
        last_patch = None

        for _ in range(attempts):
            z0 = _random_start(label.shape[0], pz, rng)
            y0 = _random_start(label.shape[1], py, rng)
            x0 = _random_start(label.shape[2], px, rng)
            label_patch = np.asarray(
                label[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px],
                dtype=np.float32,
            )
            last_patch = (z0, y0, x0, label_patch)
            if not use_foreground:
                break
            if int(np.count_nonzero(label_patch > 0.5)) >= self.min_foreground_voxels:
                break

        if last_patch is None:
            raise RuntimeError("Patch sampling failed")
        z0, y0, x0, label_patch = last_patch
        if self.thickness > 1:
            # 2.5D: stack `thickness` neighbouring slices as channels; the label
            # is only the centre slice. Edge slices are clamped, not padded, so
            # the stack never leaves the volume.
            half = self.thickness // 2
            z_indices = np.clip(
                np.arange(z0 - half, z0 - half + self.thickness),
                0,
                image.shape[0] - 1,
            )
            image_patch = np.stack(
                [
                    np.asarray(image[z, y0 : y0 + py, x0 : x0 + px], dtype=np.float32)
                    for z in z_indices
                ]
            )
        else:
            image_patch = np.asarray(
                image[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px],
                dtype=np.float32,
            )
        if self.normalize:
            image_patch = self._normalize_patch(image_patch, volume_index)

        label_patch = (label_patch > 0.5).astype(np.float32, copy=False)
        if self.augment:
            image_patch, label_patch = self._augment(image_patch, label_patch, rng)
        if self.fourier_amp_match:
            image_patch = self._apply_fourier_gain(image_patch, volume_index)

        image_array = np.ascontiguousarray(image_patch)
        label_array = np.ascontiguousarray(label_patch)
        if self.thickness > 1:
            # 2.5D: (thickness, H, W) is already the channel layout.
            return _tensor_from(image_array), _tensor_from(label_array)
        return _tensor_from(image_array).unsqueeze(0), _tensor_from(
            label_array
        ).unsqueeze(0)
