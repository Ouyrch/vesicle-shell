from __future__ import annotations

import numpy as np
import torch


def _starts(size: int, patch: int, stride: int) -> list[int]:
    if patch >= size:
        return [0]
    values = list(range(0, size - patch + 1, stride))
    if values[-1] != size - patch:
        values.append(size - patch)
    return values


def _blend_weights(
    patch_size_zyx: tuple[int, int, int],
    dtype: np.dtype,
) -> np.ndarray:
    def triangular(size: int) -> np.ndarray:
        ramp = np.arange(1, size + 1, dtype=np.float32)
        ramp = np.minimum(ramp, size + 1 - ramp)
        return ramp / max(size // 2 + 1, 1)

    pz, py, px = patch_size_zyx
    weights = (
        triangular(pz)[:, None, None]
        * triangular(py)[None, :, None]
        * triangular(px)[None, None, :]
    )
    return weights.astype(dtype, copy=False)


@torch.inference_mode()
def predict_probabilities(
    model: torch.nn.Module,
    volume: np.ndarray,
    patch_size_zyx: tuple[int, int, int],
    overlap: float = 0.5,
    batch_size: int = 1,
    device: torch.device | str = "cpu",
    amp: bool = True,
) -> np.ndarray:
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    patch_size_zyx = tuple(int(value) for value in patch_size_zyx)
    patch_z, patch_y, patch_x = patch_size_zyx
    source = np.asarray(volume, dtype=np.float32)
    pad = (patch_z // 2, patch_y // 2, patch_x // 2)
    padded = np.pad(source, ((pad[0], pad[0]), (pad[1], pad[1]), (pad[2], pad[2])), mode="edge")

    strides = tuple(
        max(1, int(round(patch * (1.0 - overlap))))
        for patch in patch_size_zyx
    )
    z_starts = _starts(padded.shape[0], patch_z, strides[0])
    y_starts = _starts(padded.shape[1], patch_y, strides[1])
    x_starts = _starts(padded.shape[2], patch_x, strides[2])

    accumulator = np.zeros(padded.shape, dtype=np.float16)
    weight_accumulator = np.zeros(padded.shape, dtype=np.float16)
    blend = _blend_weights(patch_size_zyx, np.float16)

    locations = [
        (z0, y0, x0)
        for z0 in z_starts
        for y0 in y_starts
        for x0 in x_starts
    ]
    for offset in range(0, len(locations), batch_size):
        batch_locations = locations[offset : offset + batch_size]
        patches = np.stack(
            [
                padded[z0 : z0 + patch_z, y0 : y0 + patch_y, x0 : x0 + patch_x]
                for z0, y0, x0 in batch_locations
            ],
            axis=0,
        )
        inputs = torch.from_numpy(patches).unsqueeze(1).to(device)
        use_amp = bool(amp and device.type == "cuda")
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(inputs)
        probabilities = torch.sigmoid(logits.float())[:, 0].cpu().numpy()

        for probability, (z0, y0, x0) in zip(probabilities, batch_locations):
            target = (
                slice(z0, z0 + patch_z),
                slice(y0, y0 + patch_y),
                slice(x0, x0 + patch_x),
            )
            accumulator[target] += probability.astype(np.float16) * blend
            weight_accumulator[target] += blend

    normalized = accumulator.astype(np.float32) / np.maximum(
        weight_accumulator.astype(np.float32),
        1e-6,
    )
    return normalized[
        pad[0] : pad[0] + source.shape[0],
        pad[1] : pad[1] + source.shape[1],
        pad[2] : pad[2] + source.shape[2],
    ]

@torch.inference_mode()
def predict_probabilities_2p5d(
    model: torch.nn.Module,
    volume: np.ndarray,
    thickness: int = 3,
    tile: int = 256,
    overlap: float = 0.5,
    batch_size: int = 8,
    device: torch.device | str = "cpu",
    amp: bool = True,
) -> np.ndarray:
    """Sliding-window 2.5D inference: `thickness` stacked slices -> one plane.

    Tiles the XY plane of every slice (the z axis is handled by the channel
    stack, so no z tiling) and blends with a triangular window.
    """
    if thickness < 1:
        raise ValueError("thickness must be >= 1")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    source = np.asarray(volume, dtype=np.float32)
    nz, ny, nx = source.shape
    half = thickness // 2
    if half > 0:
        stacked = np.pad(source, ((half, half), (0, 0), (0, 0)), mode="edge")
    else:
        stacked = source

    pad_xy = tile // 2
    padded = np.pad(stacked, ((0, 0), (pad_xy, pad_xy), (pad_xy, pad_xy)), mode="edge")
    stride = max(1, int(round(tile * (1.0 - overlap))))
    y_starts = _starts(padded.shape[1], tile, stride)
    x_starts = _starts(padded.shape[2], tile, stride)

    def triangular(size: int) -> np.ndarray:
        ramp = np.arange(1, size + 1, dtype=np.float32)
        return np.minimum(ramp, size + 1 - ramp) / max(size // 2 + 1, 1)

    blend = triangular(tile)[:, None] * triangular(tile)[None, :]
    accumulator = np.zeros(padded.shape, dtype=np.float32)
    weight_sum = np.zeros(padded.shape, dtype=np.float32)

    locations = [(z, y0, x0) for z in range(nz) for y0 in y_starts for x0 in x_starts]
    use_amp = bool(amp and device.type == "cuda")
    for offset in range(0, len(locations), batch_size):
        batch = locations[offset : offset + batch_size]
        patches = np.stack(
            [
                padded[z : z + max(thickness, 1), y0 : y0 + tile, x0 : x0 + tile]
                for z, y0, x0 in batch
            ],
            axis=0,
        )
        inputs = torch.from_numpy(patches).to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(inputs)
        probabilities = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
        for probability, (z, y0, x0) in zip(probabilities, batch):
            accumulator[z, y0 : y0 + tile, x0 : x0 + tile] += probability * blend
            weight_sum[z, y0 : y0 + tile, x0 : x0 + tile] += blend

    normalized = accumulator / np.maximum(weight_sum, 1e-6)
    # Drop the z padding introduced for the channel stack and the XY padding.
    return normalized[
        half : half + nz,
        pad_xy : pad_xy + ny,
        pad_xy : pad_xy + nx,
    ]
