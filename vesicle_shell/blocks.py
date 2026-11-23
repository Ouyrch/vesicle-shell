"""Deterministic block selection shared by validation and benchmarking.

Both the training-time validator and ``tools/bench.py`` must look at the *same*
kind of blocks, otherwise "best checkpoint" is chosen on a distribution the
deployment never sees: uniform random blocks are mostly background, and a model
that wins there can lose in dense membrane regions (measured: validator ranked
e1_3d above v2, the block benchmark ranked v2 clearly first).

Blocks are chosen from the ground truth, deterministically, so every model and
every run sees the identical voxels.
"""

from __future__ import annotations

import numpy as np

BLOCK_DEFAULT = (64, 320, 320)


def select_dense_blocks(
    label_volume,
    count: int,
    block: tuple[int, int, int] = BLOCK_DEFAULT,
    min_foreground: float = 0.01,
    slice_stride: int = 4,
) -> list[tuple[int, int, int]]:
    """One block per z band, centred on that band's densest slice and window."""
    pz, py, px = block
    nz, ny, nx = label_volume.shape[:3]
    if min(pz, py, px) <= 0:
        raise ValueError("block size must be positive")

    per_slice = np.array(
        [
            float((np.asarray(label_volume[z, ::slice_stride, ::slice_stride]) > 0.5).mean())
            for z in range(nz)
        ]
    )
    band = max(1, nz // max(count, 1))
    blocks: list[tuple[int, int, int]] = []
    for start in range(0, nz, band):
        band_fraction = per_slice[start : start + band]
        if len(band_fraction) == 0:
            continue
        z_peak = start + int(np.argmax(band_fraction))
        if per_slice[z_peak] <= 0:
            continue
        slice_mask = np.asarray(label_volume[z_peak]) > 0.5
        best: tuple[float, int, int] | None = None
        for y0 in range(0, max(1, ny - py), max(py // 2, 1)):
            for x0 in range(0, max(1, nx - px), max(px // 2, 1)):
                fraction = float(slice_mask[y0 : y0 + py, x0 : x0 + px].mean())
                if best is None or fraction > best[0]:
                    best = (fraction, y0, x0)
        if best is None or best[0] < min_foreground:
            continue
        z0 = min(max(0, z_peak - pz // 2), max(0, nz - pz))
        blocks.append((int(z0), int(best[1]), int(best[2])))
    return blocks


def select_uniform_blocks(
    shape_zyx: tuple[int, int, int],
    count: int,
    block: tuple[int, int, int],
    seed: int,
    name: str = "",
) -> list[tuple[int, int, int]]:
    """The old behaviour: uniform random placement, kept for A/B comparisons."""
    import zlib

    pz, py, px = block
    nz, ny, nx = shape_zyx
    rng = np.random.default_rng(seed + zlib.crc32(name.encode("utf-8")) % 1_000_003)

    def start(size: int, patch: int) -> int:
        if patch >= size:
            return 0
        return int(rng.integers(0, size - patch + 1))

    return [(start(nz, pz), start(ny, py), start(nx, px)) for _ in range(max(count, 1))]
