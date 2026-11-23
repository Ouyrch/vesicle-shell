from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import tifffile


MRC_DTYPES = {
    0: np.dtype("int8"),
    1: np.dtype("int16"),
    2: np.dtype("float32"),
    3: np.dtype("complex64"),
    4: np.dtype("float64"),
    6: np.dtype("uint16"),
    12: np.dtype("float16"),   # IMOD/Warp write denoised tomograms as 16-bit float
}

MRC_SUFFIXES = {".mrc", ".rec", ".st"}
TIFF_SUFFIXES = {".tif", ".tiff"}


@dataclass(frozen=True)
class VolumeHeader:
    """Format-independent header: shape, dtype and (maybe) voxel size.

    TIFF stacks from the IMOD pipeline carry no usable spacing (XResolution 1/1,
    ResolutionUnit none), so ``voxel_size_zyx`` is None there and the manifest
    must supply it. Guessing 1.0 A would silently break thickness and density.
    """

    shape_zyx: tuple[int, int, int]
    dtype: np.dtype
    voxel_size_zyx: tuple[float, float, float] | None
    source_format: str
    path: Path


@dataclass(frozen=True)
class MrcHeader:
    shape_zyx: tuple[int, int, int]
    mode: int
    dtype: np.dtype
    data_offset: int
    voxel_size_zyx: tuple[float, float, float] | None


def read_mrc_header(path: str | Path) -> MrcHeader:
    path = Path(path)
    with path.open("rb") as handle:
        header = np.frombuffer(handle.read(1024), dtype=np.int32)

    nx, ny, nz, mode = (int(value) for value in header[:4])
    if min(nx, ny, nz) <= 0:
        raise ValueError(f"Invalid MRC dimensions in {path}: {(nx, ny, nz)}")
    if mode not in MRC_DTYPES:
        raise ValueError(f"Unsupported MRC mode {mode} in {path}")

    nsymbt = int(header[23])
    data_offset = 1024 + max(0, nsymbt)
    dtype = MRC_DTYPES[mode]

    cella = header[10:13].view(np.float32)
    voxel_size = None
    if np.all(cella > 0):
        voxel_size = (
            float(cella[2] / nz),
            float(cella[1] / ny),
            float(cella[0] / nx),
        )

    return MrcHeader(
        shape_zyx=(nz, ny, nx),
        mode=mode,
        dtype=dtype,
        data_offset=data_offset,
        voxel_size_zyx=voxel_size,
    )


def read_mrc(path: str | Path, mmap: bool = True) -> np.ndarray:
    path = Path(path)
    header = read_mrc_header(path)
    nz, ny, nx = header.shape_zyx
    expected_bytes = int(np.prod(header.shape_zyx)) * header.dtype.itemsize
    actual_bytes = path.stat().st_size - header.data_offset
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"MRC payload size mismatch for {path}: "
            f"expected {expected_bytes} bytes, found {actual_bytes}"
        )

    if mmap:
        return np.memmap(
            path,
            mode="r",
            dtype=header.dtype,
            offset=header.data_offset,
            shape=(nz, ny, nx),
            order="C",
        )
    return np.fromfile(path, dtype=header.dtype, offset=header.data_offset).reshape(
        nz, ny, nx
    )


def read_tiff_header(path: str | Path) -> VolumeHeader:
    path = Path(path)
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        shape = tuple(int(v) for v in series.shape)
        dtype = np.dtype(series.dtype)
        axes = series.axes
    if len(shape) == 2:
        shape = (1,) + shape
        axes = "Q" + axes
    if len(shape) != 3:
        raise ValueError(f"{path}: expected a 3D TIFF stack, got shape {shape} ({axes})")
    if axes[-2:] not in ("YX", "yx"):
        raise ValueError(f"{path}: unsupported TIFF axes {axes!r}; expected ...YX")
    return VolumeHeader(
        shape_zyx=shape,  # type: ignore[arg-type]
        dtype=dtype,
        voxel_size_zyx=None,
        source_format="tiff",
        path=path,
    )


def read_tiff(path: str | Path, mmap: bool = True) -> np.ndarray:
    path = Path(path)
    if mmap:
        try:
            data = tifffile.memmap(path, mode="r")
            return data if data.ndim == 3 else data[None]
        except (ValueError, OSError):
            # Compressed or tiled stacks cannot be memmapped; load instead.
            pass
    data = tifffile.imread(path)
    return data if data.ndim == 3 else data[None]


def read_volume_header(path: str | Path) -> VolumeHeader:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in MRC_SUFFIXES:
        header = read_mrc_header(path)
        return VolumeHeader(
            shape_zyx=header.shape_zyx,
            dtype=header.dtype,
            voxel_size_zyx=header.voxel_size_zyx,
            source_format="mrc",
            path=path,
        )
    if suffix in TIFF_SUFFIXES:
        return read_tiff_header(path)
    raise ValueError(f"unsupported volume format {suffix!r} ({path})")


def read_volume(path: str | Path, mmap: bool = True) -> np.ndarray:
    """Read a tomogram or label stack from MRC/ST or a multi-page TIFF."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in MRC_SUFFIXES:
        return read_mrc(path, mmap=mmap)
    if suffix in TIFF_SUFFIXES:
        return read_tiff(path, mmap=mmap)
    raise ValueError(f"unsupported volume format {suffix!r} ({path})")


def label_values(volume: np.ndarray, sample_stride: int = 4) -> list[int]:
    """Distinct values of a label stack (subsampled), in the style of np.unique."""
    data = np.asarray(volume[::sample_stride, ::sample_stride, ::sample_stride])
    return [int(v) for v in np.unique(data)]


def read_label_volume(path: str | Path, mmap: bool = True) -> np.ndarray:
    """Read a label stack as uint8, normalising 0/255 masks to 0/1.

    Refuses volumes with too many distinct values (that is image data, not a
    label) and anything above uint8, so a wrongly-pointed path fails loudly.
    """
    data = read_volume(path, mmap=mmap)
    values = label_values(data)
    if len(values) > 16:
        raise ValueError(
            f"{path}: {len(values)} distinct values; this looks like image data, "
            "not a label stack"
        )
    if values and max(values) > 255:
        raise ValueError(f"{path}: label values up to {max(values)} exceed uint8")
    if values == [0, 255]:
        data = (np.asarray(data) > 0).astype(np.uint8)
    return np.asarray(data).astype(np.uint8, copy=False)


def write_volume(
    path: str | Path,
    data: np.ndarray,
    voxel_size_zyx: tuple[float, float, float] | None = None,
) -> None:
    """Write a volume as MRC or TIFF, chosen by the output suffix."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in MRC_SUFFIXES:
        write_mrc(path, data, voxel_size_zyx=voxel_size_zyx)
        return
    if suffix in TIFF_SUFFIXES:
        path.parent.mkdir(parents=True, exist_ok=True)
        array = np.asarray(data)
        if array.ndim != 3:
            raise ValueError(f"{path}: expected a 3D volume, got {array.shape}")
        tifffile.imwrite(path, array, photometric="minisblack", metadata={"axes": "ZYX"})
        return
    raise ValueError(f"unsupported volume format {suffix!r} ({path})")


def robust_normalize(
    volume: np.ndarray,
    low_percentile: float = 0.5,
    high_percentile: float = 99.5,
    sample_stride: int = 8,
) -> np.ndarray:
    sample = np.asarray(volume[::sample_stride, ::sample_stride, ::sample_stride])
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        raise ValueError("Input volume contains no finite values")

    low, high = np.percentile(finite, [low_percentile, high_percentile])
    if high <= low:
        low = float(finite.mean())
        high = low + 1.0

    mean = float((low + high) * 0.5)
    scale = float((high - low) * 0.5)
    output = (np.asarray(volume, dtype=np.float32) - mean) / max(scale, 1e-6)
    return np.clip(output, -8.0, 8.0).astype(np.float32, copy=False)


def intensity_stats(volume: np.ndarray, sample_stride: int = 8) -> dict[str, Any]:
    sample = np.asarray(volume[::sample_stride, ::sample_stride, ::sample_stride])
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        return {
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "p0.5": None,
            "p99.5": None,
        }
    low, high = np.percentile(finite, [0.5, 99.5])
    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "p0.5": float(low),
        "p99.5": float(high),
    }


def write_label_mrc(
    path: str | Path,
    data: np.ndarray,
    voxel_size_zyx: tuple[float, float, float] | None = None,
    dtype=np.uint16,
) -> None:
    """Write integer labels (instance ids) as MRC without casting to float."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(data)
    if array.max() > np.iinfo(dtype).max:
        raise ValueError(
            f"{path}: highest label {int(array.max())} exceeds {np.dtype(dtype).name}"
        )
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(array.astype(dtype))
        if voxel_size_zyx is not None:
            mrc.voxel_size = (
                float(voxel_size_zyx[2]),
                float(voxel_size_zyx[1]),
                float(voxel_size_zyx[0]),
            )


def write_mrc(
    path: str | Path,
    data: np.ndarray,
    voxel_size_zyx: tuple[float, float, float] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(data, dtype=np.float32)
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(data)
        if voxel_size_zyx is not None:
            mrc.voxel_size = (
                float(voxel_size_zyx[2]),
                float(voxel_size_zyx[1]),
                float(voxel_size_zyx[0]),
            )
