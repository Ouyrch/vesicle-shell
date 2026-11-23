"""Fourier diagnostics: is the missing wedge still there, and do volumes match?

Two questions this answers before spending time on augmentation work:

1. **Missing wedge** — a tomogram reconstructed from +/-60 deg tilts has no
   information where ``|k_z| > tan(60) * |k_y|``; that shows up as a power
   deficit in the wedge region of the 3D FFT. If the wedge ratio is ~1, the
   upstream isoNet/cryoCARE restoration already filled it and simulating a
   missing wedge during training buys little.
2. **Spectral match** — radial power spectra of different tomograms differ with
   defocus/ice thickness/denoiser strength; a large spread is the case for
   Fourier amplitude matching (FAM).

    python tools/spectrum.py --manifest manifest.example.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.io import read_volume  # noqa: E402
from vesicle_shell.manifest import load_manifest  # noqa: E402


def _blocks(shape, size: int, count: int):
    nz, ny, nx = shape
    rng = np.random.default_rng(1234)
    out = []
    for _ in range(count):
        z = int(rng.integers(0, max(1, nz - size)))
        y = int(rng.integers(0, max(1, ny - size)))
        x = int(rng.integers(0, max(1, nx - size)))
        out.append((z, y, x))
    return out


def analyse(path: Path, block: int = 128, count: int = 3, wedge_deg: float = 35.0) -> dict:
    volume = read_volume(path, mmap=True)
    shape = volume.shape
    freqs = np.fft.fftfreq(block)
    kz = freqs[:, None, None]
    ky = freqs[None, :, None]
    kx = freqs[None, None, :]
    radius = np.sqrt(kx**2 + ky**2 + kz**2)

    # Wedge around the z axis: missing where |kz| > tan(angle) * |ky|.
    tan_angle = np.tan(np.deg2rad(wedge_deg))
    wedge = np.abs(kz) > tan_angle * np.abs(ky)
    band = (radius > 0.08) & (radius < 0.35)  # avoid DC and Nyquist noise
    wedge_region = wedge & band
    rest_region = (~wedge) & band

    wedge_ratios = []
    radial_profiles = []
    for z0, y0, x0 in _blocks(shape, block, count):
        patch = np.asarray(
            volume[z0 : z0 + block, y0 : y0 + block, x0 : x0 + block], dtype=np.float32
        )
        patch = patch - patch.mean()
        power = np.abs(np.fft.fftn(patch)) ** 2
        wedge_ratios.append(
            float(power[wedge_region].mean() / max(power[rest_region].mean(), 1e-12))
        )
        bins = np.linspace(0, 0.5, 33)
        index = np.digitize(radius.ravel(), bins)
        profile = np.array(
            [power.ravel()[index == i].mean() if np.any(index == i) else np.nan for i in range(1, 33)]
        )
        radial_profiles.append(profile)

    profile = np.nanmean(np.array(radial_profiles), axis=0)
    return {
        "name": path.stem,
        "shape": shape,
        "wedge_ratio": float(np.mean(wedge_ratios)),
        "radial": profile,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--wedge-deg", type=float, default=35.0)
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    rows = []
    profiles = {}
    for entry in manifest.tomograms:
        result = analyse(entry.image, args.block, args.count, args.wedge_deg)
        rows.append((result["name"], result["shape"], result["wedge_ratio"]))
        profiles[result["name"]] = result["radial"]
        print(f"{result['name']:16s} {result['shape']} wedge_ratio={result['wedge_ratio']:.3f}")

    matrix = np.array(list(profiles.values()))
    log_profiles = np.log10(matrix + 1e-12)
    spread = float(np.mean(np.std(log_profiles, axis=0)))
    median_ratio = float(np.median([r[2] for r in rows]))

    print()
    print(f"wedge ratio (median over volumes): {median_ratio:.3f}  "
          f"(≈1 means the wedge is already filled)")
    print(f"mean std of log10 radial power across volumes: {spread:.2f} decades")

    verdict = []
    if median_ratio > 0.6:
        verdict.append(
            "missing-wedge augmentation: LOW priority (the wedge is filled upstream)"
        )
    else:
        verdict.append(
            "missing-wedge augmentation: worth testing (wedge still visible in the FFT)"
        )
    if spread > 0.5:
        verdict.append("fourier amplitude matching: likely useful (spectra differ across volumes)")
    else:
        verdict.append("fourier amplitude matching: LOW priority (spectra already consistent)")
    for line in verdict:
        print("- " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
