"""Validate a lumen (vesicle body) annotation before using it as instance truth.

    python tools/check_lumen.py --lumen labels/tomo11_lumen.mrc \
        --membrane labels/tomo11-seg32bit_label.tiff --voxel-size 8.28

Checks per object: size, equivalent radius, closure (does it leak to the volume
border), aspect ratio, and overlap with the membrane annotation. Anything that
fails is listed; a clean report means the set can be frozen as instance truth.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.instance_check import check_lumen  # noqa: E402
from vesicle_shell.io import read_label_volume, read_volume_header  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lumen", required=True)
    parser.add_argument("--membrane", help="membrane label, to check overlap")
    parser.add_argument("--voxel-size", default="8.28,8.28,8.28")
    parser.add_argument("--min-voxels", type=int, default=500)
    parser.add_argument("--max-overlap", type=float, default=0.3)
    args = parser.parse_args(argv)

    lumen = read_label_volume(args.lumen, mmap=True)
    header = read_volume_header(args.lumen)
    voxel = header.voxel_size_zyx or tuple(float(v) for v in args.voxel_size.split(","))
    membrane = read_label_volume(args.membrane, mmap=True) > 0.5 if args.membrane else None

    report = check_lumen(
        np.asarray(lumen),
        membrane=membrane,
        voxel_size_zyx=voxel,
        min_voxels=args.min_voxels,
        max_membrane_overlap=args.max_overlap,
    )

    print(report["summary"])
    for row in report["objects"]:
        print(
            f"  {row['label']:3d}  {row['voxels']:8d} vox  r_eq={row['radius_voxels']:5.1f}  "
            f"aspect={row['aspect_ratio']:4.1f}  leaks={row['touches_border']}  "
            f"membrane_overlap={row['membrane_overlap']:.2f}"
        )
    if report["problems"]:
        print("\nproblems:")
        for problem in report["problems"]:
            print(f"  - {problem}")
    else:
        print("\nno problems found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
