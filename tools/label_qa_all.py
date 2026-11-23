"""Run label QA over every label of a dataset folder and write one report.

    python tools/label_qa_all.py --data-root E:/train-data --thickness 3,6 \
        --out reports/label_qa_existing.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.io import read_label_volume, read_volume_header  # noqa: E402
from vesicle_shell.label_qa import label_qa, render_markdown  # noqa: E402
from vesicle_shell.manifest import load_manifest  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="manifest.yaml (seg paths + voxel size)")
    parser.add_argument("--label-dir", type=Path, help="folder of label volumes")
    parser.add_argument("--pattern", default="*-seg32bit_label.tiff")
    parser.add_argument("--thickness", help="expected thickness range, e.g. 3,6")
    parser.add_argument(
        "--voxel-size",
        default="8.28,8.28,8.28",
        help="fallback voxel size (Å) used when the label MRC header has none",
    )
    parser.add_argument("--out", type=Path, default=Path("reports/label_qa_existing.md"))
    parser.add_argument("--max-edt-voxels", type=float, default=250_000_000)
    args = parser.parse_args(argv)

    thickness_range = None
    if args.thickness:
        lo, hi = (float(v) for v in args.thickness.split(","))
        thickness_range = (lo, hi)

    label_dir = args.label_dir
    jobs: list[tuple[str, Path, tuple[float, float, float]]] = []
    fallback_voxel = tuple(float(v) for v in args.voxel_size.split(","))
    if args.manifest:
        manifest = load_manifest(args.manifest)
        jobs = [
            (entry.id, entry.seg, entry.voxel_size_angstrom)
            for entry in manifest.tomograms
            if entry.seg is not None
        ]
        if thickness_range is None and manifest.label_thickness_voxels:
            thickness_range = tuple(manifest.label_thickness_voxels)
    elif label_dir:
        jobs = [
            (path.name, path, fallback_voxel)
            for path in sorted(label_dir.glob(args.pattern))
        ]
    else:
        raise SystemExit("give --manifest or --label-dir")
    if not jobs:
        raise SystemExit(f"no labels matched {args.pattern}")

    sections: list[str] = [
        "# Label QA",
        "",
        "Voxel size: taken from each header, else from the manifest / "
        f"`--voxel-size {args.voxel_size}`.",
        "",
    ]
    rows: list[tuple[str, ...]] = []
    for name, path, voxel_size in jobs:
        header = read_volume_header(path)
        volume = np.asarray(read_label_volume(path, mmap=True))
        report = label_qa(
            volume,
            voxel_size_zyx=header.voxel_size_zyx or voxel_size,
            thickness_range=thickness_range,
            max_edt_voxels=int(args.max_edt_voxels),
        )
        sections.append(render_markdown(report, name))
        sections.append("")
        thickness = report.thickness_median_voxels
        rows.append(
            (
                name,
                f"{report.foreground_fraction:.4f}",
                f"{thickness:.1f}" if thickness else "n/a",
                f"{report.thickness_max_voxels:.1f}"
                if report.thickness_max_voxels
                else "n/a",
                f"{report.solidity_ratio:.2f}" if report.solidity_ratio else "n/a",
                f"{report.empty_slice_fraction:.2f}",
                str(sum(report.material_components.values())),
            )
        )
        print(
            f"{name}: fg={report.foreground_fraction:.4f} "
            f"thickness={thickness} max={report.thickness_max_voxels} "
            f"solidity={report.solidity_ratio} "
            f"stride={report.thickness_eval_stride} warnings={len(report.warnings)}",
            flush=True,
        )

    summary = [
        "## Summary",
        "",
        "| label | foreground | median thickness (voxels) | max thickness | thickness/diameter | empty slices | components |",
        "|---|---|---|---|---|---|---|",
    ]
    summary.extend("| " + " | ".join(row) + " |" for row in rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(summary + [""] + sections), encoding="utf-8")
    print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
