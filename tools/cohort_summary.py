"""Aggregate the per-volume exports into one cohort table.

    python tools/cohort_summary.py --exports exports --out reports/cohort.md

Reads every ``exports/*/instances.csv`` (one row per vesicle) and reports, per
tomogram, how many bodies were found, their size spread, and the volume budget they
account for. This is the table a biologist reads, not a per-voxel metric.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exports", type=Path, default=Path("exports"))
    parser.add_argument("--pattern", default="*_bodies/instances.csv",
                        help="which export directories count as vesicles; membrane-patch "
                             "exports look identical on disk and would inflate the count")
    parser.add_argument("--voxel-size", default="8.28,8.28,8.28")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    voxel = float(np.prod([float(v) for v in args.voxel_size.split(",")]))
    voxel_um3 = voxel / 1e12
    rows = []
    for path in sorted(args.exports.glob(args.pattern)):
        objects = load_csv(path)
        if not objects:
            continue
        radii_nm = np.array([float(o["equivalent_radius_voxels"]) for o in objects]) * 8.28 / 10
        volumes = np.array([int(o["voxels"]) for o in objects]) * voxel_um3
        rows.append(
            {
                "volume": path.parent.name,
                "count": len(objects),
                "diameter_median_nm": 2 * float(np.median(radii_nm)),
                "diameter_p10_nm": 2 * float(np.percentile(radii_nm, 10)),
                "diameter_p90_nm": 2 * float(np.percentile(radii_nm, 90)),
                "total_volume_um3": float(volumes.sum()),
                "median_volume_um3": float(np.median(volumes)),
            }
        )

    rows.sort(key=lambda r: r["count"], reverse=True)
    lines = [
        "| export | vesicles | median diameter (nm) | p10-p90 (nm) | total volume (um^3) | median volume (um^3) |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['volume']} | {row['count']} | {row['diameter_median_nm']:.1f} | "
            f"{row['diameter_p10_nm']:.1f}-{row['diameter_p90_nm']:.1f} | "
            f"{row['total_volume_um3']:.4f} | {row['median_volume_um3']:.6f} |"
        )
    if rows:
        counts = [r["count"] for r in rows]
        lines += [
            "",
            f"Volumes: {len(rows)}; vesicles per volume: median {int(np.median(counts))}, "
            f"range {min(counts)}-{max(counts)}.",
            "",
            "A 'vesicle' here means a body whose membrane contour closes on individual slices of",
            "the annotation (training data) or of the prediction (new data). Membrane that is drawn",
            "as open arcs cannot be assigned to a vesicle by any post-processing.",
        ]
    report = "# Vesicle cohort\n\n" + "\n".join(lines) + "\n"
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
