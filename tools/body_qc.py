"""Where is the annotation still open?

The body derivation recovers a vesicle wherever a contour closes on individual
slices. Membrane voxels that belong to no body are exactly the open arcs -- the
places where a stroke is missing. Listing them as clusters (with a centre to jump
to in 3dmod) is the cheap alternative to re-annotating whole vesicles.

Component-level accounting does not work here: the annotated objects are merged
membrane networks (one component can be 2 M voxels and span the whole volume), so
"how many components closed" is not a meaningful fraction. Orphan membrane volume
is.

    python tools/body_qc.py --label <label.tiff> --out reports/body_gaps_tomo11.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.bodies import derive_bodies  # noqa: E402
from vesicle_shell.io import read_label_volume, read_volume_header  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-voxels", type=int, default=1500)
    parser.add_argument("--closing-radius", type=int, default=4)
    parser.add_argument("--min-cluster", type=int, default=2000, help="report orphan clusters at least this big")
    parser.add_argument("--band-reach", type=int, default=10,
                        help="how far a body reaches into the membrane band (half the band thickness)")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args(argv)

    shell = np.asarray(read_label_volume(args.label, mmap=True)) > 0.5
    header = read_volume_header(args.label)
    voxel = header.voxel_size_zyx or (8.28, 8.28, 8.28)

    bodies, stats = derive_bodies(shell, closing_radius=args.closing_radius, min_voxels=args.min_voxels)
    # The band is 9-21 voxels thick, so "attached to a body" only means anything
    # after growing the bodies through the whole band; otherwise the outer half of
    # every annotated membrane counts as uncovered and the number is meaningless.
    reach = ndimage.binary_dilation(bodies > 0, iterations=args.band_reach)
    orphan = shell & ~reach

    total = int(shell.sum())
    orphan_total = int(orphan.sum())
    print(f"bodies: {stats['bodies']}")
    print(f"membrane voxels: {total:,}   within {args.band_reach} voxels of a body: {total - orphan_total:,} "
          f"({(total - orphan_total)/max(total,1):.0%})   outside: {orphan_total:,} "
          f"({orphan_total/max(total,1):.0%})")

    labels, count = ndimage.label(orphan, structure=ndimage.generate_binary_structure(3, 1))
    sizes = np.bincount(labels.ravel())
    boxes = ndimage.find_objects(labels)
    centres = ndimage.center_of_mass(orphan, labels, np.arange(1, count + 1)) if count else []

    rows = []
    for index in range(1, count + 1):
        if sizes[index] < args.min_cluster:
            continue
        box = boxes[index - 1]
        if box is None:
            continue
        c = centres[index - 1]  # already in full-volume coordinates
        rows.append(
            {
                "cluster": index,
                "voxels": int(sizes[index]),
                "volume_um3": round(int(sizes[index]) * float(np.prod(voxel)) / 1e12, 5),
                "cz": int(round(c[0])),
                "cy": int(round(c[1])),
                "cx": int(round(c[2])),
                "z_extent": int(box[0].stop - box[0].start),
            }
        )
    rows.sort(key=lambda row: row["voxels"], reverse=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()) if rows else
            ["cluster", "voxels", "volume_um3", "cz", "cy", "cx", "z_extent"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"orphan clusters >= {args.min_cluster} voxels: {len(rows)}")
    print(f"wrote {args.out}")
    for row in rows[: args.top]:
        print(f"  cluster {row['cluster']:4d}  {row['voxels']:7d} vox  "
              f"z={row['cz']:3d} y={row['cy']:4d} x={row['cx']:4d}  z-extent {row['z_extent']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
