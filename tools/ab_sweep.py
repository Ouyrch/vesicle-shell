"""A/B several post-processing settings with the same yardstick.

Threshold and ensemble size are cheap to compare *if* the probability maps are kept:
rebuilding the label volume from a saved map takes seconds, so the only real cost is
the scoring pass (about 2 min per configuration).

    python tools/ab_sweep.py --manifest manifest.example.yaml --tomo tomo11 \
        --config "ens3@0.45=predictions/ens3_tomo11/tomo11_prob.npy:0.45" \
        --config "ens3@0.50=predictions/ens3_tomo11/tomo11_prob.npy:0.50" \
        --config "ens2@0.45=predictions/qa_tomo11/tomo11_prob_ens2.npy:0.45" \
        --out reports/ab_threshold.md

Every row is produced by the same functions as ``tools/regress.py``, so the numbers
are comparable across rows and with the frozen baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from regress import score  # noqa: E402
from vesicle_shell.io import read_label_volume  # noqa: E402
from vesicle_shell.manifest import load_manifest  # noqa: E402
from vesicle_shell.postprocess import clean_shell  # noqa: E402


def parse_config(text: str) -> tuple[str, Path, float]:
    name, _, rest = text.partition("=")
    path, _, threshold = rest.rpartition(":")
    if not name or not path or not threshold:
        raise ValueError(f"expected NAME=PROB:THRESHOLD, got {text!r}")
    return name, Path(path), float(threshold)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--tomo", required=True)
    parser.add_argument("--config", action="append", required=True,
                        help="NAME=probability.npy:THRESHOLD (repeatable)")
    parser.add_argument("--min-voxels", type=int, default=1500)
    parser.add_argument("--closing-radius", type=int, default=1,
                        help="in-plane closing when turning the probability into a shell")
    parser.add_argument("--body-closing-radius", type=int, default=4,
                        help="closing used when deriving bodies; must match the baseline")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    entry = load_manifest(args.manifest, require_train=False).get(args.tomo)
    gt = np.asarray(read_label_volume(entry.seg, mmap=True))
    rows = []

    for text in args.config:
        name, prob_path, threshold = parse_config(text)
        started = time.time()
        probability = np.load(prob_path, mmap_mode="r")
        shell = clean_shell(
            np.asarray(probability, dtype=np.float32),
            threshold=threshold,
            min_component_voxels=args.min_voxels,
            closing_radius=args.closing_radius,
        )
        metrics = score(
            shell, gt, entry.voxel_size_angstrom, args.min_voxels,
            args.body_closing_radius,   # not args.closing_radius: that one builds the shell
            gt_path=Path(entry.seg), surface=False,
        )
        metrics = {k: v for k, v in metrics.items()}
        metrics["name"] = name
        metrics["threshold"] = threshold
        metrics["seconds"] = round(time.time() - started)
        rows.append(metrics)
        print(f"[done] {name}: dice {metrics['dice']:.3f}  "
              f"instF1@0.5 {metrics['instance_f1_0.5']:.3f}  "
              f"bias {metrics['volume_bias_0.5']:.3f}  ({metrics['seconds']}s)", flush=True)
        del shell, probability

    header = [
        "| config | thr | Dice | recall | precision | bodies | TP/FP/FN | inst P | inst R | "
        "inst F1 | vol bias | FP/um3 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines = list(header)
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['threshold']:.2f} | {row['dice']:.3f} | {row['recall']:.3f} | "
            f"{row['precision']:.3f} | {row['gt_bodies']}/{row['pred_bodies']} | "
            f"{row['instance_tp_0.5']}/{row['instance_fp_0.5']}/{row['instance_fn_0.5']} | "
            f"{row['instance_precision_0.5']:.3f} | {row['instance_recall_0.5']:.3f} | "
            f"{row['instance_f1_0.5']:.3f} | {row['volume_bias_0.5']:.3f} | "
            f"{row['fp_per_um3_patch']:.0f} |"
        )
    report = f"# A/B: {args.tomo}\n\n" + "\n".join(lines) + "\n"
    print()
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
