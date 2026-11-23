"""Seed ensemble: average probabilities of several checkpoints and re-score.

Three seeds of the same recipe already exist (s7 / s13 / s42). Their block Dice
spread is 0.671-0.690, i.e. the noise floor of every experiment is about +-0.02.
Averaging probabilities usually removes part of that variance and, more usefully
for this project, suppresses the isolated high-confidence speckles that produce
most of the false positives.

    python tools/ensemble_eval.py --manifest manifest.yaml --tomo tomo11 \
        --checkpoints s7=checkpoints/seed_2p5d_s7/best.pt,s13=checkpoints/seed_2p5d_s13/best.pt \
        --s42 checkpoints/... --out reports/ensemble_tomo11.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.data import estimate_normalization  # noqa: E402
from vesicle_shell.evaluate import evaluate_volume  # noqa: E402
from vesicle_shell.inference import (  # noqa: E402
    predict_probabilities,
    predict_probabilities_2p5d,
)
from vesicle_shell.io import read_volume, read_volume_header  # noqa: E402
from vesicle_shell.manifest import load_manifest  # noqa: E402
from vesicle_shell.model import build_model  # noqa: E402
from vesicle_shell.postprocess import clean_shell  # noqa: E402


def predict(model_path: Path, normalized: np.ndarray, device: torch.device) -> np.ndarray:
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = build_model(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    thickness = int(checkpoint.get("thickness", 1))
    patch = tuple(checkpoint.get("patch_size_zyx", (64, 128, 128)))
    if thickness > 1:
        probability = predict_probabilities_2p5d(
            model, normalized, thickness=thickness, tile=int(patch[1]),
            overlap=0.5, batch_size=4, device=device, amp=True,
        )
    else:
        probability = predict_probabilities(
            model, normalized, patch_size_zyx=patch, overlap=0.5,
            batch_size=2, device=device, amp=True,
        )
    del model
    torch.cuda.empty_cache()
    return np.asarray(probability, dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--tomo", required=True)
    parser.add_argument("--checkpoints", required=True, help="name=path,name=path")
    parser.add_argument("--thresholds", default="0.45,0.5,0.55")
    parser.add_argument("--min-voxels", type=int, default=1500)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--save-prob", type=Path, help="optional path for the averaged map")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    entry = load_manifest(args.manifest).get(args.tomo)
    volume = read_volume(entry.image, mmap=True)
    mean, scale = estimate_normalization(entry.image, 8, 0.5, 99.5)
    normalized = np.clip(
        (np.asarray(volume, dtype=np.float32) - mean) / scale, -8.0, 8.0
    ).astype(np.float32)
    del volume
    print(f"{args.tomo}: {normalized.shape} normalized", flush=True)

    models = [item.split("=") for item in args.checkpoints.split(",")]
    accumulator = np.zeros(normalized.shape, dtype=np.float32)
    singles: dict[str, np.ndarray] = {}
    for name, path in models:
        started = time.time()
        probability = predict(Path(path), normalized, device)
        singles[name] = probability
        accumulator += probability
        print(f"  {name}: {time.time()-started:.0f}s  mean={float(probability.mean()):.4f}", flush=True)

    ensemble = accumulator / len(models)
    del accumulator

    gt = read_volume(entry.seg, mmap=True)
    thresholds = [float(v) for v in args.thresholds.split(",")]
    rows = []
    for label, probability in [("ensemble", ensemble), *singles.items()]:
        for threshold in thresholds:
            mask = clean_shell(
                probability, threshold=threshold, min_component_voxels=args.min_voxels,
                closing_radius=1,
            )
            result = evaluate_volume(
                mask, gt, voxel_size_zyx=entry.voxel_size_angstrom,
                min_voxels=args.min_voxels, coverage_threshold=0.5,
            )
            row = {
                "model": label,
                "threshold": threshold,
                "dice": result["voxel"]["dice"],
                "recall": result["voxel"]["recall"],
                "precision": result["voxel"]["precision"],
                "surface_dice": result["voxel"].get("surface_dice"),
                "instances": int(result["objects"]["n_pred"]),
                "gt_coverage": result["coverage"]["object_recall_coverage"],
                "fp_per_um3": result["fp_per_um3"],
            }
            rows.append(row)
            print(
                f"{label:9s} thr={threshold:.2f} dice={row['dice']:.3f} "
                f"rec={row['recall']:.3f} prec={row['precision']:.3f} "
                f"inst={row['instances']:5d} cov={row['gt_coverage']:.3f} "
                f"fp={row['fp_per_um3']:.0f}",
                flush=True,
            )

    if args.save_prob:
        args.save_prob.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_prob, ensemble.astype(np.float16))
        print(f"wrote {args.save_prob}", flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"tomo": args.tomo, "rows": rows}, indent=2), encoding="utf-8"
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
