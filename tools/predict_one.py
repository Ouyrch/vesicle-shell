"""Predict one tomogram from a checkpoint (QA / eval driver).

    python tools/predict_one.py --checkpoint checkpoints/seed_2p5d_s7/best.pt \
        --manifest manifest.yaml --tomo tomo11 --out-dir predictions/qa_tomo11 \
        --save-prob --save-instances

Writes ``<name>_shell.mrc`` (binary), optionally ``<name>_prob.npy`` (float16) and
``<name>_instances.mrc`` (uint16 instance ids).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.data import estimate_normalization  # noqa: E402
from vesicle_shell.inference import (  # noqa: E402
    predict_probabilities,
    predict_probabilities_2p5d,
)
from vesicle_shell.instances import label_instances  # noqa: E402
from vesicle_shell.io import (  # noqa: E402
    read_volume,
    read_volume_header,
    write_label_mrc,
    write_mrc,
)
from vesicle_shell.manifest import load_manifest  # noqa: E402
from vesicle_shell.model import build_model  # noqa: E402
from vesicle_shell.postprocess import clean_shell  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="single checkpoint (weights one model)")
    parser.add_argument(
        "--checkpoints",
        help="comma separated name=path list; probabilities are averaged (seed ensemble)",
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--tomo", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-component-voxels", type=int, default=16)
    parser.add_argument("--closing-radius", type=int, default=1)
    parser.add_argument("--tile", type=int, help="override the 2.5D tile / patch XY")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--save-prob", action="store_true")
    parser.add_argument("--tta", action="store_true",
                        help="average predictions over x/y flips (4 passes per model; "
                             "costs 4x inference, historically worth 1-2 points of Dice)")
    parser.add_argument("--prob-dtype", default="float32", choices=["float16", "float32"],
                        help="float16 halves the file but rounds values near the threshold; "
                             "A/B sweeps on a saved map then disagree slightly with the shell")
    parser.add_argument("--save-instances", action="store_true")
    parser.add_argument("--split-touching", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    )
    if not args.checkpoint and not args.checkpoints:
        raise SystemExit("give --checkpoint or --checkpoints")

    model_specs = []
    if args.checkpoints:
        for item in args.checkpoints.split(","):
            name, _, path = item.partition("=")
            model_specs.append((name or Path(path).stem, Path(path or name)))
    if args.checkpoint:
        model_specs.append((args.checkpoint.parent.name, args.checkpoint))

    manifest = load_manifest(args.manifest, require_train=False)
    entry = manifest.get(args.tomo)
    header = read_volume_header(entry.image)
    volume = read_volume(entry.image, mmap=True)
    mean, scale = estimate_normalization(entry.image, 8, 0.5, 99.5)
    raw = np.asarray(volume, dtype=np.float32)
    if getattr(entry, "invert", False):
        raw = -raw
        mean = -mean
        print("  polarity inverted (manifest: invert: true)")
    normalized = np.clip((raw - mean) / scale, -8.0, 8.0).astype(np.float32)

    started = time.time()
    accumulator = None
    for name, path in model_specs:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = build_model(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        thickness = int(checkpoint.get("thickness", 1))
        patch = tuple(checkpoint.get("patch_size_zyx", (64, 128, 128)))
        def run(volume_in: np.ndarray) -> np.ndarray:
            if thickness > 1:
                tile = args.tile or int(patch[1])
                out = predict_probabilities_2p5d(
                    model, volume_in, thickness=thickness, tile=tile,
                    overlap=args.overlap, batch_size=4, device=device, amp=True,
                )
            else:
                out = predict_probabilities(
                    model, volume_in, patch_size_zyx=patch, overlap=args.overlap,
                    batch_size=2, device=device, amp=True,
                )
            return np.asarray(out, dtype=np.float32)

        if args.tta:
            # Vesicles are round: flipping x/y should not change the answer, so the
            # average cancels part of the tiling and noise error. Four passes.
            probability = run(normalized)
            for axes in ((2,), (1,), (1, 2)):
                flipped = np.flip(normalized, axis=axes)
                probability += np.flip(run(np.ascontiguousarray(flipped)), axis=axes)
                del flipped
            probability /= 4.0
            print(f"  {name}: TTA averaged over 4 flips")
        else:
            probability = run(normalized)
        accumulator = probability if accumulator is None else accumulator + probability
        print(f"  {name}: mean probability {float(probability.mean()):.4f}")
        del model
        torch.cuda.empty_cache()
    probability = accumulator / len(model_specs)
    if len(model_specs) > 1:
        print(f"  averaged {len(model_specs)} models")
    elapsed = time.time() - started
    mvox = probability.size / 1e6
    print(
        f"{args.tomo}: inference {elapsed:.1f}s for {mvox:.0f} Mvox "
        f"({elapsed / mvox:.2f} s/Mvox)"
    )

    shell = clean_shell(
        probability,
        threshold=args.threshold,
        min_component_voxels=args.min_component_voxels,
        closing_radius=args.closing_radius,
    )
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    shell_path = out_dir / f"{entry.id}_shell.mrc"
    write_mrc(shell_path, shell, voxel_size_zyx=entry.voxel_size_angstrom)
    print(f"wrote {shell_path}")

    if args.save_prob:
        prob_path = out_dir / f"{entry.id}_prob.npy"
        np.save(prob_path, probability.astype(getattr(np, args.prob_dtype)))
        print(f"wrote {prob_path} ({prob_path.stat().st_size / 1e9:.2f} GB)")

    if args.save_instances:
        labels = label_instances(
            shell > 0.5,
            min_voxels=args.min_component_voxels,
            split=args.split_touching,
            probability=probability,
        )
        instance_path = out_dir / f"{entry.id}_instances.mrc"
        write_label_mrc(instance_path, labels, voxel_size_zyx=entry.voxel_size_angstrom)
        print(f"wrote {instance_path} ({int(labels.max())} instances)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
