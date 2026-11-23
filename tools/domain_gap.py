"""Measure the domain gap between our model and a public dataset.

Our models were trained on isoNet-denoised volumes at 8.28 A. Public tomograms are
usually reconstructed differently, so running one of our models on them zero-shot and
scoring against the annotation that ships with the data answers one question: how far
off is "works on my data" from "works on anyone's data"?

    python tools/domain_gap.py --manifest manifest.yaml --tomo empiar13270-L12 \
        --checkpoints s7=...,s13=...,e1=... --thresholds 0.35,0.45,0.55,0.65

Reports Dice / recall / precision per threshold, plus the median membrane thickness of
prediction and annotation: a systematic thickness ratio is the signature of a
resolution mismatch rather than a model failure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.data import estimate_normalization  # noqa: E402
from vesicle_shell.inference import predict_probabilities_2p5d  # noqa: E402
from vesicle_shell.io import read_label_volume, read_volume, read_volume_header  # noqa: E402
from vesicle_shell.label_qa import _thickness  # noqa: E402
from vesicle_shell.manifest import load_manifest  # noqa: E402
from vesicle_shell.metrics import binary_metrics  # noqa: E402
from vesicle_shell.model import build_model  # noqa: E402
from vesicle_shell.postprocess import clean_shell  # noqa: E402

import torch  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--tomo", required=True)
    parser.add_argument("--checkpoints", default="", help="name=path,...; empty = single default model")
    parser.add_argument("--checkpoint", type=Path, help="single checkpoint (used when --checkpoints is empty)")
    parser.add_argument("--thresholds", default="0.35,0.45,0.55,0.65")
    parser.add_argument("--min-voxels", type=int, default=1500)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-prob", type=Path, default=None)
    parser.add_argument("--invert", action="store_true",
                        help="negate the contrast: cryo-ET membranes are dark in some "
                             "reconstructions and bright in others")
    args = parser.parse_args(argv)

    entry = load_manifest(args.manifest, require_train=False).get(args.tomo)
    header = read_volume_header(entry.image)
    print(f"{entry.id}: {header.shape_zyx} at {entry.voxel_size_angstrom} A")
    volume = read_volume(entry.image, mmap=True)
    mean, scale = estimate_normalization(entry.image, 8, 0.5, 99.5)
    raw = np.asarray(volume, dtype=np.float32)
    if args.invert:
        raw = -raw
        mean, scale = -scale, scale
    normalized = np.clip((raw - mean) / scale, -8.0, 8.0)
    print(f"normalisation: mean {mean:.4f} scale {scale:.4f}")

    if args.checkpoints:
        models = [item.split("=") for item in args.checkpoints.split(",")]
    elif args.checkpoint:
        models = [[args.checkpoint.parent.name, str(args.checkpoint)]]
    else:
        models = [["seed_2p5d_s7", str(PROJECT_ROOT / "checkpoints/seed_2p5d_s7/best.pt")]]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    accumulator = None
    for name, path in models:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = build_model(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        probability = predict_probabilities_2p5d(
            model, normalized, thickness=int(checkpoint.get("thickness", 3)),
            tile=int(checkpoint.get("patch_size_zyx", (1, 256, 256))[1]),
            overlap=0.5, batch_size=4, device=device, amp=True,
        )
        probability = np.asarray(probability, dtype=np.float32)
        accumulator = probability if accumulator is None else accumulator + probability
        print(f"  {name}: mean probability {probability.mean():.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
    probability = accumulator / len(models)
    if args.save_prob:
        args.save_prob.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_prob, probability.astype(np.float16))
        print(f"wrote {args.save_prob}")

    target = np.asarray(read_label_volume(entry.seg, mmap=True)) > 0.5
    target_thickness = _thickness(target, target.size)[0]
    print(f"annotation: foreground {target.mean():.2%}, median thickness {target_thickness:.1f} vox")

    print()
    print(f"{'thr':>5} {'dice':>6} {'recall':>7} {'precision':>10} {'pred fg':>8} "
          f"{'pred thick':>11} {'thick ratio':>12} {'instances':>10}")
    for threshold in [float(t) for t in args.thresholds.split(",")]:
        mask = clean_shell(probability, threshold=threshold,
                           min_component_voxels=args.min_voxels, closing_radius=1)
        mask = mask > 0.5
        metrics = binary_metrics(mask.astype(np.float32), target.astype(np.float32))
        pred_thickness = _thickness(mask, mask.size)[0] or 0.0
        instances = int(len(np.unique(mask)) and 1)
        from scipy import ndimage

        _, instances = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
        print(f"{threshold:5.2f} {metrics['dice']:6.3f} {metrics['recall']:7.3f} "
              f"{metrics['precision']:10.3f} {mask.mean():8.2%} {pred_thickness:11.1f} "
              f"{pred_thickness / max(target_thickness or 1, 1e-6):12.2f} {instances:10d}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
