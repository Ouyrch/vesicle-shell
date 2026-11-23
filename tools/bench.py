"""Deterministic block benchmark for membrane/shell checkpoints.

One benchmark, every model, identical voxels. Blocks are chosen from the ground
truth (deterministic per volume and block count), predictions come from each
checkpoint's own deployed configuration (normalization, threshold, patch size),
and all blocks are pooled into a single confusion matrix so the number is not a
mean of per-patch ratios.

Usage
-----
    python tools/bench.py \
        --volume tomo11:7 --volume tomo15:6 \
        --model v2=checkpoints/vesicle_shell_v2/best.pt \
        --model v1=checkpoints/vesicle_shell/best.pt \
        --out reports/bench_v1_vs_v2.md

    # tool1 state dict (different architecture, its own threshold and z-score)
    python tools/bench.py --volume tomo11:7 \
        --model "tool1=tool1_reference/checkpoints/my_model_3d.h5#kind=tool1#thr=0.25#patch=32x320x320"

Model spec: ``label=path[#kind=tool1|tool2][#thr=0.5][#patch=64x128x128]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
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
from vesicle_shell.blocks import select_dense_blocks  # noqa: E402
from vesicle_shell.io import read_volume  # noqa: E402
from vesicle_shell.manifest import load_manifest  # noqa: E402
from vesicle_shell.metrics import shell_metrics, surface_counts  # noqa: E402
from vesicle_shell.model import build_model  # noqa: E402

MARGIN_DEFAULT = 8
BLOCK_DEFAULT = (64, 320, 320)


@dataclass
class ModelSpec:
    label: str
    path: Path
    kind: str = "auto"
    threshold: float = 0.5
    patch: tuple[int, int, int] = (64, 128, 128)
    thickness: int = 1
    explicit: tuple[str, ...] = ()


@dataclass
class Pooled:
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    surface_matched: float = 0.0
    surface_total: float = 0.0
    blocks: int = 0
    per_block: list[dict] = field(default_factory=list)

    def metrics(self) -> dict[str, float]:
        eps = 1e-9
        dice = (2 * self.tp + eps) / (2 * self.tp + self.fp + self.fn + eps)
        iou = (self.tp + eps) / (self.tp + self.fp + self.fn + eps)
        precision = (self.tp + eps) / (self.tp + self.fp + eps)
        recall = (self.tp + eps) / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        surface = (
            self.surface_matched / self.surface_total if self.surface_total > 0 else 0.0
        )
        return {
            "dice": float(dice),
            "iou": float(iou),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "surface_dice": float(surface),
            "blocks": self.blocks,
        }


def parse_model_spec(text: str) -> ModelSpec:
    options: dict[str, str] = {}
    if "#" in text:
        text, _, fragment = text.partition("#")
        for part in fragment.split("#"):
            if not part:
                continue
            key, _, value = part.partition("=")
            options[key.strip()] = value.strip()
    label, sep, path = text.partition("=")
    if not sep or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError(
            f"model spec must look like label=path[#thr=0.5], got {text!r}"
        )
    kind = options.get("kind", "auto").lower()
    if kind == "auto":
        kind = "tool2" if path.lower().endswith(".pt") else "tool1"
    # Default patch size per architecture: the tool2 3D U-Net is trained on
    # 64x128x128, tool1's on 32x320x320. Using the wrong one silently changes
    # every number in the table.
    patch = (64, 128, 128) if kind == "tool2" else (32, 320, 320)
    if "patch" in options:
        patch = tuple(int(v) for v in options["patch"].lower().split("x"))  # type: ignore
        if len(patch) != 3:
            raise argparse.ArgumentTypeError("patch must look like 64x128x128")
    return ModelSpec(
        label=label.strip(),
        path=Path(path.strip()).expanduser(),
        kind=kind,
        threshold=float(options.get("thr", 0.25 if kind == "tool1" else 0.5)),
        patch=patch,  # type: ignore[arg-type]
        explicit=tuple(options.keys()),
    )


def parse_volume_spec(text: str) -> tuple[str, int]:
    name, _, count = text.partition(":")
    return name.strip(), int(count) if count else 6


def load_model(spec: ModelSpec, device: torch.device, tool1_root: Path):
    if not spec.path.exists():
        raise FileNotFoundError(f"checkpoint not found: {spec.path}")
    if spec.kind == "tool2":
        checkpoint = torch.load(spec.path, map_location=device, weights_only=False)
        model_config = checkpoint.get("model_config", {}) or {}
        spec.thickness = int(
            checkpoint.get(
                "thickness",
                1
                if str(model_config.get("arch", "unet3d")).lower() in ("unet3d", "3d")
                else int(model_config.get("in_channels", 1)),
            )
        )
        checkpoint_patch = checkpoint.get("patch_size_zyx")
        if checkpoint_patch and "patch" not in spec.explicit:
            spec.patch = tuple(int(v) for v in checkpoint_patch)
        model = build_model(model_config).to(device)
        model.load_state_dict(checkpoint["model_state"])
    elif spec.kind == "tool1":
        if str(tool1_root) not in sys.path:
            sys.path.insert(0, str(tool1_root))
        from src.model3d import get_network3d  # noqa: PLC0415

        model = get_network3d().to(device)
        model.load_state_dict(torch.load(spec.path, map_location=device, weights_only=True))
    else:
        raise ValueError(f"unknown model kind {spec.kind!r}")
    model.eval()
    return model


def _tool1_sliding(model, volume, patch, device):
    pz, py, px = patch

    def triangular(n: int) -> np.ndarray:
        ramp = np.arange(1, n + 1, dtype=np.float64)
        return np.minimum(ramp, n + 1 - ramp) / (n // 2 + 1)

    padded = np.pad(
        volume, ((pz // 2,) * 2, (py // 2,) * 2, (px // 2,) * 2), mode="edge"
    )
    weights = (
        triangular(pz)[:, None, None]
        * triangular(py)[None, :, None]
        * triangular(px)[None, None, :]
    )
    output = np.zeros(padded.shape)
    weight_sum = np.zeros(padded.shape)
    with torch.no_grad():
        for z0 in range(0, padded.shape[0] - pz + 1, pz // 2):
            for y0 in range(0, padded.shape[1] - py + 1, py // 2):
                for x0 in range(0, padded.shape[2] - px + 1, px // 2):
                    patch_data = padded[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px]
                    inputs = (
                        torch.from_numpy(patch_data)
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .float()
                        .to(device)
                    )
                    with torch.autocast("cuda", enabled=device.type == "cuda"):
                        logits = model(inputs)
                    probability = (
                        torch.softmax(logits.float(), dim=1)[0, 1].cpu().numpy()
                    )
                    output[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px] += probability * weights
                    weight_sum[z0 : z0 + pz, y0 : y0 + py, x0 : x0 + px] += weights
    result = output / np.maximum(weight_sum, 1e-12)
    return result[
        pz // 2 : pz // 2 + volume.shape[0],
        py // 2 : py // 2 + volume.shape[1],
        px // 2 : px // 2 + volume.shape[2],
    ]


def run(
    data_root: Path,
    volumes: list[tuple[str, int]],
    specs: list[ModelSpec],
    block: tuple[int, int, int] = BLOCK_DEFAULT,
    margin: int = MARGIN_DEFAULT,
    device: str = "auto",
    tool1_root: Path = Path("tool1_reference"),
    verbose: bool = True,
    manifest: Path | None = None,
) -> dict:
    if device == "auto":
        device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_obj = torch.device(device)

    models = {spec.label: load_model(spec, device_obj, tool1_root) for spec in specs}
    pooled: dict[str, dict[str, Pooled]] = {}

    manifest_obj = load_manifest(manifest) if manifest is not None else None
    for volume_name, count in volumes:
        if manifest_obj is not None:
            entry = manifest_obj.get(volume_name)
            image_path, label_path = entry.image, entry.seg
            if label_path is None:
                raise FileNotFoundError(f"{volume_name}: manifest entry has no seg")
        else:
            image_path = data_root / "images" / f"{volume_name}.mrc"
            label_path = data_root / "labels" / f"{volume_name}-seg32bit.mrc"
        if not image_path.exists() or not label_path.exists():
            raise FileNotFoundError(f"missing {image_path} or {label_path}")
        image = read_volume(image_path, mmap=True)
        label = read_volume(label_path, mmap=True)

        # tool2 style normalization (per-file percentile centering, clipped)
        mean2, scale2 = estimate_normalization(image_path, 8, 0.5, 99.5)
        # tool1 style normalization (percentile clip then z-score)
        subsample = np.asarray(image[::4, ::4, ::4], dtype=np.float32)
        lo, hi = np.percentile(subsample, [0.5, 99.5])
        clipped = np.clip(subsample, lo, hi)
        mean1, std1 = float(clipped.mean()), float(clipped.std())

        pooled[volume_name] = {spec.label: Pooled() for spec in specs}
        regions = select_dense_blocks(label, count, block)
        if verbose:
            print(f"[{volume_name}] {len(regions)} blocks: {regions}", flush=True)

        for z0, y0, x0 in regions:
            raw = np.asarray(
                image[z0 : z0 + block[0], y0 : y0 + block[1], x0 : x0 + block[2]],
                dtype=np.float32,
            )
            target = (
                np.asarray(
                    label[z0 : z0 + block[0], y0 : y0 + block[1], x0 : x0 + block[2]]
                )
                > 0.5
            )
            if target.mean() < 0.005:
                continue
            normalized_t2 = np.clip((raw - mean2) / scale2, -8, 8).astype(np.float32)
            normalized_t1 = ((np.clip(raw, lo, hi) - mean1) / max(std1, 1e-6)).astype(
                np.float32
            )

            for spec in specs:
                model = models[spec.label]
                if spec.kind == "tool1":
                    probability = _tool1_sliding(model, normalized_t1, spec.patch, device_obj)
                elif spec.thickness > 1:
                    probability = predict_probabilities_2p5d(
                        model,
                        normalized_t2,
                        thickness=spec.thickness,
                        tile=int(spec.patch[1]),
                        overlap=0.5,
                        batch_size=4,
                        device=device_obj,
                        amp=True,
                    )
                else:
                    probability = predict_probabilities(
                        model,
                        normalized_t2,
                        spec.patch,
                        overlap=0.5,
                        batch_size=2,
                        device=device_obj,
                        amp=True,
                    )
                prediction = probability > spec.threshold
                inner_pred = prediction[
                    margin:-margin, margin:-margin, margin:-margin
                ]
                inner_gt = target[margin:-margin, margin:-margin, margin:-margin]

                metrics = shell_metrics(
                    inner_pred.astype(np.float32), inner_gt.astype(np.float32)
                )
                matched, total = surface_counts(
                    inner_pred.astype(np.float32), inner_gt.astype(np.float32)
                )
                bucket = pooled[volume_name][spec.label]
                bucket.tp += float(np.count_nonzero(inner_pred & inner_gt))
                bucket.fp += float(np.count_nonzero(inner_pred & ~inner_gt))
                bucket.fn += float(np.count_nonzero(~inner_pred & inner_gt))
                bucket.surface_matched += matched
                bucket.surface_total += total
                bucket.blocks += 1
                bucket.per_block.append(
                    {"region": [int(z0), int(y0), int(x0)], **{k: round(float(v), 4) for k, v in metrics.items()}}
                )
                if verbose:
                    print(
                        f"  {volume_name} {spec.label} @{(z0, y0, x0)} "
                        f"dice={metrics['dice']:.3f} surface={metrics['surface_dice']:.3f}",
                        flush=True,
                    )

    summary = {
        volume: {label: pool.metrics() for label, pool in by_model.items()}
        for volume, by_model in pooled.items()
    }
    return {
        "volumes": [v for v, _ in volumes],
        "block": list(block),
        "margin": margin,
        "models": [
            {
                "label": spec.label,
                "path": str(spec.path),
                "kind": spec.kind,
                "threshold": spec.threshold,
                "patch": list(spec.patch),
            }
            for spec in specs
        ],
        "summary": summary,
        "per_block": {
            volume: {label: pool.per_block for label, pool in by_model.items()}
            for volume, by_model in pooled.items()
        },
    }


def render_markdown(result: dict) -> str:
    lines = [
        "# Block benchmark",
        "",
        f"blocks of {'x'.join(str(v) for v in result['block'])}, "
        f"interior margin {result['margin']} voxels, pooled counts per volume",
        "",
    ]
    specs = {m["label"]: m for m in result["models"]}
    for volume, by_model in result["summary"].items():
        lines.append(f"## {volume}")
        lines.append("")
        lines.append("| model | Dice | Recall | Precision | Surface Dice | blocks | threshold |")
        lines.append("|---|---|---|---|---|---|---|")
        for label, metrics in by_model.items():
            lines.append(
                f"| {label} | {metrics['dice']:.3f} | {metrics['recall']:.3f} | "
                f"{metrics['precision']:.3f} | {metrics['surface_dice']:.3f} | "
                f"{metrics['blocks']} | {specs[label]['threshold']} |"
            )
        lines.append("")
    lines.extend(
        [
            "> Dice/Surface Dice are pooled over all blocks of the volume (not a mean of ratios).",
            "> A volume used for training yields an upper bound, not a result; read the",
            "> held-out volume to judge generalization.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="folder containing images/<name>.mrc and labels/<name>-seg32bit.mrc",
    )
    parser.add_argument("--volume", action="append", type=parse_volume_spec, required=True,
                        help="name:block_count, e.g. tomo11:7")
    parser.add_argument("--model", action="append", type=parse_model_spec, required=True)
    parser.add_argument("--block", default="64x320x320")
    parser.add_argument("--margin", type=int, default=MARGIN_DEFAULT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tool1-root", type=Path, default=Path("tool1_reference"))
    parser.add_argument(
        "--manifest",
        type=Path,
        help="resolve volume image/label paths from a manifest instead of data-root",
    )
    parser.add_argument("--out", type=Path, help="write a markdown report here")
    parser.add_argument("--json", type=Path, help="write raw results here")
    args = parser.parse_args(argv)

    block = tuple(int(v) for v in args.block.lower().split("x"))
    if len(block) != 3:
        parser.error("--block must look like 64x320x320")

    result = run(
        data_root=args.data_root,
        volumes=args.volume,
        specs=args.model,
        block=block,  # type: ignore[arg-type]
        margin=args.margin,
        device=args.device,
        tool1_root=args.tool1_root,
        manifest=args.manifest,
    )
    markdown = render_markdown(result)
    print()
    print(markdown)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
        print(f"report written to {args.out}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"raw results written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
