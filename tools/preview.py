"""Slice previews: GT vs prediction overlay as PNG (no napari needed).

    python tools/preview.py --prob predictions/qa_tomo11/tomo11_prob.npy \
        --gt E:/.../tomo11-seg32bit_label.tiff --pred predictions/qa_tomo11/tomo11_shell.mrc \
        --out previews/tomo11 --n 6

Red = predicted only, green = GT only, yellow = both, grey = probability.
The worst slices by (FP + FN) are chosen automatically unless --slices is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.io import read_label_volume, read_volume  # noqa: E402


def render_slice(probability: np.ndarray, gt: np.ndarray | None, pred: np.ndarray, scale: int = 1) -> np.ndarray:
    grey = np.clip(probability * 255.0, 0, 255).astype(np.uint8)
    rgb = np.stack([grey, grey, grey], axis=-1)
    if gt is None:
        rgb[pred] = [244, 67, 54]       # prediction only: red on the probability map
    else:
        rgb[gt & pred] = [255, 235, 59]  # both
        rgb[gt & ~pred] = [76, 175, 80]  # missed
        rgb[pred & ~gt] = [244, 67, 54]  # spurious
    if scale > 1:
        step = 1.0 / scale
        ys = (np.arange(0, rgb.shape[0], step)).astype(int)
        xs = (np.arange(0, rgb.shape[1], step)).astype(int)
        rgb = rgb[np.ix_(ys, xs)]
    return rgb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", required=True, help="predicted label volume")
    parser.add_argument("--gt", help="ground-truth label volume (optional: new data has none)")
    parser.add_argument("--prob", help="probability map (.npy); optional, used as background")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n", type=int, default=6, help="how many slices to render")
    parser.add_argument("--slices", help="explicit z indices, comma separated")
    parser.add_argument("--scale", type=int, default=1, help="downsample factor for the PNG")
    args = parser.parse_args(argv)

    pred = read_volume(args.pred, mmap=True)
    gt = read_label_volume(args.gt, mmap=True) if args.gt else None
    prob = np.load(args.prob, mmap_mode="r") if args.prob else None

    nz = pred.shape[0]
    if args.slices:
        indices = [int(v) for v in args.slices.split(",")]
    elif gt is not None:
        error = []
        for z in range(nz):
            p = np.asarray(pred[z]) > 0.5
            g = np.asarray(gt[z]) > 0.5
            error.append(float(np.logical_xor(p, g).sum()))
        indices = list(np.argsort(error)[::-1][: args.n])
    else:
        # No ground truth (new data): show the slices carrying the most membrane.
        load = [float((np.asarray(pred[z]) > 0.5).sum()) for z in range(nz)]
        indices = list(np.argsort(load)[::-1][: args.n])

    args.out.mkdir(parents=True, exist_ok=True)
    for z in indices:
        p = np.asarray(pred[z]) > 0.5
        g = (np.asarray(gt[z]) > 0.5) if gt is not None else None
        if prob is not None:
            background = np.asarray(prob[z], dtype=np.float32)
        elif g is not None:
            background = g.astype(np.float32) * 0.3
        else:
            background = np.zeros(p.shape, dtype=np.float32)
        rgb = render_slice(background, g, p, scale=args.scale)
        path = args.out / f"z{z:04d}.png"
        Image.fromarray(rgb).save(path)
        if g is None:
            print(f"z={z}: predicted voxels={int(p.sum())} -> {path.name}")
        else:
            fp = int((p & ~g).sum())
            fn = int((g & ~p).sum())
            print(f"z={z}: dice_slice={2*np.logical_and(p,g).sum()/max(p.sum()+g.sum(),1):.3f} "
                  f"FP={fp} FN={fn} -> {path.name}")
    print(f"{len(indices)} previews in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
