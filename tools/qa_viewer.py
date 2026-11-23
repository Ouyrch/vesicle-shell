"""Minimal read-only napari QA viewer for one tomogram.

Runs in the lightweight ``tomoseg-viewer`` environment (napari + mrcfile +
tifffile, no torch), so the training environment stays untouched:

    C:/Users/oy763/.conda/envs/tomoseg-viewer/python.exe tools/qa_viewer.py \
        --image E:/my_segmentation_tool/train_data/images/tomo11-seg32bit_tomo.tiff \
        --gt    E:/my_segmentation_tool/train_data/labels/tomo11-seg32bit_label.tiff \
        --pred  predictions/qa_tomo11/tomo11_shell.mrc \
        --prob  predictions/qa_tomo11/tomo11_prob.npy

Layers: image (grey), GT (green), prediction (red), probability (magma).
Nothing can be edited — this is for looking, not for labelling.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MRC_SUFFIXES = {".mrc", ".rec", ".st"}
TIFF_SUFFIXES = {".tif", ".tiff"}


def read_volume(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in MRC_SUFFIXES:
        import mrcfile

        with mrcfile.mmap(path, mode="r", permissive=True) as handle:
            return np.asarray(handle.data)
    if suffix in TIFF_SUFFIXES:
        import tifffile

        data = tifffile.imread(path)
        return data if data.ndim == 3 else data[None]
    if suffix == ".npy":
        return np.load(path, mmap_mode="r")
    raise ValueError(f"unsupported volume: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--gt", type=Path, help="ground-truth membrane label")
    parser.add_argument("--pred", type=Path, help="predicted membrane label")
    parser.add_argument("--prob", type=Path, help="probability map (.npy)")
    parser.add_argument("--voxel-size", default="8.28,8.28,8.28")
    parser.add_argument("--show", action="store_true", help="open the window (otherwise just build layers)")
    args = parser.parse_args(argv)

    import napari

    scale = tuple(float(v) for v in args.voxel_size.split(","))
    viewer = napari.Viewer(show=args.show, title=f"QA {args.image.name}")

    image = read_volume(args.image)
    low, high = np.percentile(np.asarray(image[::8, ::8, ::8], dtype=np.float32), [1, 99.5])
    viewer.add_image(
        image,
        name="image",
        colormap="grey",
        contrast_limits=[float(low), float(high)],
        scale=scale,
    )

    if args.prob and args.prob.exists():
        viewer.add_image(
            read_volume(args.prob), name="probability", colormap="magma",
            blending="additive", opacity=0.5, scale=scale, contrast_limits=[0, 1],
        )
    if args.gt and args.gt.exists():
        viewer.add_labels(read_volume(args.gt).astype(np.uint8), name="GT",
                          opacity=0.4, scale=scale)
    if args.pred and args.pred.exists():
        viewer.add_labels((read_volume(args.pred) > 0.5).astype(np.uint8), name="prediction",
                          opacity=0.4, scale=scale)

    if image.ndim == 3:
        viewer.dims.current_step = (image.shape[0] // 2, 0, 0)
    print(f"layers: {[layer.name for layer in viewer.layers]}")
    print(f"volume: {image.shape}, scale {scale} A")

    if args.show:
        napari.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
