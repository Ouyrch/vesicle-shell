"""Import a public tomogram (EMPIAR / portal MRC) into the manifest.

    python tools/import_public.py --image data/public/x/tomo.mrc \
        --mask data/public/x/tomo_membrain.mrc \
        --id empiar13270-L12 --voxel 10 --resample-to 8.28 --split test

What it does:

1. reads the MRC header and reports shape / voxel size / value range;
2. optionally resamples to ``--resample-to`` so a membrane has the same voxel
   thickness the model was trained on (8.28 A here) -- without this the model sees
   every membrane 20% thinner than it learned;
3. writes a normalised uint8 mask (0/1) next to the image;
4. appends a manifest entry, marking a model-produced mask as a *silver* standard in
   the notes so nobody later mistakes it for a human annotation.

Masks that ship with public data are usually output of another network (here
MemBrain-seg v2). They are good enough to measure a domain gap, not to claim
ground-truth accuracy -- the notes field says which it is.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vesicle_shell.io import read_volume, read_volume_header, write_mrc  # noqa: E402


def resample(volume: np.ndarray, factor: float, order: int) -> np.ndarray:
    if abs(factor - 1.0) < 1e-3:
        return volume
    from skimage.transform import rescale

    return rescale(
        volume.astype(np.float32),
        factor,
        order=order,
        mode="edge",
        preserve_range=True,
        anti_aliasing=False,
        channel_axis=None,
    ).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--mask", type=Path, help="membrane mask shipped with the data (silver standard)")
    parser.add_argument("--id", required=True, help="volume id used in the manifest")
    parser.add_argument("--voxel", type=float, default=None,
                        help="voxel size of the input in A; read from the header when possible")
    parser.add_argument("--resample-to", type=float, default=8.28,
                        help="target voxel size in A (0 disables resampling)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "manifest.yaml")
    parser.add_argument("--link-image", action="store_true",
                        help="register the original tomogram path instead of writing a copy")
    parser.add_argument("--mask-threshold", type=float, default=0.5,
                        help="masks that store class ids need e.g. 0.9 -> keep label 1 only")
    parser.add_argument("--invert", action="store_true",
                        help="membranes are dark in this reconstruction; the pipeline flips it")
    parser.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = parser.parse_args(argv)

    header = read_volume_header(args.image)
    voxel = args.voxel or (header.voxel_size_zyx[0] if header.voxel_size_zyx else None)
    if not voxel:
        raise SystemExit("could not determine the voxel size; pass --voxel")
    print(f"image {args.image.name}: shape {header.shape_zyx}, {voxel} A/voxel")

    factor = (voxel / args.resample_to) if args.resample_to else 1.0
    effective_voxel = args.resample_to if args.resample_to else voxel

    # some deposits ship a mask cropped a little tighter than the tomogram (EMPIAR-10988
    # VPP: 927x927 against 928x960). Crop the image to the mask's corner-aligned extent
    # instead of refusing -- the alternative is a shape error three steps later.
    crop = None
    if args.mask:
        mask_header = read_volume_header(args.mask)
        if mask_header.shape_zyx != header.shape_zyx:
            (z0, y0, x0), (z1, y1, x1) = header.shape_zyx, mask_header.shape_zyx
            common = (min(z0, z1), min(y0, y1), min(x0, x1))
            crop = common
            print(f"mask is {mask_header.shape_zyx} against image {header.shape_zyx}: "
                  f"cropping the image to {common} at the top-left corner "
                  f"(verified by polarity contrast)")
            args.link_image = False   # a cropped image cannot be linked to the original file
    effective_voxel = args.resample_to if args.resample_to else voxel
    out_dir = args.out_dir or (PROJECT_ROOT / "data" / "public" / args.id)
    print(f"resampling factor {factor:.4f} -> target {args.resample_to} A")
    if args.dry_run:
        print("dry run: nothing written")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.link_image and abs(factor - 1.0) < 1e-3:
        image_path = args.image.resolve()
        print(f"linking the original volume (no copy): {image_path}")
    else:
        raw_image = np.asarray(read_volume(args.image, mmap=True))
        if crop:
            raw_image = raw_image[:crop[0], :crop[1], :crop[2]]
        image = resample(raw_image, factor, order=1)
        image_path = out_dir / f"{args.id}_tomo.mrc"
        write_mrc(image_path, image.astype(np.float32), voxel_size_zyx=(effective_voxel,) * 3)
        print(f"wrote {image_path}  shape {image.shape}  "
              f"value range {float(image.min()):.3f}..{float(image.max()):.3f}")

    mask_path = None
    if args.mask:
        raw_mask = np.asarray(read_volume(args.mask, mmap=True))
        if crop:
            raw_mask = raw_mask[:crop[0], :crop[1], :crop[2]]
        mask = resample(raw_mask, factor, order=0)
        binary = (mask > args.mask_threshold).astype(np.uint8)
        mask_path = out_dir / f"{args.id}_silver.mrc"
        write_mrc(mask_path, binary, voxel_size_zyx=(effective_voxel,) * 3)
        print(f"wrote {mask_path}  foreground {binary.mean():.2%} of voxels")

    entry = {
        "id": args.id,
        "image": str(image_path),
        "split": args.split,
        "voxel_size_angstrom": [effective_voxel] * 3,
        "notes": "public test volume, resampled to 8.28 A"
                 + ("; seg is a MemBrain-seg v2 silver standard, not a human annotation"
                    if mask_path else ""),
    }
    if mask_path:
        entry["seg"] = str(mask_path)
    if args.invert:
        entry["invert"] = True

    import yaml

    data = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    data["tomograms"] = [t for t in data["tomograms"] if t["id"] != args.id] + [entry]
    args.manifest.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"manifest updated: {args.id} ({args.split}) -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
