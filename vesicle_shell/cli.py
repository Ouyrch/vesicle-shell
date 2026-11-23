from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import load_config, resolve_path
from .data import audit_dataset, discover_pairs
from .imod import rasterize_model, read_imod_model
from .io import read_mrc, read_mrc_header, write_mrc
from .label_qa import label_qa, render_markdown
from .evaluate import (
    evaluate_files,
    evaluate_instance_volumes,
    render_instance_report,
    render_report,
)
from .export import instances_to_csv, label_to_stl
from .instances import instance_table, label_instances
from .bodies import derive_bodies
from .manifest import check_preprocess, load_manifest, to_pairs
from .modelcard import write_model_card
from .predict import predict
from .train import train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cryo-ET vesicle membrane shell segmentation"
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        default="configs/vesicle_shell.yaml",
        help="Path to the YAML configuration file",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "audit",
        parents=[common],
        help="Validate and summarize the dataset",
    )
    subparsers.add_parser(
        "train",
        parents=[common],
        help="Train a membrane shell model",
    )
    subparsers.add_parser(
        "predict",
        parents=[common],
        help="Run shell inference on MRC or TIFF volumes",
    )
    mod_parser = subparsers.add_parser(
        "mod2label",
        help="Rasterize an IMOD .mod model into a uint8 label MRC",
    )
    mod_parser.add_argument("--mod", required=True, help="path to the .mod file")
    mod_parser.add_argument(
        "--ref",
        required=False,
        help="reference MRC whose shape/voxel size define the output grid",
    )
    mod_parser.add_argument(
        "--shape",
        help="explicit z,y,x shape when --ref is not given, e.g. 224,1947,2044",
    )
    mod_parser.add_argument(
        "--materials",
        required=True,
        help='object->material mapping, e.g. "membrane:1,capsid:2" or "1:1,2:2"',
    )
    mod_parser.add_argument(
        "--index-base", default="auto", choices=["auto", "0", "1"],
        help="object numbering in --materials (default: auto-detect)",
    )
    mod_parser.add_argument("--stroke-radius", type=int, default=1,
                            help="in-plane radius (voxels) for open contours")
    mod_parser.add_argument("--point-radius", type=int, default=2,
                            help="radius (voxels) for scattered points")
    mod_parser.add_argument("--out", required=True, help="output .mrc path")
    bodies_parser = subparsers.add_parser(
        "bodies",
        help="Derive vesicle bodies (instances) from a membrane shell by per-slice filling",
    )
    bodies_parser.add_argument("--shell", required=True, help="membrane label volume (MRC or TIFF)")
    bodies_parser.add_argument("--out", required=True, help="output instance label .mrc")
    bodies_parser.add_argument("--closing-radius", type=int, default=4)
    bodies_parser.add_argument("--min-voxels", type=int, default=1500)
    bodies_parser.add_argument("--voxel-size", default="8.28,8.28,8.28")
    card_parser = subparsers.add_parser(
        "modelcard",
        help="Write model_card.json next to a checkpoint (weights hash, geometry, preprocess)",
    )
    card_parser.add_argument("--checkpoint", required=True)
    card_parser.add_argument("--out")
    card_parser.add_argument("--notes", default="")
    export_parser = subparsers.add_parser(
        "export",
        help="Export instance CSV and per-object STL surfaces from a label volume",
    )
    export_parser.add_argument("--label", required=True)
    export_parser.add_argument("--out", required=True, help="output directory")
    export_parser.add_argument("--formats", default="csv", help="csv,stl")
    export_parser.add_argument("--min-voxels", type=int, default=1500)
    export_parser.add_argument("--max-stl", type=int, default=5, help="STL for the N largest objects")
    export_parser.add_argument(
        "--voxel-size", default="8.28,8.28,8.28", help="fallback voxel size in Angstrom"
    )
    eval_parser = subparsers.add_parser(
        "eval",
        help="Score a predicted label volume: voxel + per-object metrics + FP density",
    )
    eval_parser.add_argument("--pred", help="predicted label volume")
    eval_parser.add_argument(
        "--instances", action="store_true",
        help="compare instance ids instead of voxels (needs --pred-instances and --gt-instances)",
    )
    eval_parser.add_argument("--pred-instances", help="predicted instance-id volume")
    eval_parser.add_argument("--gt-instances", help="lumen / instance-id ground truth")
    eval_parser.add_argument("--gt", help="ground-truth label volume (else from --manifest)")
    eval_parser.add_argument("--manifest", help="manifest used to find the GT for --tomo")
    eval_parser.add_argument("--tomo", help="tomogram id in the manifest")
    eval_parser.add_argument("--iou", type=float, default=0.5, help="object IoU threshold")
    eval_parser.add_argument("--min-voxels", type=int, default=16)
    eval_parser.add_argument("--voxel-size", default="8.28,8.28,8.28")
    eval_parser.add_argument("--split", action="store_true", help="watershed-split touching objects")
    eval_parser.add_argument("--out", help="write a markdown report here")
    qa_parser = subparsers.add_parser(
        "labelqa",
        help="Report foreground, components and shell thickness of a label volume",
    )
    qa_parser.add_argument("--label", required=True, help="label .mrc path")
    qa_parser.add_argument("--thickness", help="expected thickness range in voxels, e.g. 3,6")
    qa_parser.add_argument("--out", help="write a markdown report here")
    subparsers.add_parser(
        "manifest",
        help="Validate a manifest.yaml and print the resolved splits",
    ).add_argument("--manifest", default="manifest.yaml")
    return parser


def _audit(config: dict) -> None:
    data_config = config["data"]
    pairs = discover_pairs(
        resolve_path(data_config["image_dir"], config),
        resolve_path(data_config["label_dir"], config),
        label_suffix=data_config.get("label_suffix", "-seg32bit"),
    )
    reports = audit_dataset(
        pairs,
        sample_stride=int(data_config.get("audit_stride", 4)),
    )
    print(json.dumps(reports, indent=2))

    output = data_config.get("audit_output")
    if output:
        output_path = resolve_path(output, config)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(f"Audit written to {output_path}")


def _parse_materials(text: str) -> dict[int | str, int]:
    mapping: dict[int | str, int] = {}
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        key, _, value = chunk.partition(":")
        key = key.strip()
        mapping[int(key) if key.isdigit() else key] = int(value.strip())
    if not mapping:
        raise SystemExit("--materials must not be empty")
    return mapping


def _mod2label(args) -> None:
    model = read_imod_model(args.mod)
    print(model.summary())
    if args.ref:
        header = read_mrc_header(args.ref)
        shape = header.shape_zyx
        voxel_size = header.voxel_size_zyx
    elif args.shape:
        shape = tuple(int(v) for v in args.shape.split(","))  # type: ignore[assignment]
        if len(shape) != 3:
            raise SystemExit("--shape must be z,y,x")
        voxel_size = None
    else:
        raise SystemExit("give either --ref <image.mrc> or --shape z,y,x")

    if model.zmax and model.shape_xyz[2] and abs(model.shape_xyz[2] - shape[0]) > 1:
        print(
            f"warning: model z extent {model.shape_xyz[2]} != volume z {shape[0]}; "
            "the .mod was probably drawn on a different grid"
        )

    result = rasterize_model(
        model,
        shape,
        _parse_materials(args.materials),
        index_base=args.index_base,
        stroke_radius=args.stroke_radius,
        point_radius=args.point_radius,
    )
    write_mrc(args.out, result.volume.astype(np.float32), voxel_size_zyx=voxel_size)
    print(result.summary())
    print(f"label written to {args.out}")


def _labelqa(args) -> None:
    volume = read_mrc(args.label, mmap=True)
    header = read_mrc_header(args.label)
    if args.thickness:
        lo, hi = (float(v) for v in args.thickness.split(","))
        thickness_range = (lo, hi)
    else:
        thickness_range = None
    report = label_qa(
        np.asarray(volume),
        voxel_size_zyx=header.voxel_size_zyx or (1.0, 1.0, 1.0),
        thickness_range=thickness_range,
    )
    markdown = render_markdown(report, Path(args.label).name)
    print(markdown)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(markdown + "\n", encoding="utf-8")
        print(f"report written to {args.out}")


def _manifest(args) -> None:
    # Inspection must work on an inference-only manifest, which lists test volumes
    # and nothing else; the train/val requirements are enforced when training.
    try:
        manifest = load_manifest(args.manifest, require_train=False)
    except (FileNotFoundError, ValueError) as error:
        # the common case is a fresh template whose placeholder files do not exist yet,
        # so say what to do instead of printing a traceback
        print(f"manifest check failed: {error}")
        print("  -> edit the paths in the manifest, or point --manifest at your own file")
        raise SystemExit(1)
    splits = manifest.split_ids()
    print(f"preprocess_id: {manifest.preprocess_id}")
    print(f"tomograms: {len(manifest.tomograms)}")
    for split, ids in splits.items():
        print(f"  {split}: {ids}")
    if "train" not in splits:
        print("  (no train split: fine for inference, not for training)")
    if manifest.label_thickness_voxels:
        print(f"expected shell thickness: {manifest.label_thickness_voxels} voxels")
    for warning in manifest.warnings:
        print(f"  ! {warning}")
    check_preprocess(manifest, manifest.preprocess_id)


def _export(args) -> None:
    volume = np.asarray(read_mrc(args.label, mmap=True))
    header = read_mrc_header(args.label)
    voxel = header.voxel_size_zyx or tuple(float(v) for v in args.voxel_size.split(","))
    labels = label_instances(volume > 0.5, min_voxels=args.min_voxels)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    formats = {f.strip().lower() for f in args.formats.split(",") if f.strip()}

    if "csv" in formats:
        table = instance_table(labels, voxel_size_zyx=voxel, min_voxels=args.min_voxels)
        csv_path = instances_to_csv(table, out / "instances.csv")
        print(f"{len(table)} instances -> {csv_path}")
    else:
        table = instance_table(labels, voxel_size_zyx=voxel, min_voxels=args.min_voxels)

    if "stl" in formats:
        largest = sorted(table, key=lambda row: row.voxels, reverse=True)[: args.max_stl]
        for row in largest:
            stl_path = label_to_stl(
                labels, out / f"instance_{row.label:04d}.stl", row.label, voxel_size_zyx=voxel
            )
            print(f"instance {row.label} ({row.voxels} voxels) -> {stl_path.name}")


def _eval(args) -> None:
    if args.instances:
        if not args.pred_instances or not args.gt_instances:
            raise SystemExit("--instances needs --pred-instances and --gt-instances")
        pred = read_mrc(args.pred_instances, mmap=True)
        gt = read_mrc(args.gt_instances, mmap=True)
        header = read_mrc_header(args.gt_instances)
        voxel = header.voxel_size_zyx or tuple(float(v) for v in args.voxel_size.split(","))
        result = evaluate_instance_volumes(
            np.asarray(pred),
            np.asarray(gt),
            voxel_size_zyx=voxel,
            iou_threshold=args.iou,
            min_voxels=args.min_voxels,
        )
        report = render_instance_report(
            result, f"{Path(args.pred_instances).name} vs {Path(args.gt_instances).name}"
        )
        print(report)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(report + chr(10), encoding="utf-8")
            print(f"report written to {args.out}")
        return

    gt_path = args.gt
    if gt_path is None:
        if not args.manifest or not args.tomo:
            raise SystemExit("give --gt, or --manifest with --tomo")
        manifest = load_manifest(args.manifest)
        entry = manifest.get(args.tomo)
        if entry.seg is None:
            raise SystemExit(f"tomogram {args.tomo} has no seg in the manifest")
        gt_path = str(entry.seg)
        voxel_size = entry.voxel_size_angstrom
    else:
        voxel_size = None
    result = evaluate_files(
        args.pred,
        gt_path,
        iou_threshold=args.iou,
        min_voxels=args.min_voxels,
        split_instances=args.split,
        voxel_size_zyx=voxel_size,
    )
    report = render_report(result, f"{Path(args.pred).name} vs {Path(gt_path).name}")
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report + chr(10), encoding="utf-8")
        print(f"report written to {args.out}")


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "eval":
        _eval(args)
        return
    if args.command == "export":
        _export(args)
        return
    if args.command == "bodies":
        shell = read_mrc(args.shell, mmap=True)
        bodies, stats = derive_bodies(
            np.asarray(shell) > 0.5,
            closing_radius=args.closing_radius,
            min_voxels=args.min_voxels,
        )
        voxel = tuple(float(v) for v in args.voxel_size.split(","))
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_mrc(out, bodies.astype(np.int16), voxel_size_zyx=voxel)
        print(f"{stats['bodies']} bodies from {stats['total_interior_voxels']/1e6:.2f} M interior voxels "
              f"({stats['dropped']} specks dropped)")
        print(f"wrote {out}")
        return
    if args.command == "modelcard":
        path = write_model_card(args.checkpoint, args.out, notes=args.notes)
        print(f"model card written to {path}")
        return
    if args.command == "mod2label":
        _mod2label(args)
        return
    if args.command == "labelqa":
        _labelqa(args)
        return
    if args.command == "manifest":
        _manifest(args)
        return

    config = load_config(Path(args.config))
    if args.command == "audit":
        _audit(config)
    elif args.command == "train":
        checkpoint = train(config)
        print(f"Best checkpoint: {checkpoint}")
    elif args.command == "predict":
        outputs = predict(config)
        print(f"Generated {len(outputs)} shell volumes")


if __name__ == "__main__":
    main()
