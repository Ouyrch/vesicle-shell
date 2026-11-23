"""Batch runner: a jobs.yaml queue with resume.

    python tools/batch.py commands.yaml [--resume] [--only NAME]

Each job is a dict with a ``type``:

    jobs:
      - type: predict
        name: tomo15_pred            # optional, defaults to type+index
        manifest: manifest.yaml
        tomo: tomo15
        checkpoint: checkpoints/seed_2p5d_s7/best.pt
        out_dir: predictions/batch_tomo15
        save_instances: true
      - type: eval
        pred: predictions/batch_tomo15/tomo15_shell.mrc
        manifest: manifest.yaml
        tomo: tomo15
        out: reports/eval_tomo15.md
      - type: export
        label: predictions/batch_tomo15/tomo15_shell.mrc
        out: exports/tomo15
        formats: csv,stl
      - type: bodies                      # membrane shell -> vesicle instances
        shell: predictions/batch_tomo15/tomo15_shell.mrc
        out: predictions/batch_tomo15/tomo15_bodies.mrc
        min_voxels: 1500
      - type: regress                     # every metric vs the frozen baseline
        manifest: manifest.yaml
        tomo: tomo15
        pred: predictions/batch_tomo15/tomo15_shell.mrc
        baseline: reports/regression_baseline.json
        out: reports/regression_tomo15.md
      - type: preview                     # worst slices as PNG, no napari needed
        pred: predictions/batch_tomo15/tomo15_shell.mrc
        gt: <label.tiff>
        prob: predictions/batch_tomo15/tomo15_prob.npy
        out: previews/tomo15

Completed jobs are recorded in ``<jobs>.state.json`` and skipped with --resume, so
a failed run can be continued instead of restarted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _python() -> str:
    return sys.executable


def build_command(job: dict) -> list[str]:
    kind = str(job.get("type", "")).lower()
    if kind == "predict":
        cmd = [
            _python(),
            str(PROJECT_ROOT / "tools" / "predict_one.py"),
            "--manifest", str(job["manifest"]),
            "--tomo", str(job["tomo"]),
            "--out-dir", str(job["out_dir"]),
        ]
        if job.get("checkpoints"):        # seed ensemble: name=path,name=path
            cmd += ["--checkpoints", str(job["checkpoints"])]
        else:
            cmd += ["--checkpoint", str(job["checkpoint"])]
        if job.get("save_prob"):
            cmd.append("--save-prob")
        if job.get("save_instances"):
            cmd.append("--save-instances")
        if job.get("split_touching"):
            cmd.append("--split-touching")
        for key in ("threshold", "tile", "overlap", "min_component_voxels"):
            if key in job:
                cmd += [f"--{key.replace('_', '-')}", str(job[key])]
        return cmd
    if kind == "eval":
        cmd = [
            _python(), "-m", "vesicle_shell", "eval",
            "--pred", str(job["pred"]),
            "--manifest", str(job["manifest"]),
            "--tomo", str(job["tomo"]),
        ]
        for key in ("iou", "min_voxels", "out"):
            if key in job:
                cmd += [f"--{key.replace('_', '-')}", str(job[key])]
        if job.get("split"):
            cmd.append("--split")
        return cmd
    if kind == "export":
        cmd = [
            _python(), "-m", "vesicle_shell", "export",
            "--label", str(job["label"]),
            "--out", str(job["out"]),
            "--formats", str(job.get("formats", "csv")),
        ]
        for key in ("min_voxels", "max_stl", "voxel_size"):
            if key in job:
                cmd += [f"--{key.replace('_', '-')}", str(job[key])]
        return cmd
    if kind == "bodies":
        cmd = [
            _python(), "-m", "vesicle_shell", "bodies",
            "--shell", str(job["shell"]),
            "--out", str(job["out"]),
        ]
        for key in ("min_voxels", "closing_radius", "voxel_size"):
            if key in job:
                cmd += [f"--{key.replace('_', '-')}", str(job[key])]
        return cmd
    if kind == "regress":
        cmd = [
            _python(), str(PROJECT_ROOT / "tools" / "regress.py"),
            "--manifest", str(job["manifest"]),
            "--tomo", str(job["tomo"]),
            "--pred", str(job["pred"]),
        ]
        for key in ("baseline", "out", "min_voxels", "closing_radius"):
            if key in job:
                cmd += [f"--{key.replace('_', '-')}", str(job[key])]
        if job.get("update_baseline"):
            cmd.append("--update-baseline")
        return cmd
    if kind == "preview":
        cmd = [
            _python(), str(PROJECT_ROOT / "tools" / "preview.py"),
            "--pred", str(job["pred"]),
            "--out", str(job["out"]),
        ]
        for key in ("gt", "prob", "n", "scale", "slices"):
            if key in job:            # gt is optional: new data has no annotation
                cmd += [f"--{key.replace('_', '-')}", str(job[key])]
        return cmd
    raise ValueError(f"unknown job type {kind!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", help="run only this job name")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    spec = yaml.safe_load(args.jobs.read_text(encoding="utf-8")) or {}
    jobs = spec.get("jobs") or []
    if not jobs:
        raise SystemExit("no jobs in the file")

    state_path = args.jobs.with_suffix(args.jobs.suffix + ".state.json")
    state = {}
    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    failures = 0
    for index, job in enumerate(jobs):
        name = str(job.get("name") or f"{job.get('type', 'job')}_{index}")
        if args.only and name != args.only:
            continue
        if args.resume and state.get(name) == "done":
            print(f"[skip] {name}")
            continue
        cmd = build_command(job)
        print(f"[run ] {name}: {' '.join(cmd[len(cmd) - min(6, len(cmd)):])}")
        if args.dry_run:
            continue
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        state[name] = "done" if result.returncode == 0 else f"failed:{result.returncode}"
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        if result.returncode != 0:
            failures += 1
            print(f"[fail] {name} (exit {result.returncode}); stopping")
            break

    print(f"batch finished: {failures} failure(s); state in {state_path}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
