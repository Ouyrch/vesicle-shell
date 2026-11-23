"""Leave-one-out cross-validation over every tomogram.

One held-out volume answers "how good is the model"; seven answer "how good is the
model, and how much does the answer depend on which volume you held out". Each fold
retrains the 2.5D recipe from scratch on the other six, predicts the held-out volume,
and scores it with the same functions as ``tools/regress.py``.

    python tools/loo_cv.py --base configs/e1_2p5d.yaml --out reports/loo_cv.md
    python tools/loo_cv.py --base configs/e1_2p5d.yaml --fold tomo11 --epochs 1   # smoke

Runtime: about 25 min per fold at 60 epochs (14 min training, 6 min inference, 2 min
scoring), so roughly three hours for all seven.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))


def python_exe() -> str:
    return sys.executable


def build_fold(base_config: Path, manifest_path: Path, holdout: str, workdir: Path,
               epochs: int | None) -> Path:
    config = yaml.safe_load(base_config.read_text(encoding="utf-8"))
    config["data"]["manifest"] = str(manifest_path)
    config["training"]["checkpoint_dir"] = str(workdir / "ckpt")
    if epochs is not None:
        config["training"]["epochs"] = epochs
        config["training"]["warmup_epochs"] = min(2, epochs)
        config["validation"]["interval"] = max(1, epochs)
    config["predict"]["checkpoint"] = str(workdir / "ckpt" / "best.pt")
    config["predict"]["patch_size_zyx"] = config["training"]["patch_size_zyx"]
    path = workdir / "config.yaml"
    workdir.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def build_fold_manifest(manifest: dict, holdout: str, path: Path) -> Path:
    fold = dict(manifest)
    tomograms = []
    for entry in manifest["tomograms"]:
        entry = dict(entry)
        entry["split"] = "val" if entry["id"] == holdout else "train"
        tomograms.append(entry)
    fold["tomograms"] = tomograms
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(fold, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def run(cmd: list[str], log: Path) -> int:
    with log.open("a", encoding="utf-8") as handle:
        handle.write("\n$ " + " ".join(cmd) + "\n")
        handle.flush()
        return subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=handle, stderr=subprocess.STDOUT).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=Path("configs/e1_2p5d.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("manifest.example.yaml"))
    parser.add_argument("--fold", help="run a single holdout id (smoke tests)")
    parser.add_argument("--epochs", type=int, help="override epochs (smoke tests)")
    parser.add_argument("--out", type=Path, default=Path("reports/loo_cv.md"))
    parser.add_argument("--skip-train", action="store_true", help="reuse existing checkpoints")
    args = parser.parse_args(argv)

    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    ids = [entry["id"] for entry in manifest["tomograms"]]
    if args.fold:
        if args.fold not in ids:
            raise SystemExit(f"{args.fold} not in {args.manifest}")
        ids = [args.fold]

    results = []
    for holdout in ids:
        workdir = PROJECT_ROOT / "runs" / "loo" / holdout
        log = workdir / "run.log"
        workdir.mkdir(parents=True, exist_ok=True)
        log.write_text("", encoding="utf-8")
        started = time.time()

        fold_manifest = build_fold_manifest(manifest, holdout, workdir / "manifest.yaml")
        config = build_fold(args.base, fold_manifest, holdout, workdir, args.epochs)

        if not args.skip_train:
            code = run([python_exe(), "-m", "vesicle_shell", "train",
                        "--config", str(config)], log)
            print(f"[{holdout}] train exit {code} ({time.time()-started:.0f}s)", flush=True)
            if code != 0:
                results.append({"volume": holdout, "status": f"train failed {code}"})
                continue

        predict_dir = workdir / "pred"
        code = run([python_exe(), str(PROJECT_ROOT / "tools" / "predict_one.py"),
                    "--checkpoint", str(workdir / "ckpt" / "best.pt"),
                    "--manifest", str(fold_manifest), "--tomo", holdout,
                    "--out-dir", str(predict_dir), "--threshold", "0.45",
                    "--min-component-voxels", "1500"], log)
        if code != 0:
            results.append({"volume": holdout, "status": f"predict failed {code}"})
            continue

        # Score in a separate process: the scoring path loads the GT and caches bodies.
        metrics_path = workdir / "metrics.json"
        code = run([python_exe(), str(PROJECT_ROOT / "tools" / "regress.py"),
                    "--manifest", str(fold_manifest), "--tomo", holdout,
                    "--pred", str(predict_dir / f"{holdout}_shell.mrc"),
                    "--baseline", str(workdir / "no_baseline.json"),
                    "--out", str(workdir / "regression.md")], log)
        if code != 0:
            results.append({"volume": holdout, "status": f"score failed {code}"})
            continue

        report = (workdir / "regression.md").read_text(encoding="utf-8")
        row = {"volume": holdout, "status": "ok", "seconds": round(time.time() - started)}
        for line in report.splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 3 and cells[0] in ("voxel", "bodies", "instance @0.5"):
                row[f"{cells[0]}:{cells[1]}"] = cells[2]
        metrics_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
        results.append(row)
        print(f"[{holdout}] {row.get('voxel:Dice')} dice, {row.get('instance @0.5:F1')} instF1 "
              f"({row['seconds']}s)", flush=True)

    def numeric(row: dict, key: str) -> float | None:
        value = row.get(key)
        try:
            return float(str(value).split()[0])
        except (TypeError, ValueError):
            return None

    ok = [r for r in results if r.get("status") == "ok"]
    lines = ["# Leave-one-out cross-validation", "",
             f"Base config: `{args.base}`. Every fold retrains from scratch on the other "
             f"{len(manifest['tomograms']) - 1} volumes.", "",
             "| held out | Dice | recall | precision | bodies (GT/pred) | instance F1 | volume bias |",
             "|---|---|---|---|---|---|---|"]
    for row in results:
        if row.get("status") != "ok":
            lines.append(f"| {row['volume']} | {row['status']} | | | | | |")
            continue
        lines.append(
            f"| {row['volume']} | {row.get('voxel:Dice')} | {row.get('voxel:recall')} | "
            f"{row.get('voxel:precision')} | {row.get('bodies:GT / predicted')} | "
            f"{row.get('instance @0.5:F1')} | {row.get('instance @0.5:volume bias')} |"
        )
    dices = [d for d in (numeric(r, "voxel:Dice") for r in ok) if d is not None]
    if dices:
        mean = sum(dices) / len(dices)
        spread = (sum((d - mean) ** 2 for d in dices) / max(len(dices) - 1, 1)) ** 0.5
        lines += ["", f"**Held-out Dice: {mean:.3f} +- {spread:.3f}** (n={len(dices)}, "
                      f"range {min(dices):.3f}-{max(dices):.3f})"]
    report = "\n".join(lines) + "\n"
    print()
    print(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    (args.out.with_suffix(".json")).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
