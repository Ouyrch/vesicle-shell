"""Build a distributable zip of the tool (code + docs + configs, optionally weights).

    python tools/make_package.py                 # code only (~2 MB)
    python tools/make_package.py --with-weights  # + the 3-seed ensemble (~210 MB)

The archive is laid out so that unpacking it anywhere gives a working folder:
install.ps1, run_gui.bat, app/, vesicle_shell/, tools/, configs/, docs/, tests/.

Never included: data/, predictions/, exports/, runs/, cache/, reports/ (they are
machine-specific and, in the case of data/, tens of gigabytes).
"""

from __future__ import annotations

import argparse
import fnmatch
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE = [
    "app", "vesicle_shell", "tools", "configs", "docs", "tests",
    "README.md", "README_vesicle_shell.md", "LICENSE", "CHANGELOG.md", "START_HERE.txt",
    "pyproject.toml", "requirements.txt", ".gitignore",
    "manifest.template.yaml", "manifest.example.yaml",
    "install.ps1", "run_gui.bat", "run_gui.vbs",
]

WEIGHTS = [
    "checkpoints/seed_2p5d_s7/best.pt",
    "checkpoints/seed_2p5d_s13/best.pt",
    "checkpoints/e1_2p5d_t3/best.pt",
]

SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".vscode", ".git"}
SKIP_FILES = ["*.pyc", "*.pyo", "server.log", "*.lnk", "thumbs.db", "*.part*"]
SKIP_NAMES = {"server.log"}


def wanted(path: Path) -> bool:
    if any(part in SKIP_DIRS for part in path.parts):
        return False
    if path.name in SKIP_NAMES:
        return False
    return not any(fnmatch.fnmatch(path.name.lower(), pattern) for pattern in SKIP_FILES)


def collect(with_weights: bool) -> list[Path]:
    files: list[Path] = []
    for entry in INCLUDE:
        target = ROOT / entry
        if not target.exists():
            print(f"  (missing, skipped) {entry}")
            continue
        if target.is_file():
            files.append(target)
            continue
        for path in sorted(target.rglob("*")):
            if path.is_file() and wanted(path):
                files.append(path)
    if with_weights:
        for entry in WEIGHTS:
            path = ROOT / entry
            if path.exists():
                files.append(path)
            else:
                print(f"  (weights missing, skipped) {entry}")
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-weights", action="store_true", help="include the 3-seed ensemble")
    parser.add_argument("--version", default="2.0.0")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()

    files = collect(args.with_weights)
    if not files:
        print("nothing to package")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "-with-weights" if args.with_weights else ""
    archive = args.out_dir / f"vesicle-shell-{args.version}{suffix}.zip"
    total = 0
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in files:
            arcname = Path("vesicle-shell") / path.relative_to(ROOT)
            bundle.write(path, arcname.as_posix())
            total += path.stat().st_size

    size_mb = archive.stat().st_size / 1e6
    print(f"{archive}  {len(files)} files, {total/1e6:.1f} MB raw -> {size_mb:.1f} MB zipped")
    print("unpack anywhere, then:  powershell -ExecutionPolicy Bypass -File install.ps1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
