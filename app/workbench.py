"""Workbench server: an Amira-style local UI for this segmentation tool.

    python app/workbench.py 8765 --open-browser

Endpoints (all JSON unless noted):

  GET  /                          the workbench UI
  GET  /simple                    the earlier, minimal UI
  GET  /api/volumes               datasets from manifest.yaml
  GET  /api/models                trained checkpoints with their history
  GET  /api/predictions           prediction runs on disk
  GET  /api/slice?volume=&z=&layers=   PNG of one slice (image / gt / pred / prob)
  PUT  /api/upload/<name>         raw body -> data/uploads/<name>, returns the path
  POST /api/dataset               register a dataset (id, image, seg, voxel, split)
  POST /api/train                 start a training run
  POST /api/predict               run inference with one model or an ensemble
  POST /api/score                 score a prediction against its annotation
  POST /api/napari                open a prediction in the napari environment
  GET  /api/job/<id>              status, log tail, parsed progress
  POST /api/shutdown              stop the server (no console window exists)

Everything the UI does maps to the same scripts the CLI uses, so the numbers shown
here are the numbers in reports/.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
# The server is started as app/workbench.py, so the repo root is not on sys.path;
# without this every import of vesicle_shell inside a request handler fails.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vesicle_shell.screen import detect_polarity, voxel_note  # noqa: E402  (after sys.path)
PYTHON = sys.executable
# napari lives in its own environment on the dev machine; on another machine the
# user points VESICLE_NAPARI_PYTHON at theirs, or we fall back to this interpreter
NAPARI_PYTHON = Path(os.environ.get("VESICLE_NAPARI_PYTHON") or sys.executable)
WORK_MANIFEST = ROOT / "manifest.yaml"   # replaced in main() when --manifest is given
UPLOADS = ROOT / "data" / "uploads"
DEFAULT_ENSEMBLE = (
    "s7=checkpoints/seed_2p5d_s7/best.pt,"
    "s13=checkpoints/seed_2p5d_s13/best.pt,"
    "e1=checkpoints/e1_2p5d_t3/best.pt"
)

JOBS: dict[str, dict] = {}
JOB_LOCK = threading.Lock()
ACTIVE: str | None = None
SLICE_CACHE: dict[str, object] = {}


def napari_available() -> bool:
    """The interpreter existing is not enough -- it has to import napari."""
    if not NAPARI_PYTHON.exists():
        return False
    try:
        result = subprocess.run([str(NAPARI_PYTHON), "-c", "import napari"],
                                capture_output=True, timeout=25)
        return result.returncode == 0
    except Exception:
        return False


# --------------------------------------------------------------------------- data
EMPTY_MANIFEST = """# Written on first launch. Add volumes with 文件 -> 导入数据, or edit by hand.
preprocess_id: my-preprocess-v1
label_thickness_voxels: [9, 22]
tomograms: []
"""


def ensure_manifest() -> Path:
    # a fresh install starts empty on purpose: copying the example would show seven
    # volumes whose files do not exist, and the first thing a user tries would fail
    if not WORK_MANIFEST.exists():
        WORK_MANIFEST.write_text(EMPTY_MANIFEST, encoding="utf-8")
    return WORK_MANIFEST


def read_manifest() -> dict:
    return yaml.safe_load(ensure_manifest().read_text(encoding="utf-8"))


def write_manifest(data: dict) -> None:
    ensure_manifest().write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def volumes() -> list[dict]:
    rows = []
    for entry in read_manifest().get("tomograms", []):
        seg = entry.get("seg")
        rows.append(
            {
                "id": entry["id"],
                "split": entry.get("split", "train"),
                "image": str(entry.get("image", "")),
                "seg": str(seg) if seg else None,
                "voxel": entry.get("voxel_size_angstrom", [8.28, 8.28, 8.28]),
            }
        )
    return rows


def volume_entry(tomo: str) -> dict:
    for entry in volumes():
        if entry["id"] == tomo:
            return entry
    raise KeyError(f"unknown volume {tomo!r}")


def predictions_on_disk() -> list[dict]:
    rows = []
    for shell in sorted(ROOT.glob("predictions/*/*_shell.mrc")):
        tomo = shell.name[: -len("_shell.mrc")]
        prob = shell.parent / f"{tomo}_prob.npy"
        bodies = shell.parent / f"{tomo}_bodies.mrc"
        rows.append(
            {
                "name": shell.parent.name,
                "volume": tomo,
                "shell": str(shell.relative_to(ROOT)),
                "has_prob": prob.exists(),
                "has_bodies": bodies.exists(),
                "mtime": int(shell.stat().st_mtime),
            }
        )
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    return rows


def models_on_disk() -> list[dict]:
    rows = []
    for checkpoint in sorted(ROOT.glob("checkpoints/*/best.pt")):
        directory = checkpoint.parent
        record = {
            "name": directory.name,
            "path": str(checkpoint.relative_to(ROOT)),
            "size_mb": round(checkpoint.stat().st_size / 1e6, 1),
            "mtime": int(checkpoint.stat().st_mtime),
            "arch": None,
            "best_epoch": None,
            "val_dice": None,
            "val_surface": None,
            "epochs": 0,
            "history": [],
            "target_type": None,
        }
        history_path = directory / "history.json"
        if history_path.exists():
            try:
                history = json.loads(history_path.read_text(encoding="utf-8"))
                record["epochs"] = len(history)
                record["history"] = [
                    {
                        "epoch": row.get("epoch"),
                        "dice": row.get("dice"),
                        "surface_dice": row.get("surface_dice"),
                        "loss": row.get("train_loss"),
                    }
                    for row in history
                ]
                best = max(history, key=lambda r: r.get("surface_dice") or 0)
                record["best_epoch"] = best.get("epoch")
                record["val_dice"] = best.get("dice")
                record["val_surface"] = best.get("surface_dice")
            except Exception:
                pass
        run_meta = ROOT / "runs" / "ui" / directory.name / "meta.json"
        if run_meta.exists():
            try:
                record["target_type"] = json.loads(run_meta.read_text(encoding="utf-8")).get("target_type")
            except Exception:
                pass
        card = directory / "model_card.json"
        if card.exists():
            try:
                data = json.loads(card.read_text(encoding="utf-8"))
                record["arch"] = (data.get("architecture") or {}).get("arch")
            except Exception:
                pass
        rows.append(record)
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    return rows


# ------------------------------------------------------------------------- slicing
def slice_reader(path: Path):
    """Return (read_slice, shape) for a volume, cached between requests."""
    key = str(path)
    if key in SLICE_CACHE:
        return SLICE_CACHE[key]

    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        import tifffile

        handle = tifffile.TiffFile(str(path))

        def read(z: int):
            return handle.pages[z].asarray()

        def shape():
            return (len(handle.pages),) + handle.pages[0].shape

        reader = (read, shape)
    else:
        from vesicle_shell.io import read_volume

        volume = read_volume(str(path), mmap=True)

        def read(z: int):
            return volume[z]

        def shape():
            return volume.shape

        reader = (read, shape)

    SLICE_CACHE[key] = reader
    return reader


def latest_prediction(volume_id: str) -> Path | None:
    candidates = sorted(
        ROOT.glob(f"predictions/*/{volume_id}_shell.mrc"),
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    return candidates[0] if candidates else None


def full_mask(path: Path) -> "np.ndarray":
    """Whole volume as bool, cached. 891 Mvox bool is ~0.9 GB, fine to keep."""
    import numpy as np

    key = "full:" + str(path)
    if key in SLICE_CACHE:
        return SLICE_CACHE[key]
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        import tifffile

        volume = np.asarray(tifffile.imread(str(path)) > 0.5)
    else:
        from vesicle_shell.io import read_volume

        volume = np.asarray(read_volume(str(path), mmap=True)) > 0.5
    SLICE_CACHE[key] = volume
    if len(SLICE_CACHE) > 6:                      # keep memory bounded
        for stale in [k for k in SLICE_CACHE if isinstance(k, str) and k.startswith("full:")][:-3]:
            SLICE_CACHE.pop(stale, None)
    return volume


def surface_geometry(path: Path, max_voxels: int = 120_000_000):
    """Surface voxel coordinates + outward normals, downsampled enough to render fast.

    Cached: the turntable re-renders every few hundred ms, and re-running the
    distance transform each time would make it unusable.
    """
    import numpy as np
    from scipy import ndimage

    key = f"surf:{path}:{max_voxels}"
    if key in SLICE_CACHE:
        return SLICE_CACHE[key]

    mask = full_mask(path)
    step = 1
    while mask.size / (step ** 3) > max_voxels:
        step += 1
    small = mask[::step, ::step, ::step]
    if not small.any():
        SLICE_CACHE[key] = None
        return None

    structure = ndimage.generate_binary_structure(3, 1)
    surface = small & ~ndimage.binary_erosion(small, structure=structure)
    coords = np.argwhere(surface).astype(np.float32)
    distance = ndimage.distance_transform_edt(small).astype(np.float32)
    grad = np.gradient(distance)
    normals = -np.stack([g[surface] for g in grad], axis=1)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(length, 1e-6)

    geometry = {"coords": coords, "normals": normals, "step": step,
                "shape": small.shape}
    SLICE_CACHE[key] = geometry
    return geometry


def render_surface(volume_id: str, az_deg: float, el_deg: float, layer: str,
                   size: int = 760, clip_z: float | None = None) -> bytes:
    """Orthographic shaded surface render (no WebGL, no extra dependency)."""
    from io import BytesIO

    import numpy as np
    from PIL import Image, ImageDraw

    entry = volume_entry(volume_id)
    if layer == "gt":
        if not entry.get("seg"):
            raise ValueError("该体没有标注")
        path = Path(entry["seg"])
    else:
        shell = latest_prediction(volume_id)
        if shell is None:
            raise ValueError("还没有预测结果")
        path = shell

    geometry = surface_geometry(path)
    if geometry is None:
        raise ValueError("该体积里没有前景")

    coords, normals, step = geometry["coords"], geometry["normals"], geometry["step"]
    if clip_z is not None:
        # Z clip plane: keep what is at or below the requested slice, so the slider
        # still does something useful in 3D instead of being disabled.
        keep = coords[:, 0] <= (clip_z / step)
        coords, normals = coords[keep], normals[keep]
        if coords.size == 0:
            raise ValueError("切面以上没有结构，调大一点")
    shape = np.array(geometry["shape"], dtype=np.float32)
    centre = shape / 2.0

    az, el = np.radians(az_deg), np.radians(el_deg)
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]], np.float32)
    rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]], np.float32)
    rotation = rz @ rx

    points = (coords - centre) @ rotation.T
    normals_view = normals @ rotation.T

    # Vesicles are scattered through the whole volume, so the bounding box is the
    # volume, not the interesting part: crop the scale to the 95th percentile.
    span = float(np.percentile(np.abs(points[:, :2]), 95)) * 1.15 or 1.0
    scale = (size * 0.42) / span
    u = (points[:, 0] * scale + size / 2).astype(np.int32)
    v = (-points[:, 1] * scale + size / 2).astype(np.int32)
    depth = points[:, 2]

    light = np.array([-0.35, 0.55, 0.75], np.float32)
    light /= np.linalg.norm(light)
    lambert = np.clip(normals_view @ light, 0, 1)
    shade = 0.22 + 0.78 * lambert

    depth_norm = (depth - depth.min()) / max(depth.max() - depth.min(), 1e-6)
    base = np.array([0.86, 0.88, 0.90], dtype=np.float32)
    tint = np.array([1.0, 0.93, 0.82], dtype=np.float32)
    colour = base * shade[:, None] * 0.75 + tint * shade[:, None] * 0.25
    colour *= (0.55 + 0.45 * depth_norm)[:, None]

    inside = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    u, v, depth, colour = u[inside], v[inside], depth[inside], colour[inside]

    canvas = np.zeros((size, size, 3), np.float32) + 0.075
    order = np.argsort(depth)                    # paint far to near
    u, v, colour = u[order], v[order], colour[order]
    flat_canvas = canvas.reshape(-1, 3)
    # Splat each surface voxel over a 2x2 footprint: single-pixel points read as
    # noise at this scale, and the mesh is only meant as an orientation aid.
    for dx, dy in ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2)):
        uu = np.clip(u + dx, 0, size - 1)
        vv = np.clip(v + dy, 0, size - 1)
        flat_canvas[vv * size + uu] = colour

    image = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    voxel = float(entry["voxel"][2] if isinstance(entry["voxel"], list) else 8.28)
    bar_nm = 100.0
    bar_px = int(bar_nm * 10 / voxel * step * scale)
    x0, y0 = 24, size - 28
    draw.line([(x0, y0), (x0 + bar_px, y0)], fill=(220, 220, 220), width=3)
    draw.text((x0, y0 - 16), f"{bar_nm:.0f} nm", fill=(220, 220, 220))
    draw.text((24, 16), f"{entry['id']} · {layer}", fill=(200, 200, 200))
    draw.text((24, 32), f"az {az_deg:.0f}°  el {el_deg:.0f}°", fill=(140, 140, 140))

    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


def _mask_for(volume_id: str, layer: str):
    entry = volume_entry(volume_id)
    if layer == "gt":
        if not entry.get("seg"):
            raise ValueError("该体没有标注")
        return full_mask(Path(entry["seg"])), entry
    shell = latest_prediction(volume_id)
    if shell is None:
        raise ValueError("还没有预测结果")
    return full_mask(shell), entry


def export_surface(volume_id: str, layer: str, fmt: str, az: float, el: float,
                   target_voxels: int = 8_000_000) -> dict:
    """Write a PNG of the current 3D view or an STL of the surface, into exports/render3d."""
    import numpy as np

    out_dir = ROOT / "exports" / "render3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    if fmt == "png":
        png = render_surface(volume_id, az, el, layer)
        path = out_dir / f"{volume_id}_{layer}_az{int(az)}_el{int(el)}_{stamp}.png"
        path.write_bytes(png)
        return {"path": str(path.relative_to(ROOT)), "size_mb": round(len(png) / 1e6, 2),
                "url": f"/files/{path.relative_to(ROOT).as_posix()}"}

    if fmt != "stl":
        raise ValueError("format 只能是 png 或 stl")

    from skimage import measure

    mask, entry = _mask_for(volume_id, layer)
    step = 1
    while mask.size / (step ** 3) > target_voxels:
        step += 1
    small = mask[::step, ::step, ::step].astype(np.float32)
    if not small.any():
        raise ValueError("该体积里没有前景")

    # Padding keeps the surface closed at the volume border.
    padded = np.pad(small, 1, mode="constant")
    vertices, faces, _, _ = measure.marching_cubes(padded, level=0.5, step_size=1)
    voxel = float(entry["voxel"][0]) if isinstance(entry["voxel"], list) else 8.28
    vertices = (vertices - 1.0) * step * voxel          # angstroms

    triangles = np.asarray(faces, dtype=np.int32)
    record = np.zeros(len(triangles), dtype=[("normal", "<f4", 3), ("v", "<f4", (3, 3)),
                                             ("attr", "<u2")])
    tri = vertices[triangles]
    record["v"] = tri
    edge1 = tri[:, 1] - tri[:, 0]
    edge2 = tri[:, 2] - tri[:, 0]
    normals = np.cross(edge1, edge2)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    record["normal"] = normals / np.maximum(length, 1e-9)

    path = out_dir / f"{volume_id}_{layer}_{stamp}.stl"
    header = b"tomoseg workbench surface; units: angstrom".ljust(80, b" ")
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(np.uint32(len(triangles)).tobytes())
        handle.write(record.tobytes())
    return {"path": str(path.relative_to(ROOT)), "size_mb": round(path.stat().st_size / 1e6, 2),
            "triangles": int(len(triangles)), "step": step,
            "url": f"/files/{path.relative_to(ROOT).as_posix()}"}


def render_slice(volume_id: str, z: int, layers: set[str]) -> bytes:
    from io import BytesIO

    import numpy as np
    from PIL import Image

    entry = volume_entry(volume_id)
    read_image, shape_image = slice_reader(Path(entry["image"]))
    nz, ny, nx = shape_image()
    z = max(0, min(int(z), nz - 1))

    image = np.asarray(read_image(z), dtype=np.float32)
    low, high = np.percentile(image, [1.0, 99.5])
    canvas = np.clip((image - low) / max(high - low, 1e-6), 0, 1)
    rgb = np.stack([canvas] * 3, axis=-1)

    overlays: list[tuple[Path, tuple[int, int, int]]] = []
    if "pred" in layers:
        shell = latest_prediction(volume_id)
        if shell is not None:
            overlays.append((shell, (255, 70, 70)))
    if "gt" in layers and entry.get("seg"):
        overlays.append((Path(entry["seg"]), (60, 220, 100)))

    for path, colour in overlays:
        try:
            read_overlay, _ = slice_reader(path)
            mask = np.asarray(read_overlay(z)) > 0.5
        except Exception:
            continue
        if mask.shape == rgb.shape[:2]:
            rgb[mask] = np.array(colour) / 255.0

    if "prob" in layers:
        shell = latest_prediction(volume_id)
        prob_path = shell.parent / f"{volume_id}_prob.npy" if shell else None
        if prob_path is not None and prob_path.exists():
            heat = np.clip(np.asarray(np.load(prob_path, mmap_mode="r")[z], dtype=np.float32), 0, 1)
            rgb[..., 0] = np.maximum(rgb[..., 0], heat * 0.85)
            rgb[..., 2] = np.minimum(rgb[..., 2], 1.0 - heat * 0.4)

    out = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    image_out = Image.fromarray(out)
    # A full 1947x2044 slice is a 3.4 MB PNG, which makes scrubbing unusable.
    # Halve it until the width is <= 1100 px: still legible, ~10x faster.
    while image_out.width > 1100:
        image_out = image_out.resize((image_out.width // 2, image_out.height // 2))
    buffer = BytesIO()
    image_out.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


# ----------------------------------------------------------------------------- jobs
TRAIN_LINE = re.compile(
    r"epoch=(\d+) train_loss=([\d.]+)(?: dice=([\d.]+) surface_dice=([\d.]+))?"
)


def training_series(log: str) -> list[dict]:
    """Every epoch line, so the UI can draw the curve while training runs."""
    series = []
    for match in TRAIN_LINE.finditer(log):
        row = {
            "epoch": int(match.group(1)),
            "loss": float(match.group(2)),
            "dice": float(match.group(3)) if match.group(3) else None,
            "surface": float(match.group(4)) if match.group(4) else None,
        }
        series.append(row)
    return series


def parse_progress(kind: str, log: str) -> dict:
    if kind == "train":
        progress: dict = {"kind": "train"}
        epochs = re.findall(r"epoch=(\d+) train_loss=([\d.]+)", log)
        if epochs:
            progress["epoch"] = int(epochs[-1][0])
            progress["loss"] = float(epochs[-1][1])
        total = re.findall(r"Epoch \d+/(\d+)", log)
        if total:
            progress["epochs_total"] = int(total[-1])
        surfaces = re.findall(r"surface_dice[\"']?\s*[:=]\s*([\d.]+)", log)
        if surfaces:
            progress["val_surface"] = float(surfaces[-1])
        dices = re.findall(r" dice[\"']?\s*[:=]\s*([\d.]+)", log)
        if dices:
            progress["val_dice"] = float(dices[-1])
        return progress
    if kind in ("predict", "score"):
        progress = {"kind": kind}
        models_done = len(re.findall(r"mean probability ([\d.]+)", log))
        if models_done:
            progress["models_done"] = models_done
        latency = re.findall(r"inference ([\d.]+)s for", log)
        if latency:
            progress["seconds"] = float(latency[-1])
        return progress
    return {}


def run_job(job_id: str, steps: list[tuple[str, list[str]]], kind: str) -> None:
    global ACTIVE
    job = JOBS[job_id]
    try:
        for index, (label, cmd) in enumerate(steps, start=1):
            job["stage"] = f"{index}/{len(steps)} {label}"
            job["log"] += f"\n$ {label}\n" + " ".join(cmd) + "\n"
            with subprocess.Popen(
                cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            ) as process:
                assert process.stdout is not None
                for line in process.stdout:
                    job["log"] = (job["log"] + line)[-40000:]
            if process.returncode != 0:
                job["status"] = "failed"
                job["stage"] = f"{label} 失败 (exit {process.returncode})"
                return
        job["status"] = "done"
        job["stage"] = "完成"
    except Exception:
        job["status"] = "failed"
        job["stage"] = "异常"
        job["log"] = (job["log"] + traceback.format_exc())[-40000:]
    finally:
        with JOB_LOCK:
            ACTIVE = None


def start_job(kind: str, steps: list[tuple[str, list[str]]], meta: dict) -> str:
    global ACTIVE
    with JOB_LOCK:
        if ACTIVE:
            raise RuntimeError("已有任务在运行，等它结束")
        job_id = uuid.uuid4().hex[:8]
        JOBS[job_id] = {
            "status": "running", "stage": "准备", "log": "", "kind": kind,
            "started": time.time(), **meta,
        }
        ACTIVE = job_id
    threading.Thread(target=run_job, args=(job_id, steps, kind), daemon=True).start()
    return job_id


# ------------------------------------------------------------------------ commands
def write_run_meta(name: str, meta: dict) -> None:
    directory = ROOT / "runs" / "ui" / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                         encoding="utf-8")


def train_command(name: str, epochs: int, seed: int) -> list:
    workdir = ROOT / "runs" / "ui" / name
    workdir.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((ROOT / "configs" / "e1_2p5d.yaml").read_text(encoding="utf-8"))
    base["data"]["manifest"] = str(WORK_MANIFEST)
    base["training"]["epochs"] = int(epochs)
    base["training"]["seed"] = int(seed)
    base["training"]["warmup_epochs"] = min(5, max(1, int(epochs) // 10))
    base["training"]["checkpoint_dir"] = str(ROOT / "checkpoints" / name)
    base["predict"]["checkpoint"] = str(ROOT / "checkpoints" / name / "best.pt")
    config_path = workdir / "config.yaml"
    config_path.write_text(yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return [PYTHON, "-m", "vesicle_shell", "train", "--config", str(config_path)]


def predict_command(tomo: str, threshold: float, model_names: list[str], out_name: str,
                    min_voxels: int = 1500, split_touching: bool = False) -> list:
    if model_names:
        spec = ",".join(f"{n}={ROOT / 'checkpoints' / n / 'best.pt'}" for n in model_names)
    else:
        spec = DEFAULT_ENSEMBLE
    return [
        PYTHON, str(ROOT / "tools" / "predict_one.py"),
        "--checkpoints", spec,
        "--manifest", str(WORK_MANIFEST),
        "--tomo", tomo,
        "--out-dir", str(ROOT / "predictions" / out_name),
        "--threshold", f"{float(threshold):.2f}",
        "--min-component-voxels", str(int(min_voxels)),
        "--save-prob",
    ] + (["--split-touching"] if split_touching else [])


# ------------------------------------------------------------------------ handler
class Handler(BaseHTTPRequestHandler):
    server_version = "workbench/2.0"

    def log_message(self, *args):
        pass

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length", "0")))

    def _json(self, payload, code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            self._send_bytes((APP / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/simple":
            self._send_bytes((APP / "simple.html").read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/volumes":
            self._json({"volumes": volumes()})
            return
        if path == "/api/models":
            self._json({"models": models_on_disk()})
            return
        if path == "/api/predictions":
            self._json({"predictions": predictions_on_disk()})
            return
        if path == "/api/capabilities":
            self._json({"napari": napari_available(), "python": PYTHON,
                        "manifest": str(WORK_MANIFEST)})
            return
        if path == "/api/shape":
            query = parse_qs(parsed.query)
            volume_id = (query.get("volume") or [""])[0]
            try:
                entry = volume_entry(volume_id)
                _, shape = slice_reader(Path(entry["image"]))
                nz, ny, nx = shape()
                self._json({"volume": volume_id, "nz": int(nz), "ny": int(ny), "nx": int(nx)})
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return
        if path == "/api/thrscan_result":
            query = parse_qs(parsed.query)
            tomo = (query.get("tomo") or [""])[0]
            prediction = (query.get("prediction") or ["wb_" + tomo])[0]
            path_json = ROOT / "predictions" / prediction / f"{tomo}_prob_thrscan.json"
            if not path_json.exists():
                self._json({"error": "还没有扫描结果"}, 404)
                return
            self._json(json.loads(path_json.read_text(encoding="utf-8")))
            return

        if path == "/api/render3d":
            query = parse_qs(parsed.query)
            volume_id = (query.get("volume") or [""])[0]
            az = float((query.get("az") or ["35"])[0])
            el = float((query.get("el") or ["20"])[0])
            layer = (query.get("layer") or ["pred"])[0]
            clip = query.get("clip")
            clip_z = float(clip[0]) if clip and clip[0] not in ("", "-1") else None
            try:
                png = render_surface(volume_id, az, el, layer, clip_z=clip_z)
            except Exception as error:
                self._json({"error": str(error)}, 400)
                return
            self._send_bytes(png, "image/png")
            return
        if path == "/api/slice":
            query = parse_qs(parsed.query)
            volume_id = (query.get("volume") or [""])[0]
            z = int((query.get("z") or ["0"])[0])
            layers = set((query.get("layers") or ["pred"])[0].split(","))
            try:
                png = render_slice(volume_id, z, layers)
            except Exception as error:
                self._json({"error": str(error)}, 400)
                return
            self._send_bytes(png, "image/png")
            return
        match = re.match(r"^/api/job/([0-9a-f]+)$", path)
        if match:
            job = JOBS.get(match.group(1))
            if not job:
                self._json({"error": "unknown job"}, 404)
                return
            payload = {k: job.get(k) for k in ("status", "stage", "log", "kind", "started")}
            payload["progress"] = parse_progress(job.get("kind", ""), job.get("log", ""))
            if job.get("kind") == "train":
                payload["series"] = training_series(job.get("log", ""))
            payload["elapsed"] = round(time.time() - job["started"])
            self._json(payload)
            return
        if path.startswith("/files/"):
            relative = path[len("/files/"):]
            target = (ROOT / relative).resolve()
            allowed = relative.split("/")[0] in {
                "predictions", "exports", "previews", "reports", "checkpoints"
            }
            if not allowed or not str(target).startswith(str(ROOT)) or not target.exists():
                self._json({"error": "not found"}, 404)
                return
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            self._send_bytes(target.read_bytes(), ctype)
            return
        self._json({"error": "not found"}, 404)

    def do_PUT(self) -> None:  # noqa: N802
        if not self.path.startswith("/api/upload/"):
            self._json({"error": "not found"}, 404)
            return
        name = Path(self.path[len("/api/upload/"):]).name
        if not name:
            self._json({"error": "missing filename"}, 400)
            return
        UPLOADS.mkdir(parents=True, exist_ok=True)
        target = UPLOADS / name
        remaining = int(self.headers.get("Content-Length", "0"))
        written = 0
        with target.open("wb") as handle:
            while remaining > 0:
                chunk = self.rfile.read(min(8 << 20, remaining))
                if not chunk:
                    break
                handle.write(chunk)
                written += len(chunk)
                remaining -= len(chunk)
        self._json({"path": str(target), "bytes": written})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            payload = json.loads(self._body() or b"{}")
        except json.JSONDecodeError:
            payload = {}

        if path == "/api/shutdown":
            self._json({"status": "shutting down"})
            threading.Timer(0.4, lambda: os._exit(0)).start()
            return

        if path == "/api/dataset":
            try:
                data = read_manifest()
                tomo_id = str(payload.get("id", "")).strip()
                if not tomo_id:
                    self._json({"error": "需要 id"}, 400)
                    return
                if any(t["id"] == tomo_id for t in data["tomograms"]):
                    self._json({"error": f"{tomo_id} 已存在"}, 400)
                    return
                entry = {
                    "id": tomo_id,
                    "image": payload["image"],
                    "split": payload.get("split", "train"),
                    "voxel_size_angstrom": payload.get("voxel", [8.28, 8.28, 8.28]),
                }
                if payload.get("seg"):
                    entry["seg"] = payload["seg"]
                if payload.get("invert"):
                    entry["invert"] = True
                if not entry["image"] or not Path(entry["image"]).exists():
                    self._json({"error": f"图像文件不存在: {entry['image']!r}"}, 400)
                    return
                missing = [p for p in (entry["image"], entry.get("seg")) if p and not Path(p).exists()]
                if missing:
                    self._json({"error": f"文件不存在: {missing[0]}"}, 400)
                    return
                if entry["split"] in ("train", "val") and not entry.get("seg"):
                    self._json({"error": "split 为 train/val 时必须提供标注"}, 400)
                    return
                data["tomograms"].append(entry)
                screening = {}
                if entry.get("seg"):
                    try:
                        polarity = detect_polarity(Path(entry["image"]), Path(entry["seg"]))
                        screening["polarity"] = polarity
                        if polarity.get("ok") and polarity.get("confident"):
                            # apply the measured polarity, whatever the checkbox said: a
                            # silent flip is far cheaper than a 0.00 Dice that looks like
                            # "the model is broken"
                            entry["invert"] = bool(polarity["invert_required"])
                            if entry["invert"]:
                                entry["notes"] = (entry.get("notes", "") +
                                                  " | auto: membranes brighter than background, inverted")
                    except Exception as error:
                        screening["polarity_error"] = str(error)
                voxel = float((entry.get("voxel_size_angstrom") or [8.28])[0])
                screening["voxel"] = voxel_note(voxel)
                data["tomograms"][-1] = entry
                write_manifest(data)
                self._json({"status": "ok", "volume": tomo_id, "screening": screening})
                thickness = payload.get("thickness")
                if thickness:
                    data["label_thickness_voxels"] = [float(thickness[0]), float(thickness[1])]
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        if path == "/api/train":
            try:
                name = str(payload.get("name") or "").strip()
                if not re.match(r"^[A-Za-z0-9_.-]{2,40}$", name):
                    self._json({"error": "模型名只能用字母数字和 -_."}, 400)
                    return
                if (ROOT / "checkpoints" / name).exists():
                    self._json({"error": f"checkpoints/{name} 已存在，换个名字"}, 400)
                    return
                target_type = str(payload.get("target_type", "shell"))
                epochs = int(payload.get("epochs", 60))
                seed = int(payload.get("seed", 42))
                write_run_meta(name, {"target_type": target_type, "epochs": epochs,
                                      "seed": seed, "created": time.strftime("%Y-%m-%d %H:%M:%S")})
                cmd = train_command(name, epochs, seed)
                job_id = start_job("train", [("训练", cmd)], {"name": name})
                self._json({"id": job_id, "name": name})
            except RuntimeError as error:
                self._json({"error": str(error)}, 409)
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        if path == "/api/predict":
            try:
                tomo = str(payload["tomo"])
                threshold = float(payload.get("threshold", 0.45))
                models = payload.get("models") or []
                out_name = str(payload.get("out") or f"ui_{tomo}")
                min_voxels = int(payload.get("min_voxels", 1500))
                split_touching = bool(payload.get("split_touching", False))
                cmd = predict_command(tomo, threshold, models, out_name,
                                      min_voxels=min_voxels, split_touching=split_touching)
                job_id = start_job("predict", [("预测膜", cmd)], {"tomo": tomo, "out": out_name})
                self._json({"id": job_id, "out": out_name})
            except RuntimeError as error:
                self._json({"error": str(error)}, 409)
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        if path == "/api/thrscan":
            try:
                tomo = str(payload["tomo"])
                prediction = str(payload.get("prediction") or f"ui_{tomo}")
                prob = ROOT / "predictions" / prediction / f"{tomo}_prob.npy"
                if not prob.exists():
                    self._json({"error": f"{prob.name} 不存在；先在预测时保存概率图"}, 400)
                    return
                cmd = [PYTHON, str(ROOT / "tools" / "thr_scan.py"),
                       "--prob", str(prob), "--manifest", str(WORK_MANIFEST), "--tomo", tomo,
                       "--min-voxels", str(int(payload.get("min_voxels", 1500))),
                       "--thresholds", str(payload.get("thresholds", "0.35,0.45,0.55,0.65,0.75,0.85"))]
                job_id = start_job("thrscan", [("扫阈值", cmd)], {"tomo": tomo})
                self._json({"id": job_id, "prob": str(prob)})
            except RuntimeError as error:
                self._json({"error": str(error)}, 409)
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        if path == "/api/pipeline":
            try:
                name = str(payload.get("name") or "").strip()
                if not name:
                    self._json({"error": "需要项目/模型名"}, 400)
                    return
                if (ROOT / "checkpoints" / name).exists():
                    self._json({"error": f"checkpoints/{name} 已存在，换个名字"}, 400)
                    return
                data = read_manifest()
                splits = {}
                for entry in data.get("tomograms", []):
                    splits.setdefault(entry.get("split", "train"), []).append(entry)
                train_ids = [e["id"] for e in splits.get("train", [])]
                if not train_ids:
                    self._json({"error": "清单里没有 split=train 的数据"}, 400)
                    return
                if not splits.get("val"):
                    self._json({"error": "清单里没有 split=val（留出评分用），先导入一个验证体"}, 400)
                    return
                # honour an explicit choice first (any split with a label can be scored);
                # otherwise prefer a test volume, then the val volume
                requested = str(payload.get("test_tomo") or "")
                labelled = [e for e in data.get("tomograms", []) if e.get("seg")]
                target = next((e for e in labelled if e["id"] == requested), None)
                if target is None:
                    candidates = [e for e in splits.get("test", []) if e.get("seg")]
                    if not candidates:
                        candidates = [e for e in splits.get("val", []) if e.get("seg")]
                    if not candidates:
                        self._json({"error": "没有带标注的测试/验证体，无法自动评分"}, 400)
                        return
                    target = candidates[0]

                epochs = int(payload.get("epochs", 60))
                seed = int(payload.get("seed", 42))
                min_voxels = int(payload.get("min_voxels", 1500))
                out_name = f"ui_{name}"
                write_run_meta(name, {
                    "target_type": str(payload.get("target_type", "shell")),
                    "epochs": epochs, "seed": seed,
                    "pipeline": True, "test_tomo": target["id"],
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                })
                prob = ROOT / "predictions" / out_name / f"{target['id']}_prob.npy"
                steps = [
                    ("训练", train_command(name, epochs, seed)),
                    ("预测评测体", predict_command(target["id"], 0.45, [name], out_name,
                                                   min_voxels=min_voxels)),
                    ("扫阈值", [PYTHON, str(ROOT / "tools" / "thr_scan.py"),
                                "--prob", str(prob), "--manifest", str(WORK_MANIFEST),
                                "--tomo", target["id"], "--min-voxels", str(min_voxels),
                                "--thresholds", str(payload.get("thresholds", "0.35,0.45,0.55,0.65,0.75,0.85"))]),
                    ("评分", [PYTHON, str(ROOT / "tools" / "regress.py"),
                              "--manifest", str(WORK_MANIFEST), "--tomo", target["id"],
                              "--pred", str(ROOT / "predictions" / out_name / f"{target['id']}_shell.mrc"),
                              "--baseline", str(ROOT / "reports" / "regression_baseline.json"),
                              "--out", str(ROOT / "reports" / f"{out_name}.md")]),
                ]
                job_id = start_job("pipeline", steps,
                                   {"name": name, "tomo": target["id"], "out": out_name})
                self._json({"id": job_id, "name": name, "tomo": target["id"],
                            "out": out_name, "train_volumes": train_ids})
            except RuntimeError as error:
                self._json({"error": str(error)}, 409)
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        if path == "/api/score":
            try:
                tomo = str(payload["tomo"])
                prediction = str(payload.get("prediction") or f"ui_{tomo}")
                entry = volume_entry(tomo)
                if not entry.get("seg"):
                    self._json({"error": "该体没有标注，无法评分"}, 400)
                    return
                shell = ROOT / "predictions" / prediction / f"{tomo}_shell.mrc"
                if not shell.exists():
                    self._json({"error": f"{shell.name} 不存在，先预测"}, 400)
                    return
                out = ROOT / "reports" / f"ui_{prediction}.md"
                cmd = [
                    PYTHON, str(ROOT / "tools" / "regress.py"),
                    "--manifest", str(WORK_MANIFEST), "--tomo", tomo,
                    "--pred", str(shell),
                    "--baseline", str(ROOT / "reports" / "regression_baseline.json"),
                    "--out", str(out),
                ]
                job_id = start_job("score", [("评分", cmd)], {"tomo": tomo})
                self._json({"id": job_id, "report": str(out.relative_to(ROOT))})
            except RuntimeError as error:
                self._json({"error": str(error)}, 409)
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        if path == "/api/bodies":
            try:
                tomo = str(payload["tomo"])
                prediction = str(payload.get("prediction") or f"wb_{tomo}")
                shell = ROOT / "predictions" / prediction / f"{tomo}_shell.mrc"
                if not shell.exists():
                    self._json({"error": f"{shell.name} 不存在，先预测"}, 400)
                    return
                bodies = shell.parent / f"{tomo}_bodies.mrc"
                cmd = [
                    PYTHON, "-m", "vesicle_shell", "bodies",
                    "--shell", str(shell), "--out", str(bodies),
                    "--min-voxels", str(int(payload.get("min_voxels", 1500))),
                    "--closing-radius", str(int(payload.get("closing_radius", 4))),
                ]
                job_id = start_job("bodies", [("派生囊泡体", cmd)], {"tomo": tomo})
                self._json({"id": job_id, "out": str(bodies.relative_to(ROOT))})
            except RuntimeError as error:
                self._json({"error": str(error)}, 409)
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        if path == "/api/export_labels":
            try:
                label = ROOT / str(payload["label"]).replace("\\", "/")
                if not label.exists():
                    self._json({"error": f"找不到 {label.name}"}, 400)
                    return
                stem = label.stem.replace("_bodies", "").replace("_shell", "")
                out_dir = ROOT / "exports" / f"{label.parent.name}_{label.stem}"
                cmd = [
                    PYTHON, "-m", "vesicle_shell", "export",
                    "--label", str(label), "--out", str(out_dir),
                    "--formats", str(payload.get("formats", "csv,stl")),
                    "--min-voxels", str(int(payload.get("min_voxels", 1500))),
                    "--max-stl", "10",
                ]
                job_id = start_job("export", [("导出", cmd)], {"tomo": stem})
                self._json({"id": job_id, "out": str(out_dir.relative_to(ROOT))})
            except RuntimeError as error:
                self._json({"error": str(error)}, 409)
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        if path == "/api/export3d":
            try:
                volume_id = str(payload["volume"])
                layer = str(payload.get("layer", "pred"))
                fmt = str(payload.get("format", "png")).lower()
                az = float(payload.get("az", 35))
                el = float(payload.get("el", 20))
                result = export_surface(volume_id, layer, fmt, az, el)
                self._json(result)
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        if path == "/api/napari":
            try:
                tomo = str(payload["tomo"])
                entry = volume_entry(tomo)
                shell = latest_prediction(tomo)
                if shell is None:
                    self._json({"error": "还没有该体的预测，先跑一次预测"}, 400)
                    return
                if not NAPARI_PYTHON.exists():
                    self._json({"error": f"找不到 napari 环境: {NAPARI_PYTHON}"}, 400)
                    return
                cmd = [str(NAPARI_PYTHON), str(ROOT / "tools" / "qa_viewer.py"),
                       "--image", entry["image"], "--pred", str(shell), "--show"]
                if entry.get("seg"):
                    cmd += ["--gt", entry["seg"]]
                cmd += ["--voxel-size", ",".join(str(v) for v in entry["voxel"])]
                log = APP / "napari.log"
                with log.open("a", encoding="utf-8") as handle:
                    handle.write(chr(10) + "$ " + " ".join(cmd) + chr(10))
                subprocess.Popen(cmd, cwd=str(ROOT), stdout=log.open("a", encoding="utf-8"),
                                 stderr=subprocess.STDOUT)
                self._json({"status": "started"})
            except Exception as error:
                self._json({"error": str(error)}, 400)
            return

        self._json({"error": "not found"}, 404)


def main() -> int:
    if sys.stdout is None or sys.stderr is None:
        handle = (APP / "server.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = handle
        sys.stderr = handle

    global WORK_MANIFEST
    port = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8765
    open_browser = "--open-browser" in sys.argv
    if "--manifest" in sys.argv:
        chosen = Path(sys.argv[sys.argv.index("--manifest") + 1]).expanduser()
        WORK_MANIFEST = chosen if chosen.is_absolute() else (Path.cwd() / chosen)
        print(f"manifest: {WORK_MANIFEST}")
    with (APP / "server.log").open("a", encoding="utf-8") as handle:
        handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] workbench on {port}" + chr(10))

    try:
        import urllib.request

        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/capabilities", timeout=1.5)
        print("already running; opening the browser")
        if open_browser:
            import webbrowser

            webbrowser.open(f"http://127.0.0.1:{port}")
        return 0
    except Exception:
        pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"workbench on http://127.0.0.1:{port}  (Ctrl+C to stop)")
    if open_browser:
        import webbrowser

        threading.Timer(0.6, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
