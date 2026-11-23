"""Legacy single-page server (kept for reference).

Prefer app/workbench.py -- this file only serves app/simple.html and is not part of the
installed tool.

Local web UI for the vesicle segmentation tool.

    python app/server.py            # then open http://127.0.0.1:8765

Why a local web app instead of a Qt window: this machine's GPU environment already
has everything the tool needs (torch, skimage, scipy) but nothing to draw a window
with, and the outputs people want to look at -- preview PNGs, the instance CSV, the
metrics table -- are things a browser shows well. The server is stdlib only and
drives the same CLI entry points as the command line, so the GUI cannot drift from
the measured pipeline.
"""

from __future__ import annotations

import json
import mimetypes
import re
import subprocess
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
PYTHON = sys.executable
ENV_PREFIX = ["python"]  # replaced at runtime with the actual interpreter

ENSEMBLE = (
    "s7=checkpoints/seed_2p5d_s7/best.pt,"
    "s13=checkpoints/seed_2p5d_s13/best.pt,"
    "e1=checkpoints/e1_2p5d_t3/best.pt"
)

NAPARI_PYTHON = Path(os.environ.get("VESICLE_NAPARI_PYTHON") or sys.executable)

JOBS: dict[str, dict] = {}
JOB_LOCK = threading.Lock()
ACTIVE: str | None = None


def manifest_path(name: str = "manifest.example.yaml") -> Path:
    return ROOT / name


def load_manifest_volumes() -> list[dict]:
    data = yaml.safe_load(manifest_path().read_text(encoding="utf-8"))
    rows = []
    for entry in data.get("tomograms", []):
        rows.append(
            {
                "id": entry["id"],
                "split": entry.get("split", "train"),
                "has_label": bool(entry.get("seg")),
                "image": str(entry.get("image", "")),
            }
        )
    return rows


def volume_entry(tomo: str) -> dict:
    data = yaml.safe_load(manifest_path().read_text(encoding="utf-8"))
    for entry in data.get("tomograms", []):
        if entry["id"] == tomo:
            return entry
    raise KeyError(tomo)


def build_commands(action: str, tomo: str, threshold: float) -> list[tuple[str, list[str]]]:
    """Commands to run for a request. Each step is (label, argv)."""
    entry = volume_entry(tomo)
    pred_dir = ROOT / "predictions" / f"ui_{tomo}"
    shell = pred_dir / f"{tomo}_shell.mrc"
    bodies = pred_dir / f"{tomo}_bodies.mrc"
    export_dir = ROOT / "exports" / f"ui_{tomo}_bodies"
    preview_dir = ROOT / "previews" / f"ui_{tomo}"

    predict_cmd = [
        PYTHON, str(ROOT / "tools" / "predict_one.py"),
        "--checkpoints", ENSEMBLE,
        "--manifest", str(manifest_path()),
        "--tomo", tomo,
        "--out-dir", str(pred_dir),
        "--threshold", f"{threshold:.2f}",
        "--min-component-voxels", "1500",
        "--save-prob",
    ]
    bodies_cmd = [
        PYTHON, "-m", "vesicle_shell", "bodies",
        "--shell", str(shell), "--out", str(bodies),
        "--min-voxels", "1500", "--closing-radius", "4",
    ]
    export_cmd = [
        PYTHON, "-m", "vesicle_shell", "export",
        "--label", str(bodies), "--out", str(export_dir),
        "--formats", "csv,stl", "--min-voxels", "1500", "--max-stl", "10",
    ]
    preview_cmd = [
        PYTHON, str(ROOT / "tools" / "preview.py"),
        "--pred", str(shell), "--prob", str(pred_dir / f"{tomo}_prob.npy"),
        "--out", str(preview_dir), "--n", "6", "--scale", "2",
    ]
    if entry.get("seg"):
        preview_cmd += ["--gt", str(entry["seg"])]
    score_cmd = [
        PYTHON, str(ROOT / "tools" / "regress.py"),
        "--manifest", str(manifest_path()), "--tomo", tomo,
        "--pred", str(shell),
        "--baseline", str(ROOT / "reports" / "regression_baseline.json"),
        "--out", str(ROOT / "reports" / f"ui_{tomo}.md"),
    ]

    if action == "predict":
        return [("预测膜", predict_cmd)]
    if action == "bodies":
        return [("派生囊泡体", bodies_cmd), ("导出 CSV/STL", export_cmd)]
    if action == "preview":
        return [("生成预览图", preview_cmd)]
    if action == "score":
        return [("评分（需要标注）", score_cmd)]
    if action == "pipeline":
        steps = [("预测膜", predict_cmd), ("派生囊泡体", bodies_cmd), ("导出 CSV/STL", export_cmd)]
        if entry.get("seg"):
            steps.append(("生成预览图", preview_cmd))
        return steps
    raise ValueError(f"unknown action {action!r}")


def run_job(job_id: str, steps: list[tuple[str, list[str]]]) -> None:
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
                    job["log"] = (job["log"] + line)[-20000:]
                code = process.wait()
            if code != 0:
                job["status"] = "failed"
                job["stage"] = f"{label} 失败 (exit {code})"
                return
        job["status"] = "done"
        job["stage"] = "完成"
    except Exception:
        job["status"] = "failed"
        job["stage"] = "异常"
        job["log"] = (job["log"] + traceback.format_exc())[-20000:]
    finally:
        with JOB_LOCK:
            ACTIVE = None


def napari_command(tomo: str) -> list[str]:
    """Open the prediction for one volume in the napari viewer environment.

    napari lives in its own conda env (it pulls PyQt5, pandas, vispy -- none of which
    belong in the training environment), so this launches a second process rather than
    importing napari here.
    """
    entry = volume_entry(tomo)
    pred = ROOT / "predictions" / f"ui_{tomo}" / f"{tomo}_shell.mrc"
    if not pred.exists():
        raise FileNotFoundError(
            f"{pred.name} 不存在，先跑一次「只预测膜」或「一键全流程」"
        )
    if not NAPARI_PYTHON.exists():
        raise FileNotFoundError(f"找不到 napari 环境: {NAPARI_PYTHON}")

    cmd = [
        str(NAPARI_PYTHON), str(ROOT / "tools" / "qa_viewer.py"),
        "--image", str(entry["image"]),
        "--pred", str(pred),
        "--show",
    ]
    if entry.get("seg"):
        cmd += ["--gt", str(entry["seg"])]
    voxel = entry.get("voxel_size_angstrom")
    if voxel:
        cmd += ["--voxel-size", ",".join(str(v) for v in voxel)]
    return cmd


def artifact_list(tomo: str) -> list[dict]:
    pred_dir = ROOT / "predictions" / f"ui_{tomo}"
    rows: list[dict] = []
    for path, kind in (
        (pred_dir / f"{tomo}_shell.mrc", "膜掩膜"),
        (pred_dir / f"{tomo}_bodies.mrc", "囊泡体标签"),
        (ROOT / "exports" / f"ui_{tomo}_bodies" / "instances.csv", "逐囊泡 CSV"),
        (ROOT / "reports" / f"ui_{tomo}.md", "评分报告"),
    ):
        if path.exists():
            rows.append({"name": kind, "path": str(path.relative_to(ROOT)),
                         "size_mb": round(path.stat().st_size / 1e6, 1), "link": f"/files/{path.relative_to(ROOT).as_posix()}"})
    for png in sorted((ROOT / "previews" / f"ui_{tomo}").glob("*.png")):
        rows.append({"name": f"预览 {png.stem}", "path": str(png.relative_to(ROOT)),
                     "size_mb": round(png.stat().st_size / 1e6, 2),
                     "link": f"/files/{png.relative_to(ROOT).as_posix()}", "image": True})
    return rows


def csv_summary(tomo: str) -> dict | None:
    import csv

    path = ROOT / "exports" / f"ui_{tomo}_bodies" / "instances.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    import numpy as np

    radii = np.array([float(r["equivalent_radius_voxels"]) for r in rows]) * 8.28 / 10
    volumes = np.array([float(r["volume_um3"]) for r in rows])
    return {
        "count": len(rows),
        "diameter_median_nm": round(2 * float(np.median(radii)), 1),
        "diameter_p10_nm": round(2 * float(np.percentile(radii, 10)), 1),
        "diameter_p90_nm": round(2 * float(np.percentile(radii, 90)), 1),
        "volume_total_um3": round(float(volumes.sum()), 5),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "vesicle-ui/1.0"

    def log_message(self, *args):  # keep the console readable
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, code: int = 200) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, (APP / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if self.path == "/api/volumes":
            self._json({"volumes": load_manifest_volumes()})
            return
        if self.path == "/api/capabilities":
            self._json({
                "napari": NAPARI_PYTHON.exists(),
                "napari_python": str(NAPARI_PYTHON),
            })
            return
        match = re.match(r"^/api/job/([0-9a-f]+)$", self.path)
        if match:
            job = JOBS.get(match.group(1))
            if not job:
                self._json({"error": "unknown job"}, 404)
                return
            payload = {k: job[k] for k in ("status", "stage", "log", "tomo", "action")}
            payload["artifacts"] = artifact_list(job["tomo"]) if job["status"] != "running" else []
            payload["summary"] = csv_summary(job["tomo"])
            self._json(payload)
            return
        if self.path.startswith("/files/"):
            relative = self.path[len("/files/"):]
            target = (ROOT / relative).resolve()
            allowed = relative.split("/")[0] in {"predictions", "exports", "previews", "reports"}
            if not allowed or not str(target).startswith(str(ROOT)) or not target.exists():
                self._json({"error": "not found"}, 404)
                return
            ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            self._send(200, target.read_bytes(), ctype)
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        global ACTIVE
        if self.path == "/api/shutdown":
            # No console window exists, so the UI has to be able to stop the server.
            self._json({"status": "shutting down"})
            threading.Timer(0.4, _hard_exit).start()
            return

        if self.path == "/api/napari":
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            try:
                cmd = napari_command(str(payload.get("tomo", "")))
            except Exception as error:
                self._json({"error": str(error)}, 400)
                return
            log = ROOT / "app" / "napari.log"
            nl = chr(10)
            with log.open("a", encoding="utf-8") as handle:
                handle.write(nl + "$ " + " ".join(cmd) + nl)
            subprocess.Popen(cmd, cwd=str(ROOT), stdout=log.open("a", encoding="utf-8"),
                             stderr=subprocess.STDOUT)
            self._json({"status": "started", "viewer": "napari"})
            return

        if self.path != "/api/run":
            self._json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._json({"error": "bad json"}, 400)
            return
        action = str(payload.get("action", "pipeline"))
        tomo = str(payload.get("tomo", ""))
        threshold = float(payload.get("threshold", 0.45))
        with JOB_LOCK:
            if ACTIVE:
                self._json({"error": "已有任务在运行，等它结束", "job": ACTIVE}, 409)
                return
            job_id = uuid.uuid4().hex[:8]
            JOBS[job_id] = {
                "status": "running", "stage": "准备", "log": "", "tomo": tomo,
                "action": action, "started": time.time(),
            }
            ACTIVE = job_id
        try:
            steps = build_commands(action, tomo, threshold)
        except Exception as error:
            JOBS[job_id]["status"] = "failed"
            JOBS[job_id]["stage"] = str(error)
            with JOB_LOCK:
                ACTIVE = None
            self._json({"id": job_id, "error": str(error)}, 400)
            return
        threading.Thread(target=run_job, args=(job_id, steps), daemon=True).start()
        self._json({"id": job_id})


def _hard_exit() -> None:
    import os

    os._exit(0)


def _already_running(port: int) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/volumes", timeout=1.5) as response:
            return response.status == 200
    except Exception:
        return False


def main() -> int:
    # pythonw.exe (used by the shortcut, so no console flashes) has sys.stdout = None;
    # anything that prints would crash the server a second after it starts.
    if sys.stdout is None or sys.stderr is None:
        log_dir = ROOT / "app"
        log_dir.mkdir(exist_ok=True)
        handle = (log_dir / "server.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = handle
        sys.stderr = handle

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    open_browser = "--open-browser" in sys.argv

    if _already_running(port):
        print(f"server already running on {port}; opening the browser instead")
        if open_browser:
            import webbrowser

            webbrowser.open(f"http://127.0.0.1:{port}")
        return 0

    # Always leave a trace: under pythonw.exe nothing reaches a console, so a start-up
    # crash would otherwise be completely silent.
    log_path = ROOT / "app" / "server.log"
    nl = chr(10)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] starting on port {port}" + nl)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"vesicle segmentation UI on http://127.0.0.1:{port}  (Ctrl+C to stop)")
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
