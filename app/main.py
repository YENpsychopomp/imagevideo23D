"""Minimal single-machine web server: upload -> background pipeline -> viewer.

    python -m app.main            (or: uvicorn app.main:app --host 0.0.0.0 --port 8000)

No database, no queue: job state lives in a dict, one job runs at a time (a lock).
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.common import read_json  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.frames import classify  # noqa: E402
from pipeline.runner import STAGES, JobRunner  # noqa: E402

CFG = load_config()
RUNS = Path(CFG["runs_dir"])
RUNS.mkdir(parents=True, exist_ok=True)
# uploads are spooled to a temp file before they are copied into the job folder;
# keep those (possibly GB-sized videos) next to runs_dir, not on the system disk's /tmp
(RUNS / ".tmp").mkdir(exist_ok=True)
tempfile.tempdir = str(RUNS / ".tmp")
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="InnoConnect 3D floor plan demo", docs_url=None, redoc_url=None)
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()   # protects JOBS
RUN_LOCK = threading.Lock()    # only one pipeline at a time


def _safe_name(name: str) -> str:
    name = Path(name or "file").name
    return re.sub(r"[^\w.\-]+", "_", name)[:120] or "file"


def _set(job_id: str, st: dict) -> None:
    with JOBS_LOCK:
        JOBS[job_id] = {**JOBS.get(job_id, {}), **st}


def _worker(job_id: str, inputs: list[str]) -> None:
    _set(job_id, {"state": "queued", "stage_title": "等待其他工作完成"})
    with RUN_LOCK:
        runner = JobRunner(RUNS / job_id, CFG, progress=lambda st: _set(job_id, st))
        runner.run(inputs)


@app.post("/api/jobs")
async def create_job(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "沒有上傳任何檔案")
    job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    in_dir = RUNS / job_id / "input"
    in_dir.mkdir(parents=True, exist_ok=True)
    saved, skipped = [], []
    for i, f in enumerate(files):
        name = _safe_name(f.filename)
        if classify(name) is None:
            skipped.append(f.filename)
            continue
        dst = in_dir / f"{i:03d}_{name}"
        with open(dst, "wb") as out:
            shutil.copyfileobj(f.file, out, length=4 * 1024 * 1024)
        saved.append(str(dst))
    if not saved:
        shutil.rmtree(RUNS / job_id, ignore_errors=True)
        raise HTTPException(400, "沒有可用的檔案：請上傳 jpg / png / webp / heic 照片或 mp4 / mov 影片")
    kinds = [classify(p) for p in saved]
    _set(job_id, {"job_id": job_id, "state": "queued", "progress": 0, "stage": None,
                  "warnings": [], "error": None, "inputs": len(saved),
                  "single_photo": kinds == ["photo"], "skipped": skipped})
    threading.Thread(target=_worker, args=(job_id, saved), daemon=True).start()
    return {"job_id": job_id, "files": len(saved), "skipped": skipped,
            "single_photo": kinds == ["photo"]}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if not re.fullmatch(r"[\w\-]+", job_id):
        raise HTTPException(400, "bad job id")
    with JOBS_LOCK:
        st = dict(JOBS.get(job_id, {}))
    if not st:
        p = RUNS / job_id / "status.json"
        if not p.exists():
            raise HTTPException(404, "找不到這個工作")
        st = read_json(p)
    st["stages"] = [{"num": s.num, "key": s.key, "title": s.title} for s in STAGES]
    d = RUNS / job_id
    st["has_scene"] = (d / "scene" / "scene.glb").exists()
    st["has_points"] = (d / "aligned" / "viewer_points.ply").exists()
    return st


@app.get("/api/jobs")
def list_jobs():
    out = []
    for d in sorted(RUNS.iterdir(), reverse=True) if RUNS.exists() else []:
        if not d.is_dir() or not (d / "scene" / "scene.glb").exists():
            continue
        st = {}
        if (d / "status.json").exists():
            try:
                st = read_json(d / "status.json")
            except Exception:
                pass
        rooms = 0
        try:
            rooms = len(read_json(d / "scene" / "scene.json").get("rooms", []))
        except Exception:
            pass
        out.append({"job_id": d.name, "finished": st.get("finished"), "rooms": rooms,
                    "warnings": len(st.get("warnings", [])),
                    "mtime": (d / "scene" / "scene.glb").stat().st_mtime})
    return out


@app.get("/api/config")
def public_config():
    return {"label_lang": CFG.get("label_lang", "zh"), "max_frames": CFG.get("max_frames")}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.exception_handler(HTTPException)
async def http_err(_req, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


app.mount("/runs", StaticFiles(directory=str(RUNS)), name="runs")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=str(CFG.get("host", "0.0.0.0")), port=int(CFG.get("port", 8000)))
