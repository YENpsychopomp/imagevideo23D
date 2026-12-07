"""Runs the six stages for one job directory (runs/<job_id>/), used by the CLI and the web server.

Stages hand over through files. A stage whose output already exists is skipped,
unless it lies in [force_from, ...] (CLI --from-stage).
"""
from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .common import PipelineError, read_json, write_json
from .config import PROJECT_ROOT, model_dir, offline_env


@dataclass
class Stage:
    num: int
    key: str
    title: str          # shown in the web progress bar
    start: int          # progress % at start / end
    end: int
    outputs: tuple[str, ...]


STAGES = [
    Stage(1, "frames", "抽幀", 0, 8, ("frames/manifest.json",)),
    Stage(2, "recon", "3D 重建", 8, 55, ("recon/points.ply", "recon/cameras.json")),
    Stage(3, "align", "對齊", 55, 65, ("aligned/scene_points.ply", "aligned/viewer_points.ply", "aligned/transform.json")),
    Stage(4, "layout", "格局辨識", 65, 85, ("layout/layout.json",)),
    Stage(5, "scene", "建模", 85, 100, ("scene/scene.glb", "scene/scene.json")),
]
STAGE_DIRS = {"frames": "frames", "recon": "recon", "align": "aligned", "layout": "layout", "scene": "scene"}

ProgressCB = Callable[[dict], None]

# friendly messages for errors seen in subprocess output
ERROR_HINTS = [
    ("CUDA out of memory", "GPU 記憶體不足：請減少影格數（MAX_FRAMES）或在 config.yaml 換一張空閒的 GPU（GPU_ID）。"),
    ("OutOfMemoryError", "GPU 記憶體不足：請減少影格數（MAX_FRAMES）或在 config.yaml 換一張空閒的 GPU（GPU_ID）。"),
    ("weights not found", "找不到模型權重：請先執行 scripts/download_models.py，並確認 MODEL_ROOT 設定。"),
    ("No CUDA GPUs are available", "找不到可用的 GPU：請確認 GPU_ID 與 nvidia-smi。"),
    ("CUDA driver", "CUDA 驅動有問題：請確認 nvidia-smi 能正常執行。"),
    ("No module named", "模型環境沒有安裝完整：請執行 scripts/setup_envs.sh，並確認 config.local.yaml 的 mapanything_python / spatiallm_python 指向正確的 env。"),
    ("No such file or directory", "找不到 env 的 python：請確認 config.local.yaml 的 mapanything_python / spatiallm_python。"),
]


def _python_cmd(spec: str) -> list[str]:
    return shlex.split(spec)


class JobRunner:
    def __init__(self, job_dir: str | Path, cfg: dict, progress: ProgressCB | None = None):
        self.dir = Path(job_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.progress_cb = progress
        self.log_path = self.dir / "log.txt"
        self.status = {"job_id": self.dir.name, "state": "queued", "stage": None, "stage_num": 0,
                       "stage_title": "", "progress": 0, "warnings": [], "error": None,
                       "timings": {}, "started": None, "finished": None}
        sp = self.dir / "status.json"
        if sp.exists():
            try:
                old = read_json(sp)
                self.status["timings"] = old.get("timings", {})
            except Exception:
                pass

    # ------------------------------------------------------------- logging ---
    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _update(self, **kw) -> None:
        self.status.update(kw)
        self.status["warnings"] = self._collect_warnings()
        write_json(self.dir / "status.json", self.status)
        if self.progress_cb:
            self.progress_cb(dict(self.status))

    def _collect_warnings(self) -> list[dict]:
        out, seen = [], set()
        for st in STAGES:
            p = self.dir / STAGE_DIRS[st.key] / "warnings.json"
            if p.exists():
                try:
                    for w in read_json(p):
                        k = (w.get("stage"), w.get("code"), w.get("message"))
                        if k not in seen:
                            seen.add(k)
                            out.append(w)
                except Exception:
                    pass
        return out

    # ---------------------------------------------------------- subprocess ---
    def _run_sub(self, cmd: list[str], what: str, pct_range: tuple[int, int]) -> None:
        self.log(f"$ {' '.join(shlex.quote(c) for c in cmd)}")
        env = offline_env(self.cfg)
        tail: list[str] = []
        try:
            proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
        except FileNotFoundError as e:
            raise PipelineError(f"{what} 無法啟動：找不到 {cmd[0]}。請確認 config.local.yaml 的 python 路徑（{e}）")
        with open(self.log_path, "a", encoding="utf-8") as f:
            for line in proc.stdout:  # stream into log.txt
                f.write(line)
                f.flush()
                tail = (tail + [line.rstrip()])[-40:]
        rc = proc.wait()
        if rc != 0:
            text = "\n".join(tail)
            hint = next((h for k, h in ERROR_HINTS if k in text), None)
            last = next((l for l in reversed(tail) if l.strip()), "")
            raise PipelineError(f"{what} 失敗（exit {rc}）。" + (hint or f"最後的訊息：{last[-300:]}"))

    def gpu_check(self) -> None:
        if not shutil.which("nvidia-smi"):
            self.log("nvidia-smi not found; skipping GPU check")
            return
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        except Exception as e:
            self.log(f"nvidia-smi failed: {e}")
            return
        self.log("nvidia-smi:\n" + out.strip())
        ids = [s.strip() for s in self.cfg["gpu_id"].split(",")]
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 4 and f[0] in ids:
                free_gb = (float(f[3]) - float(f[2])) / 1024
                if free_gb < float(self.cfg.get("min_free_gpu_mem_gb", 20)):
                    self.log(f"[warning] GPU {f[0]} has only {free_gb:.0f} GB free")
                    p = self.dir / "recon" / "warnings.json"
                    ws = read_json(p) if p.exists() else []
                    ws.append({"stage": "recon", "code": "gpu_busy",
                               "message": f"GPU {f[0]} 只剩 {free_gb:.0f} GB 可用記憶體，可能被其他服務佔用，處理會變慢或失敗。"})
                    write_json(p, ws)

    # --------------------------------------------------------------- stages ---
    def _done(self, st: Stage) -> bool:
        return all((self.dir / o).exists() for o in st.outputs)

    def stage_frames(self, inputs: list[str]) -> None:
        from . import frames
        if not inputs:
            raise PipelineError("沒有輸入檔案。")
        frames.run(inputs, str(self.dir / "frames"), self.cfg, log=self.log)

    def stage_recon(self) -> None:
        self.gpu_check()
        cmd = _python_cmd(self.cfg["mapanything_python"]) + [
            "-m", "pipeline.recon_mapanything",
            "--frames", str(self.dir / "frames"), "--out", str(self.dir / "recon"),
            "--model", model_dir(self.cfg, self.cfg["mapanything_model"]),
            "--conf-percentile", str(self.cfg.get("conf_percentile", 15)),
            "--max-points", str(self.cfg.get("recon_max_points", 6_000_000)),
        ]
        self._run_sub(cmd, "3D 重建（MapAnything）", (8, 55))

    def stage_align(self) -> None:
        from . import align
        align.run(str(self.dir / "recon"), str(self.dir / "aligned"), self.cfg, log=self.log)

    def stage_layout(self) -> None:
        from . import layout_spatiallm as L
        out = self.dir / "layout"
        out.mkdir(parents=True, exist_ok=True)
        extra = []
        raw = out / "spatiallm_raw.txt"
        if not raw.exists():
            cmd = _python_cmd(self.cfg["spatiallm_python"]) + [
                "-m", "pipeline.layout_spatiallm", "infer",
                "--points", str(self.dir / "aligned" / "scene_points.ply"),
                "--out", str(out),
                "--model", model_dir(self.cfg, self.cfg["spatiallm_model"]),
                "--detect-type", str(self.cfg.get("spatiallm_detect_type", "all")),
                "--seed", str(self.cfg.get("spatiallm_seed", 42)),
            ]
            try:
                self._run_sub(cmd, "格局辨識（SpatialLM）", (65, 85))
            except PipelineError as e:
                # keep going with the geometric fallback, but tell the user why
                self.log(f"[warning] SpatialLM failed: {e}")
                extra.append({"stage": "layout", "code": "spatiallm_failed",
                              "message": f"格局辨識模型執行失敗，已改用點雲估計外牆（不含家具）。原因：{e}"})
                raw.write_text("")
        L.postprocess(str(out), str(self.dir / "aligned"), self.cfg, log=self.log, extra_warnings=extra)

    def stage_scene(self) -> None:
        from . import scene_builder
        scene_builder.run(str(self.dir / "layout"), str(self.dir / "aligned"), str(self.dir / "scene"),
                          self.cfg, log=self.log)

    # ----------------------------------------------------------------- main ---
    def run(self, inputs: list[str] | None = None, from_stage: int = 1, to_stage: int = 5,
            force_from: int | None = None) -> dict:
        self._update(state="running", started=time.time(), error=None)
        self.log(f"=== job {self.dir.name}: stages {from_stage}-{to_stage} ===")
        t_all = time.time()
        try:
            for st in STAGES:
                if st.num < from_stage or st.num > to_stage:
                    continue
                forced = force_from is not None and st.num >= force_from
                if forced and st.key == "layout":
                    (self.dir / "layout" / "spatiallm_raw.txt").unlink(missing_ok=True)
                self._update(stage=st.key, stage_num=st.num, stage_title=st.title, progress=st.start)
                if self._done(st) and not forced:
                    self.log(f"--- stage {st.num} {st.key}: output exists, skipped")
                    continue
                if forced:  # clear the stage's warnings so they are re-generated
                    (self.dir / STAGE_DIRS[st.key] / "warnings.json").unlink(missing_ok=True)
                self.log(f"--- stage {st.num} {st.key} ---")
                t0 = time.time()
                if st.key == "frames":
                    self.stage_frames(inputs or [])
                else:
                    getattr(self, f"stage_{st.key}")()
                dt = time.time() - t0
                self.status["timings"][st.key] = round(dt, 1)
                self.log(f"--- stage {st.num} {st.key} done in {dt:.1f}s")
                self._update(progress=st.end)
            total = round(time.time() - t_all, 1)
            self.status["timings"]["total_this_run"] = total
            self.log(f"=== done in {total}s ===")
            self._update(state="done", stage="done", stage_title="完成", progress=100, finished=time.time())
        except PipelineError as e:
            self.log(f"ERROR: {e}")
            self._update(state="error", error=str(e), finished=time.time())
        except Exception as e:  # unexpected: keep the traceback in log.txt
            import traceback
            self.log("ERROR (unexpected):\n" + traceback.format_exc())
            self._update(state="error", error=f"內部錯誤：{type(e).__name__}: {e}（詳見 log.txt）",
                         finished=time.time())
        return self.status


def copy_inputs(files: list[str], job_dir: Path) -> list[str]:
    """Copy CLI inputs into runs/<id>/input/ keeping their order."""
    d = job_dir / "input"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for i, f in enumerate(files):
        dst = d / f"{i:03d}_{Path(f).name}"
        if not dst.exists():
            shutil.copy2(f, dst)
        out.append(str(dst))
    return out


def list_inputs(job_dir: Path) -> list[str]:
    d = job_dir / "input"
    return sorted(str(p) for p in d.iterdir()) if d.exists() else []
