"""Refuse to start on a GPU that another service is already using (shared servers).

Standard library only (used by the app env, the CLI and check_offline.py).
"""
from __future__ import annotations

import shutil
import subprocess


def query_gpus() -> list[dict] | None:
    """[{index, name, used_gb, total_gb, free_gb}] from nvidia-smi, or None if unavailable."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    if out.returncode != 0:
        return None
    gpus = []
    for line in out.stdout.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 4:
            continue
        try:
            used, total = float(f[2]) / 1024, float(f[3]) / 1024
        except ValueError:
            continue
        gpus.append({"index": f[0], "name": f[1], "used_gb": used, "total_gb": total,
                     "free_gb": total - used})
    return gpus


def check_gpu(cfg: dict) -> tuple[bool, str]:
    """(ok, message). Not ok when a configured GPU has less than min_free_gpu_mem_gb free.
    Without nvidia-smi the check passes (nothing to protect / CPU dev machine)."""
    need = float(cfg.get("min_free_gpu_mem_gb", 20))
    gpus = query_gpus()
    if gpus is None:
        return True, "nvidia-smi not available; GPU check skipped"
    table = "\n".join(f"  GPU {g['index']}: {g['free_gb']:.0f} / {g['total_gb']:.0f} GB free  ({g['name']})"
                      for g in gpus)
    by_id = {g["index"]: g for g in gpus}
    ids = [s.strip() for s in str(cfg["gpu_id"]).split(",") if s.strip()]
    busy = []
    for i in ids:
        g = by_id.get(i)
        if g is None:
            return False, f"GPU_ID={i} 不存在。目前的 GPU：\n{table}"
        if g["free_gb"] < need:
            busy.append(g)
    if busy:
        # most free memory first: that card is the least likely to be taken mid-job
        free = [g["index"] for g in sorted(gpus, key=lambda g: -g["free_gb"]) if g["free_gb"] >= need]
        hint = (f"可改用：GPU_ID={free[0]}（空閒的有 {', '.join(free)}）" if free
                else "目前沒有空閒的 GPU，請稍後再試")
        b = busy[0]
        return False, (f"GPU {b['index']} 只剩 {b['free_gb']:.0f} GB 可用（需要 {need:.0f} GB），"
                       f"可能正被其他服務使用；為了不影響它，已停止處理。{hint}。\n{table}")
    return True, "GPU check ok:\n" + table
