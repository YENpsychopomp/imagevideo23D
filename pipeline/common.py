"""Small helpers shared by the stages (stdlib + numpy only, usable in every env)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


class PipelineError(RuntimeError):
    """Error with a message meant for the end user (shown in the web page)."""


# ---------------------------------------------------------------- warnings ---
def write_warnings(stage_dir: str | os.PathLike, warnings: list[dict]) -> None:
    Path(stage_dir).mkdir(parents=True, exist_ok=True)
    (Path(stage_dir) / "warnings.json").write_text(
        json.dumps(warnings, ensure_ascii=False, indent=2)
    )


def warn(warnings: list, stage: str, code: str, message: str, log=None) -> None:
    warnings.append({"stage": stage, "code": code, "message": message})
    if log:
        log(f"[warning] {message}")


def read_json(path) -> dict | list:
    return json.loads(Path(path).read_text())


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_np_default))


def _np_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


# --------------------------------------------------------------------- PLY ---
def write_ply(path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    """Binary little-endian PLY with float xyz and optional uchar rgb (0-255)."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    n = len(points)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if colors is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.empty(n, dtype=fields)
    arr["x"], arr["y"], arr["z"] = points[:, 0], points[:, 1], points[:, 2]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
              "property float x", "property float y", "property float z"]
    if colors is not None:
        c = np.asarray(colors)
        if c.dtype != np.uint8:
            c = np.clip(c * (255.0 if c.max() <= 1.0 + 1e-6 else 1.0), 0, 255).astype(np.uint8)
        arr["red"], arr["green"], arr["blue"] = c[:, 0], c[:, 1], c[:, 2]
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(arr.tobytes())


def stage_logger(log_path: str | os.PathLike | None):
    """Returns log(msg): prints and appends to log.txt (if given)."""
    def log(msg: str) -> None:
        print(msg, flush=True)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
    return log
