"""Config loading: config.yaml < config.local.yaml < environment variables."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _cast(value: str, like):
    if isinstance(like, bool):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(like, int) and not isinstance(like, bool):
        return int(float(value))
    if isinstance(like, float):
        return float(value)
    return value


def load_config(path: str | os.PathLike | None = None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    cfg: dict = {}
    if path.exists():
        cfg.update(yaml.safe_load(path.read_text()) or {})
    local = path.with_name("config.local.yaml")
    if local.exists():
        cfg.update(yaml.safe_load(local.read_text()) or {})
    for key in list(cfg.keys()):
        env = os.environ.get(key.upper())
        if env is not None and env != "":
            cfg[key] = _cast(env, cfg[key])
    cfg["gpu_id"] = str(cfg.get("gpu_id", "0"))
    runs = Path(cfg.get("runs_dir", "runs"))
    cfg["runs_dir"] = str(runs if runs.is_absolute() else PROJECT_ROOT / runs)
    return cfg


def model_dir(cfg: dict, repo_or_path: str) -> str:
    """Local folder of a model: absolute paths are used as is, a HF repo id maps to
    <model_root>/models/<repo name> (where download_models.py put it)."""
    if os.path.isabs(repo_or_path):
        return repo_or_path
    return str(Path(cfg["model_root"]) / "models" / repo_or_path.split("/")[-1])


def offline_env(cfg: dict) -> dict:
    """Environment for the model subprocesses: caches under MODEL_ROOT, no network."""
    root = Path(cfg["model_root"])
    env = dict(os.environ)
    env.update(
        HF_HOME=str(root / "hf"),
        HF_HUB_CACHE=str(root / "hf" / "hub"),
        TORCH_HOME=str(root / "torch"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CUDA_VISIBLE_DEVICES=cfg["gpu_id"],
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONUNBUFFERED="1",
        PYTHON_COLORS="0",
        NO_COLOR="1",
        PYTHONPATH=os.pathsep.join(
            p for p in [str(PROJECT_ROOT), env.get("PYTHONPATH", "")] if p
        ),
    )
    return env
