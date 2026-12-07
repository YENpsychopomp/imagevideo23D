#!/usr/bin/env python
"""Download weights + test set into MODEL_ROOT (default /data/innoconnect). Needs network;
run once on the target machine (app env). Runtime never downloads anything.

    python scripts/download_models.py            # MapAnything (apache) + SpatialLM1.1-Qwen-0.5B + Testset
    python scripts/download_models.py --nc       # also facebook/map-anything (CC-BY-NC, research only)
    python scripts/download_models.py --skip-testset --skip-warmup

Layout:
    <root>/models/map-anything-apache/        snapshot_download(local_dir=...)
    <root>/models/SpatialLM1.1-Qwen-0.5B/
    <root>/datasets/SpatialLM-Testset/
    <root>/hf/      HF_HOME
    <root>/torch/   TORCH_HOME (torch.hub: facebookresearch/dinov2 code used by MapAnything's encoder)
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.config import load_config, model_dir  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", action="store_true", help="also download facebook/map-anything (CC-BY-NC)")
    ap.add_argument("--skip-testset", action="store_true")
    ap.add_argument("--skip-warmup", action="store_true", help="don't pre-fill the torch.hub cache")
    args = ap.parse_args()

    cfg = load_config()
    root = Path(cfg["model_root"])
    for sub in ("models", "hf", "torch", "datasets"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    # every cache goes under MODEL_ROOT, never ~/.cache
    os.environ["HF_HOME"] = str(root / "hf")
    os.environ["HF_HUB_CACHE"] = str(root / "hf" / "hub")
    os.environ["TORCH_HOME"] = str(root / "torch")
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import snapshot_download

    repos = [cfg["mapanything_model"], cfg["spatiallm_model"]]
    if args.nc and "facebook/map-anything" not in repos:
        repos.append("facebook/map-anything")
    for repo in repos:
        dst = model_dir(cfg, repo)
        print(f"==> {repo} -> {dst}", flush=True)
        snapshot_download(repo_id=repo, local_dir=dst)

    if not args.skip_testset:
        dst = root / "datasets" / "SpatialLM-Testset"
        print(f"==> manycore-research/SpatialLM-Testset -> {dst}", flush=True)
        snapshot_download(repo_id="manycore-research/SpatialLM-Testset", repo_type="dataset", local_dir=str(dst))

    if not args.skip_warmup:
        # MapAnything builds its DINOv2 encoder with torch.hub.load("facebookresearch/dinov2", ...)
        # (uniception). Loading the model once here, online, caches that code under TORCH_HOME/hub.
        py = shlex.split(cfg["mapanything_python"])
        code = ("import sys; from mapanything.models import MapAnything; "
                "MapAnything.from_pretrained(sys.argv[1]); print('torch.hub cache warmed')")
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        print(f"==> warming torch.hub cache with {py[0]}", flush=True)
        r = subprocess.run(py + ["-c", code, model_dir(cfg, cfg["mapanything_model"])], env=env)
        if r.returncode != 0:
            print("warm-up failed: is mapanything_python set (config.local.yaml)?", file=sys.stderr)
            return 1
        hub = root / "torch" / "hub"
        print("torch hub contents:", sorted(p.name for p in hub.iterdir()) if hub.exists() else "(none)")

    home_cache = [Path.home() / ".cache" / "huggingface", Path.home() / ".cache" / "torch"]
    leaked = [str(p) for p in home_cache if p.exists()]
    if leaked:
        print(f"note: {leaked} exist(s); this run wrote to {root}, check those are older leftovers.")
    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
