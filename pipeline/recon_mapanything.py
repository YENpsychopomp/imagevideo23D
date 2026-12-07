"""Stage 2: frames -> recon/points.ply + recon/cameras.json   (env: mapanything)

Run as a subprocess by the pipeline runner:

    <mapanything python> -m pipeline.recon_mapanything --frames runs/x/frames \
        --out runs/x/recon --model /data/innoconnect/models/map-anything-apache

Written against third_party/map-anything README ("Image-Only Inference") and
scripts/demo_images_only_inference.py:
    model = MapAnything.from_pretrained(<dir>).to(device)
    views = load_images(list_of_paths)
    preds = model.infer(views, memory_efficient_inference=..., ...)
    pred["pts3d"] (B,H,W,3 world), pred["mask"] (B,H,W,1), pred["img_no_norm"] (B,H,W,3 in [0,1]),
    pred["camera_poses"] (B,4,4 OpenCV cam2world), pred["intrinsics"] (B,3,3),
    pred["metric_scaling_factor"] (B,)
Only stdlib / numpy / torch / mapanything are imported here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.common import write_json, write_ply, write_warnings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="local folder of the MapAnything weights")
    ap.add_argument("--conf-percentile", type=float, default=15)
    ap.add_argument("--max-points", type=int, default=6_000_000)
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    import torch

    from pipeline.offline_hub import force_local_torch_hub
    force_local_torch_hub()  # DINOv2 code from TORCH_HOME/hub, no GitHub request
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    warnings: list[dict] = []

    manifest = json.loads((Path(args.frames) / "manifest.json").read_text())
    paths = [str(Path(args.frames) / f["file"]) for f in manifest["frames"]]
    if not paths:
        print("no frames", file=sys.stderr)
        return 2
    if not Path(args.model).is_dir():
        print(f"MapAnything weights not found at {args.model} (run scripts/download_models.py)", file=sys.stderr)
        return 3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[warning] CUDA not available - running MapAnything on CPU (very slow)", flush=True)
    t0 = time.time()
    model = MapAnything.from_pretrained(args.model).to(device)
    model.eval()
    print(f"model loaded in {time.time() - t0:.1f}s on {device}", flush=True)

    views = load_images(paths)  # list or single image path both supported (single view OK)
    print(f"loaded {len(views)} views", flush=True)

    t0 = time.time()
    with torch.no_grad():
        preds = model.infer(
            views,
            memory_efficient_inference=True,
            use_amp=not args.no_amp and device == "cuda",
            amp_dtype="bf16",
            apply_mask=True,
            mask_edges=True,
            apply_confidence_mask=True,
            confidence_percentile=args.conf_percentile,
        )
    print(f"inference done in {time.time() - t0:.1f}s", flush=True)

    all_pts, all_cols, cams = [], [], []
    for i, pred in enumerate(preds):
        pts = pred["pts3d"][0].float().cpu().numpy()                    # (H, W, 3)
        mask = pred["mask"][0].squeeze(-1).cpu().numpy().astype(bool)   # (H, W)
        img = pred["img_no_norm"][0].float().cpu().numpy()              # (H, W, 3) [0,1]
        valid = mask & np.isfinite(pts).all(-1)
        all_pts.append(pts[valid])
        all_cols.append((np.clip(img[valid], 0, 1) * 255).astype(np.uint8))
        msf = pred.get("metric_scaling_factor")
        cams.append({
            "file": manifest["frames"][i]["file"],
            "camera_pose": pred["camera_poses"][0].float().cpu().numpy().tolist(),  # OpenCV cam2world
            "intrinsics": pred["intrinsics"][0].float().cpu().numpy().tolist(),
            "image_size": [int(img.shape[1]), int(img.shape[0])],                 # W, H of model input
            "metric_scaling_factor": float(msf.reshape(-1)[0]) if msf is not None else None,
            "valid_points": int(valid.sum()),
        })

    pts = np.concatenate(all_pts) if all_pts else np.zeros((0, 3), np.float32)
    cols = np.concatenate(all_cols) if all_cols else np.zeros((0, 3), np.uint8)
    if len(pts) == 0:
        print("MapAnything returned no valid points", file=sys.stderr)
        return 4
    if len(pts) > args.max_points:
        sel = np.random.default_rng(0).choice(len(pts), args.max_points, replace=False)
        pts, cols = pts[sel], cols[sel]
        print(f"subsampled fused cloud to {args.max_points} points", flush=True)

    write_ply(out / "points.ply", pts, cols)
    write_json(out / "cameras.json", {"convention": "OpenCV cam2world (+X right, +Y down, +Z forward)",
                                      "units": "meters", "cameras": cams})
    write_warnings(out, warnings)
    print(f"wrote {len(pts)} points, {len(cams)} cameras", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
