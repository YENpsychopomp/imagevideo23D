#!/usr/bin/env python
"""Model-free self test (runs on any machine, `app` env).

Builds a synthetic 4-room apartment and writes two job folders:
  runs/_selftest_align/recon/   points.ply + cameras.json, randomly tilted / rotated / scaled
                                -> exercises stage 3 (floor, Manhattan, ceiling rescale)
  runs/_selftest_layout/aligned + layout/spatiallm_raw.txt in SpatialLM's language format
                                -> exercises stage 4 post-processing and stage 5

then runs stages 3-5 through the normal runner. No model is loaded.
    python scripts/selftest_synthetic.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.common import write_json, write_ply  # noqa: E402
from pipeline.config import load_config  # noqa: E402
from pipeline.runner import JobRunner  # noqa: E402

CEIL = 2.7
# walls (ax, ay, bx, by)
WALLS = [
    (0, 0, 8, 0), (8, 0, 8, 6), (8, 6, 0, 6), (0, 6, 0, 0),      # outer
    (4.5, 0, 4.5, 6), (0, 3, 4.5, 3), (2.5, 3, 2.5, 6),          # inner
]
DOORS = [(4, 4.5, 1.5, 0.9), (4, 4.5, 4.6, 0.9), (5, 1.3, 3.0, 0.8), (1, 8, 5.0, 1.0)]  # (wall, x, y, w)
WINDOWS = [(0, 2.0, 0, 1.4), (0, 6.5, 0, 2.0), (2, 6.0, 6, 1.6), (3, 0, 1.5, 1.2)]
OBJECTS = [  # class, x, y, z, yaw, sx, sy, sz
    ("bed", 1.2, 1.5, 0.3, 0.0, 2.0, 1.6, 0.6),
    ("nightstand", 0.3, 2.65, 0.25, 0.0, 0.45, 0.4, 0.5),
    ("wardrobe", 3.4, 0.33, 1.1, 0.0, 1.8, 0.6, 2.2),
    ("toilet", 0.45, 5.45, 0.4, 0.0, 0.4, 0.7, 0.8),
    ("tub", 1.2, 3.45, 0.3, 0.0, 1.6, 0.75, 0.6),
    ("hand_sink", 2.0, 5.7, 0.45, 0.0, 0.6, 0.45, 0.9),
    ("washing_machine", 2.05, 4.0, 0.42, 0.0, 0.6, 0.6, 0.85),
    ("refrigerator", 4.1, 5.6, 0.9, 0.0, 0.7, 0.7, 1.8),
    ("gas_stove", 3.25, 5.7, 0.45, 0.0, 0.9, 0.6, 0.9),
    ("cupboard", 3.0, 3.4, 0.45, 0.0, 1.2, 0.6, 0.9),
    ("sofa", 6.2, 0.55, 0.4, 0.0, 2.2, 0.9, 0.8),
    ("coffee_table", 6.2, 1.8, 0.2, 0.0, 1.1, 0.6, 0.4),
    ("tv_cabinet", 6.2, 5.75, 0.25, 0.0, 1.8, 0.45, 0.5),
    ("tv", 6.2, 5.9, 1.05, 0.0, 1.4, 0.08, 0.8),
    ("dining_table", 7.0, 3.6, 0.38, 0.0, 1.4, 0.8, 0.76),
    ("dining_chair", 6.6, 3.0, 0.45, 0.0, 0.45, 0.45, 0.9),
    ("dining_chair", 7.4, 3.0, 0.45, 0.0, 0.45, 0.45, 0.9),
    ("plants", 7.6, 0.4, 0.5, 0.0, 0.5, 0.5, 1.0),
    ("air_conditioner", 5.5, 5.85, 2.35, 0.0, 0.9, 0.25, 0.3),
    ("carpet", 6.2, 1.6, 0.01, 0.0, 2.4, 1.8, 0.02),
]


def layout_text() -> str:
    lines = []
    for i, (ax, ay, bx, by) in enumerate(WALLS):
        lines.append(f"wall_{i}=Wall({ax},{ay},0.0,{bx},{by},0.0,{CEIL},0.0)")
    for i, (w, x, y, wd) in enumerate(DOORS):
        lines.append(f"door_{i}=Door(wall_{w},{x},{y},1.0,{wd},2.0)")
    for i, (w, x, y, wd) in enumerate(WINDOWS):
        lines.append(f"window_{i}=Window(wall_{w},{x},{y},1.5,{wd},1.2)")
    for i, o in enumerate(OBJECTS):
        lines.append(f"bbox_{i}=Bbox({o[0]},{','.join(str(v) for v in o[1:])})")
    return "\n".join(lines)


def sample_box(rng, c, s, n, yaw=0.0):
    p = (rng.random((n, 3)) - 0.5) * s
    face = rng.integers(0, 3, n)
    sign = rng.choice([-0.5, 0.5], n)
    p[np.arange(n), face] = sign * np.asarray(s)[face]
    c_, s_ = np.cos(yaw), np.sin(yaw)
    p[:, :2] = p[:, :2] @ np.array([[c_, s_], [-s_, c_]])
    return p + c


def synthetic_cloud(seed=0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pts, cols = [], []
    def add(p, col):
        pts.append(p)
        cols.append(np.tile(col, (len(p), 1)) + rng.normal(0, 8, (len(p), 3)))
    floor = rng.random((150000, 3)) * [8, 6, 0]
    add(floor, [170, 150, 125])
    ceil = rng.random((60000, 3)) * [8, 6, 0] + [0, 0, CEIL]
    add(ceil, [235, 235, 232])
    for ax, ay, bx, by in WALLS:
        L = np.hypot(bx - ax, by - ay)
        n = int(L * 6000)
        t = rng.random(n)
        z = rng.random(n) * CEIL
        xy = np.stack([ax + (bx - ax) * t, ay + (by - ay) * t], 1)
        nrm = np.array([-(by - ay), bx - ax]) / L
        xy += nrm * rng.choice([-0.06, 0.06], n)[:, None]
        add(np.column_stack([xy, z]), [225, 222, 215])
    for o in OBJECTS:
        add(sample_box(rng, o[1:4], o[5:8], 4000, o[4]), [120, 120, 125])
    P = np.concatenate(pts) + rng.normal(0, 0.008, (sum(len(p) for p in pts), 3))
    C = np.clip(np.concatenate(cols), 0, 255).astype(np.uint8)
    return P, C


def cameras_zup(n=12):
    cams = []
    for k in range(n):
        pos = np.array([1 + 6 * (k / n), 1.5 + (k % 3), 1.5])
        a = 2 * np.pi * k / n
        f = np.array([np.cos(a), np.sin(a), 0.0])
        y = np.array([0, 0, -1.0])
        x = np.cross(y, f)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, y, f])
        T[:3, 3] = pos
        cams.append(T)
    return cams


def main() -> int:
    cfg = load_config()
    runs = Path(cfg["runs_dir"])
    P, C = synthetic_cloud()

    # ---- job A: stage 3 on a randomly transformed "MapAnything" output ----
    ja = runs / "_selftest_align"
    shutil.rmtree(ja, ignore_errors=True)
    rng = np.random.default_rng(1)
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_euler("xyz", [95, 7, 33], degrees=True).as_matrix()  # z-up -> roughly y-down camera world
    s, t = 0.6, np.array([0.3, -1.2, 2.0])
    Pt = (P @ R.T) * s + t
    write_ply(ja / "recon" / "points.ply", Pt, C)
    cams = []
    for T in cameras_zup():
        T2 = np.eye(4)
        T2[:3, :3] = R @ T[:3, :3]
        T2[:3, 3] = R @ T[:3, 3] * s + t
        cams.append({"file": "x.jpg", "camera_pose": T2.tolist(), "intrinsics": np.eye(3).tolist(),
                     "image_size": [518, 392], "metric_scaling_factor": 1.0})
    write_json(ja / "recon" / "cameras.json", {"cameras": cams})
    sa = JobRunner(ja, cfg).run(from_stage=3, to_stage=3)
    print("align job:", sa["state"], sa["error"], [w["code"] for w in sa["warnings"]])
    from pipeline.common import read_json
    tr = read_json(ja / "aligned" / "transform.json")
    print("  ceiling", round(tr["ceiling_height"], 2), "scale", round(tr["scale"], 3),
          "floor", tr["floor_found"], "manhattan", round(tr["manhattan_angle_deg"], 2))

    # ---- job B: stage 4 post-processing + stage 5 -------------------------
    jb = runs / "_selftest_layout"
    shutil.rmtree(jb, ignore_errors=True)
    write_ply(jb / "aligned" / "scene_points.ply", P, C)
    write_ply(jb / "aligned" / "viewer_points.ply", P[::3], C[::3])
    write_json(jb / "aligned" / "transform.json", {"ceiling_height": CEIL, "scale": 1.0})
    (jb / "layout").mkdir(parents=True, exist_ok=True)
    (jb / "layout" / "spatiallm_raw.txt").write_text(layout_text())
    sb = JobRunner(jb, cfg).run(from_stage=4, to_stage=5)
    print("layout+scene job:", sb["state"], sb["error"], [w["code"] for w in sb["warnings"]])

    # ---- job C: fallback walls (SpatialLM produced no walls) --------------
    jc = runs / "_selftest_fallback"
    shutil.rmtree(jc, ignore_errors=True)
    shutil.copytree(jb / "aligned", jc / "aligned")
    (jc / "layout").mkdir(parents=True)
    (jc / "layout" / "spatiallm_raw.txt").write_text(
        "\n".join(l for l in layout_text().splitlines() if l.startswith("bbox")))
    sc = JobRunner(jc, cfg).run(from_stage=4, to_stage=5)
    print("fallback job:", sc["state"], sc["error"], [w["code"] for w in sc["warnings"]])
    ok = all(s["state"] == "done" for s in (sa, sb, sc))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
