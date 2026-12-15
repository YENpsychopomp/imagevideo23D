"""Stage 4: aligned/scene_points.ply -> layout/spatiallm_raw.txt + layout/layout.json

Two halves:
  * `python -m pipeline.layout_spatiallm infer ...`  runs in the **spatiallm** env and
    follows third_party/SpatialLM/inference.py exactly (same model loading, cleanup_pcd,
    preprocess_point_cloud, generate_layout, layout.translate(min_extent)); writes the
    language string to spatiallm_raw.txt.
  * `postprocess()` runs in the **app** env: parses the raw text with the repo's own
    `spatiallm.layout.layout.Layout` class (loaded without importing torch), snaps walls,
    maps categories and falls back to geometric walls when no wall was predicted.
"""
from __future__ import annotations

import argparse
import importlib
import os
import re
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.common import PipelineError, read_json, warn, write_json, write_warnings  # noqa: E402

DEFAULT_REPO = Path(__file__).resolve().parent.parent / "third_party" / "SpatialLM"


# =========================================================== spatiallm env ===
def infer_main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True, help="output folder (layout/)")
    ap.add_argument("--model", required=True, help="local folder of SpatialLM weights")
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument("--detect-type", default="all", choices=["all", "arch", "object"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--inference-dtype", default="bfloat16")
    args = ap.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, args.repo)
    import time

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import inference as sl_inf  # third_party/SpatialLM/inference.py (registers nothing itself)
    from spatiallm import Layout  # registers spatiallm_qwen / spatiallm_llama with AutoModel
    from spatiallm.pcd import cleanup_pcd, get_points_and_colors, load_o3d_pcd

    if not Path(args.model).is_dir():
        print(f"SpatialLM weights not found at {args.model} (run scripts/download_models.py)", file=sys.stderr)
        return 3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.inference_dtype), local_files_only=True)
    model.to("cuda")
    model.set_point_backbone_dtype(torch.float32)
    model.eval()
    print(f"SpatialLM loaded in {time.time() - t0:.1f}s", flush=True)

    num_bins = model.config.point_config["num_bins"]
    point_cloud = load_o3d_pcd(args.points)
    grid_size = Layout.get_grid_size(num_bins)
    point_cloud = cleanup_pcd(point_cloud, voxel_size=grid_size)
    points, colors = get_points_and_colors(point_cloud)
    min_extent = np.min(points, axis=0)
    input_pcd = sl_inf.preprocess_point_cloud(points, colors, grid_size, num_bins)

    t0 = time.time()
    layout = sl_inf.generate_layout(
        model, input_pcd, tokenizer, str(Path(args.repo) / "code_template.txt"),
        top_k=args.top_k, top_p=args.top_p, temperature=args.temperature,
        num_beams=1, seed=args.seed, detect_type=args.detect_type, categories=[],
    )
    layout.translate(min_extent)
    (out / "spatiallm_raw.txt").write_text(layout.to_language_string())
    print(f"SpatialLM generation done in {time.time() - t0:.1f}s: {len(layout.walls)} walls, "
          f"{len(layout.doors)} doors, {len(layout.windows)} windows, {len(layout.bboxes)} boxes", flush=True)
    return 0


# ================================================================= app env ===
def load_repo_layout(repo: str | os.PathLike = DEFAULT_REPO):
    """Import spatiallm.layout.layout.Layout without running spatiallm/__init__.py
    (which imports torch / transformers)."""
    if "spatiallm.layout.layout" in sys.modules:
        return sys.modules["spatiallm.layout.layout"].Layout
    pkg_dir = Path(repo) / "spatiallm"
    if "spatiallm" not in sys.modules:
        stub = types.ModuleType("spatiallm")
        stub.__path__ = [str(pkg_dir)]
        sys.modules["spatiallm"] = stub
    return importlib.import_module("spatiallm.layout.layout").Layout


def repo_categories(repo: str | os.PathLike = DEFAULT_REPO) -> list[str]:
    """The 59 object categories listed in SpatialLM's inference.py (--category choices)."""
    src = (Path(repo) / "inference.py").read_text()
    m = re.search(r'"--category".*?choices=\[(.*?)\]', src, re.S)
    return re.findall(r'"([^"]+)"', m.group(1)) if m else []


def parse_layout_text(text: str, repo=DEFAULT_REPO) -> dict:
    Layout = load_repo_layout(repo)
    lay = Layout(text)
    walls = [{"id": w.id, "a": [w.ax, w.ay, w.az], "b": [w.bx, w.by, w.bz],
              "height": w.height, "thickness": w.thickness} for w in lay.walls]
    def fx(f, kind):
        return {"id": f.id, "kind": kind, "wall_id": f.wall_id,
                "center": [f.position_x, f.position_y, f.position_z],
                "width": f.width, "height": f.height}
    return {
        "walls": walls,
        "doors": [fx(d, "door") for d in lay.doors],
        "windows": [fx(w, "window") for w in lay.windows],
        "objects": [{"id": b.id, "category": b.class_name,
                     "center": [b.position_x, b.position_y, b.position_z],
                     "size": [b.scale_x, b.scale_y, b.scale_z], "yaw": b.angle_z} for b in lay.bboxes],
    }


# ------------------------------------------------------------- wall cleanup ---
def _orient(a, b) -> str:
    dx, dy = np.abs(np.asarray(b) - np.asarray(a))
    if dx < 1e-9 and dy < 1e-9:
        return "P"
    ang = np.degrees(np.arctan2(dy, dx))
    return "H" if ang < 4 else ("V" if ang > 86 else "D")


def _merge_double_walls(ends: np.ndarray, orient: list[str], nw: int, max_gap: float,
                        log=print) -> dict[int, int]:
    """SpatialLM sometimes returns the two faces of one thick wall as two parallel walls
    (e.g. 30 cm apart between a bedroom and a bathroom). Merge parallel axis-aligned walls
    closer than `max_gap` that overlap by at least half of the shorter one: the first one
    moves to the middle line and spans both, the second is absorbed. Endpoints of other
    walls that ended on either line are moved onto the middle line (a short connector
    between the two then collapses and is dropped later). Works in place on `ends`.
    Returns {absorbed wall index: keeper wall index}."""
    absorbed: dict[int, int] = {}
    for i in range(nw):
        if i in absorbed or orient[i] not in ("H", "V"):
            continue
        for j in range(i + 1, nw):
            if j in absorbed or orient[j] != orient[i]:
                continue
            ax = 1 if orient[i] == "H" else 0  # the constant coordinate
            al = 1 - ax                         # the coordinate along the wall
            ci, cj = ends[i, ax], ends[j, ax]
            gap = abs(ci - cj)
            if not (0.03 < gap <= max_gap):
                continue
            i0, i1 = sorted((ends[i, al], ends[i + nw, al]))
            j0, j1 = sorted((ends[j, al], ends[j + nw, al]))
            overlap = min(i1, j1) - max(i0, j0)
            if overlap < 0.5 * min(i1 - i0, j1 - j0):
                continue
            mid, lo, hi = (ci + cj) / 2, min(i0, j0), max(i1, j1)
            for k in range(2 * nw):
                if k % nw in (i, j):
                    continue
                if lo - 0.1 <= ends[k, al] <= hi + 0.1 and min(abs(ends[k, ax] - ci), abs(ends[k, ax] - cj)) < 0.03:
                    ends[k, ax] = mid
            ends[i, ax] = ends[i + nw, ax] = mid
            ends[i, al], ends[i + nw, al] = lo, hi
            absorbed[j] = i
            log(f"walls: merged parallel walls {i} and {j} ({gap * 100:.0f} cm apart) into one")
            break
    return absorbed


def snap_walls(walls: list[dict], openings: list[dict], snap: float = 0.10, log=print,
               double_gap: float = 0.35):
    """Straighten near-axis walls, merge double walls (two faces of one thick wall),
    merge wall endpoints closer than `snap` (union-find), drop degenerate / duplicate
    walls and remap openings."""
    if not walls:
        return walls, openings
    nw = len(walls)
    ends = np.array([w["a"][:2] for w in walls] + [w["b"][:2] for w in walls], float)
    orient = []
    for k in range(nw):  # 1) straighten (the cloud is Manhattan-aligned)
        a, b = ends[k], ends[k + nw]
        o = _orient(a, b)
        if o == "H":
            a[1] = b[1] = (a[1] + b[1]) / 2
        elif o == "V":
            a[0] = b[0] = (a[0] + b[0]) / 2
        orient.append(o)
    absorbed = _merge_double_walls(ends, orient, nw, double_gap, log) if double_gap > 0 else {}
    orient = orient + orient

    parent = list(range(2 * nw))  # 2) union-find on endpoints

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    d = np.linalg.norm(ends[:, None] - ends[None], axis=-1)
    for i in range(2 * nw):
        for j in range(i + 1, 2 * nw):
            if d[i, j] < snap:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(2 * nw):
        groups.setdefault(find(i), []).append(i)
    snapped = ends.copy()
    for idx in groups.values():
        # x comes from vertical walls, y from horizontal walls -> joints stay square
        xs = [ends[i, 0] for i in idx if orient[i] == "V"] or [ends[i, 0] for i in idx]
        ys = [ends[i, 1] for i in idx if orient[i] == "H"] or [ends[i, 1] for i in idx]
        snapped[idx] = [np.mean(xs), np.mean(ys)]

    kept, remap = [], {}
    for k, w in enumerate(walls):  # 3) drop degenerate / duplicates
        if k in absorbed:
            continue
        a, b = snapped[k].copy(), snapped[k + nw].copy()
        if np.linalg.norm(b - a) < 0.05:
            continue
        key = tuple(sorted([tuple(np.round(a, 2)), tuple(np.round(b, 2))]))
        dup = next((kw for kw in kept if kw["_key"] == key), None)
        if dup is None:
            dup = next((kw for kw in kept if _collinear_overlap(kw, a, b) > 0.8), None)
        if dup is not None:
            remap[w["id"]] = dup["id"]
            continue
        nw_ = dict(w)
        nw_["a"] = [float(a[0]), float(a[1]), w["a"][2]]
        nw_["b"] = [float(b[0]), float(b[1]), w["b"][2]]
        nw_["_key"] = key
        kept.append(nw_)
        remap[w["id"]] = w["id"]
    for w in kept:
        w.pop("_key", None)
    for j, i in absorbed.items():  # openings of an absorbed wall go to its keeper
        if walls[i]["id"] in remap:
            remap[walls[j]["id"]] = remap[walls[i]["id"]]
    ops = [dict(o, wall_id=remap[o["wall_id"]]) for o in openings if o["wall_id"] in remap]
    log(f"walls: {nw} -> {len(kept)} after snapping/dedup")
    return kept, ops


def _collinear_overlap(w: dict, a, b) -> float:
    """Fraction of the shorter of two segments overlapped by the other, if collinear (<5 cm)."""
    p, q = np.array(w["a"][:2]), np.array(w["b"][:2])
    u = q - p
    L = np.linalg.norm(u)
    if L < 1e-6:
        return 0.0
    u /= L
    nrm = np.array([-u[1], u[0]])
    if abs(np.dot(a - p, nrm)) > 0.05 or abs(np.dot(b - p, nrm)) > 0.05:
        return 0.0
    s1, s2 = sorted([np.dot(a - p, u), np.dot(b - p, u)])
    ov = max(0.0, min(L, s2) - max(0.0, s1))
    return ov / max(min(L, s2 - s1), 1e-6)


# ---------------------------------------------------------- fallback walls ---
def rectilinear_outline(poly_xy: np.ndarray) -> np.ndarray:
    """Snap a simplified closed polygon's edges to 0 / 90 deg."""
    pts = np.asarray(poly_xy, float)
    n = len(pts)
    if n < 3:
        return pts
    edges = []  # (label, coordinate)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        dx, dy = b - a
        if abs(dx) >= abs(dy):
            edges.append(["H", (a[1] + b[1]) / 2, abs(dx)])
        else:
            edges.append(["V", (a[0] + b[0]) / 2, abs(dy)])
    # merge consecutive edges with the same orientation (length weighted)
    merged = True
    while merged and len(edges) > 1:
        merged = False
        for i in range(len(edges)):
            j = (i + 1) % len(edges)
            if i != j and edges[i][0] == edges[j][0]:
                L = edges[i][2] + edges[j][2]
                c = (edges[i][1] * edges[i][2] + edges[j][1] * edges[j][2]) / max(L, 1e-9)
                edges[i] = [edges[i][0], c, L]
                edges.pop(j)
                merged = True
                break
    if len(edges) < 4:
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    out = []
    for i in range(len(edges)):
        e, f = edges[i - 1], edges[i]
        if e[0] == "V":
            out.append([e[1], f[1]])
        else:
            out.append([f[1], e[1]])
    return np.array(out)


def occupancy_outline(xy: np.ndarray, res: float = 0.05, close_m: float = 0.3) -> np.ndarray | None:
    """Outer contour (a concave hull on a grid) of 2D points, simplified by
    Douglas-Peucker with `res` tolerance. Returns Nx2 world coordinates."""
    import cv2
    if len(xy) < 10:
        return None
    lo = xy.min(0) - 0.5
    ij = np.floor((xy - lo) / res).astype(int)
    W, H = ij.max(0) + 2
    grid = np.zeros((H, W), np.uint8)
    grid[ij[:, 1], ij[:, 0]] = 255
    k = max(3, int(round(close_m / res)) | 1)
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)  # 1 cell = 5 cm tolerance
    return (c + 0.5) * res + lo


def fallback_walls(points: np.ndarray, ceiling: float, log=print) -> list[dict]:
    band = points[(points[:, 2] > 0.3) & (points[:, 2] < 2.0)]
    outline = occupancy_outline(band[:, :2])
    if outline is None:
        return []
    rect = rectilinear_outline(outline)
    walls = []
    for i in range(len(rect)):
        a, b = rect[i], rect[(i + 1) % len(rect)]
        if np.linalg.norm(b - a) < 0.1:
            continue
        walls.append({"id": len(walls), "a": [float(a[0]), float(a[1]), 0.0],
                      "b": [float(b[0]), float(b[1]), 0.0], "height": float(ceiling),
                      "thickness": 0.0, "source": "geometry"})
    log(f"fallback: {len(walls)} walls from point-cloud outline")
    return walls


# ---------------------------------------------------------- postprocessing ---
def postprocess(layout_dir: str, aligned_dir: str, cfg: dict, log=print,
                repo=DEFAULT_REPO, extra_warnings: list | None = None) -> dict:
    from .furniture import category_to_type
    import open3d as o3d

    out = Path(layout_dir)
    warnings: list[dict] = list(extra_warnings or [])
    raw_path = out / "spatiallm_raw.txt"
    raw = raw_path.read_text() if raw_path.exists() else ""
    lay = parse_layout_text(raw, repo)
    log(f"parsed: {len(lay['walls'])} walls, {len(lay['doors'])} doors, "
        f"{len(lay['windows'])} windows, {len(lay['objects'])} objects")

    ceiling = float(cfg.get("default_ceiling", 2.7))
    tpath = Path(aligned_dir) / "transform.json"
    if tpath.exists():
        ceiling = float(read_json(tpath).get("ceiling_height", ceiling))

    openings = lay["doors"] + lay["windows"]
    walls, openings = snap_walls(lay["walls"], openings, float(cfg.get("wall_snap_dist", 0.10)), log,
                                 double_gap=float(cfg.get("double_wall_gap", 0.35)))
    source = "spatiallm"
    if not walls:
        pcd = o3d.io.read_point_cloud(str(Path(aligned_dir) / "scene_points.ply"))
        walls = fallback_walls(np.asarray(pcd.points), ceiling, log)
        openings = []
        source = "geometry"
        warn(warnings, "layout", "fallback_walls",
             "格局模型沒有偵測到牆，已改用點雲外輪廓估計外牆（門窗不會顯示）。", log)
        if not walls:
            warn(warnings, "layout", "no_walls", "點雲也無法估計外牆，只會顯示地板與家具。", log)

    known = set(repo_categories(repo))
    objects = []
    for o in lay["objects"]:
        cat = o["category"]
        if known and cat not in known:
            log(f"category '{cat}' not in SpatialLM category list")
        objects.append(dict(o, type=category_to_type(cat)))

    result = {
        "source": source, "ceiling_height": ceiling,
        "walls": walls,
        "doors": [o for o in openings if o["kind"] == "door"],
        "windows": [o for o in openings if o["kind"] == "window"],
        "objects": objects,
    }
    write_json(out / "layout.json", result)
    write_warnings(out, warnings)
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "infer":
        sys.exit(infer_main(sys.argv[2:]))
    print("usage: python -m pipeline.layout_spatiallm infer --points ... --out ... --model ...")
    sys.exit(2)
