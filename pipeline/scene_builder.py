"""Stage 5: layout/layout.json -> scene/scene.glb + scene.json + preview.png (env: app)

All geometry is built z-up (same frame as the aligned point cloud) and converted to
glTF y-up on export by a rotation of -90 deg about X:  (x, y, z) -> (x, z, -y).
No CSG: walls are split into boxes around doors / windows.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFilter

from . import furniture as F
from .common import read_json, warn, write_json, write_warnings
from .rooms import classify_rooms, segment_rooms

Z_TO_Y = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
WALL_COLOR = (0.34, 0.34, 0.35)  # sRGB, dark grey like the reference plan
WALL_MAT = trimesh.visual.material.PBRMaterial(
    name="m_wall", baseColorFactor=[F.srgb_to_linear(c) for c in WALL_COLOR] + [1.0],
                                               metallicFactor=0.0, roughnessFactor=0.95)
GLASS_MAT = F.material("glass")
FLOOR_STANDING_EXCEPT = {"air_conditioner", "lamp", "panel", "curtain", "range_hood", "tv"}


def to_gl(p):
    """z-up point -> glTF y-up point."""
    return [float(p[0]), float(p[2]), float(-p[1])]


# --------------------------------------------------------------- textures ---
def wood_texture(size=1008, planks=9, seed=1) -> Image.Image:  # size divisible by planks
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)
    ph = size // planks
    base = np.array([196, 171, 141], np.float32)
    yy, xx = np.mgrid[0:ph, 0:size]
    for r in range(planks):
        offset = int(rng.integers(0, size))
        n_seg = 2
        for s in range(n_seg):
            tint = base * (0.95 + 0.08 * rng.random()) + rng.normal(0, 2, 3)
            grain = np.sin((xx * 0.01 + yy * 0.6 + rng.random() * 50) +
                           3 * np.sin(xx * 0.002 + rng.random() * 6)) * 4
            seg = tint[None, None, :] + grain[..., None] + rng.normal(0, 2.5, (ph, size, 1))
            x0 = (offset + s * size // n_seg) % size
            cols = (np.arange(size) - x0) % size < size // n_seg
            img[r * ph:(r + 1) * ph, cols] = seg[:, cols]
        img[r * ph:r * ph + 2, :] *= 0.86  # plank gap
        for s in range(n_seg):
            x = (offset + s * size // n_seg) % size
            img[r * ph:(r + 1) * ph, x:x + 2] *= 0.88
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    return im.filter(ImageFilter.GaussianBlur(0.6))


def tile_texture(size=512, tiles=2, seed=2) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 212, np.float32) + rng.normal(0, 2.5, (size, size, 1))
    t = size // tiles
    for i in range(tiles):
        for j in range(tiles):
            img[i * t:(i + 1) * t, j * t:(j + 1) * t] += rng.normal(0, 4)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for k in range(tiles):
        d.rectangle([0, k * t, size, k * t + 2], fill=(178, 178, 176))
        d.rectangle([k * t, 0, k * t + 2, size], fill=(178, 178, 176))
    return im


TEX = {"wood": (wood_texture, 1.35), "tile": (tile_texture, 1.2)}  # (generator, metres per repeat)


# ------------------------------------------------------------------ walls ---
def _seg_box(a2, u, s0, s1, z0, z1, thick):
    """Box along the wall direction u from s0 to s1 (metres from a2), z0..z1."""
    L = s1 - s0
    if L <= 1e-3 or z1 - z0 <= 1e-3:
        return None
    m = trimesh.creation.box(extents=[L, thick, z1 - z0])
    ang = math.atan2(u[1], u[0])
    c = a2 + u * (s0 + s1) / 2
    T = trimesh.transformations.rotation_matrix(ang, [0, 0, 1])
    T[:3, 3] = [c[0], c[1], (z0 + z1) / 2]
    m.apply_transform(T)
    return m


def build_wall(wall: dict, openings: list[dict], ceiling: float, thick: float, sill: float):
    a = np.array(wall["a"][:2], float)
    b = np.array(wall["b"][:2], float)
    L = float(np.linalg.norm(b - a))
    u = (b - a) / max(L, 1e-9)
    h = float(wall.get("height") or 0)
    if not (1.8 <= h <= 4.5):
        h = ceiling
    ext = thick / 2  # overlap at corners
    pieces, info = [], []
    ivals = []
    for o in openings:
        c = np.array(o["center"][:2], float)
        s = float(np.dot(c - a, u))
        w = max(float(o["width"]), 0.3)
        lo_, hi_ = max(s - w / 2, 0.05), min(s + w / 2, L - 0.05)
        if hi_ - lo_ < 0.2:
            continue
        oh = max(float(o["height"]), 0.3)
        if o["kind"] == "door":
            z0, z1 = 0.0, min(max(oh, 1.9), h - 0.1)
        else:
            bottom = float(o["center"][2]) - oh / 2
            z0 = bottom if 0.1 <= bottom <= 1.6 else sill
            z1 = min(z0 + oh, h - 0.1)
            if z1 - z0 < 0.2:
                z0, z1 = sill, min(sill + max(oh, 0.6), h - 0.1)
        ivals.append([lo_, hi_, z0, z1, o])
    ivals.sort(key=lambda v: v[0])
    merged = []
    for v in ivals:  # overlapping openings: keep the first, clip the next
        if merged and v[0] < merged[-1][1]:
            v[0] = merged[-1][1]
            if v[1] - v[0] < 0.2:
                continue
        merged.append(v)
    cur = -ext
    for lo_, hi_, z0, z1, o in merged:
        pieces.append(_seg_box(a, u, cur, lo_, 0, h, thick))
        pieces.append(_seg_box(a, u, lo_, hi_, 0, z0, thick))   # sill (window) / nothing (door)
        pieces.append(_seg_box(a, u, lo_, hi_, z1, h, thick))   # lintel
        cen = a + u * (lo_ + hi_) / 2
        info.append({"kind": o["kind"], "id": o["id"], "wall_id": wall["id"],
                     "center": [float(cen[0]), float(cen[1]), (z0 + z1) / 2],
                     "width": hi_ - lo_, "height": z1 - z0, "bottom": z0,
                     "s0": lo_, "s1": hi_, "angle": math.atan2(u[1], u[0])})
        cur = hi_
    pieces.append(_seg_box(a, u, cur, L + ext, 0, h, thick))
    pieces = [p for p in pieces if p is not None]
    mesh = trimesh.util.concatenate(pieces) if pieces else None
    return mesh, info, h


def window_pane(op: dict, thick: float):
    m = trimesh.creation.box(extents=[op["width"], 0.012, op["height"]])
    T = trimesh.transformations.rotation_matrix(op["angle"], [0, 0, 1])
    T[:3, 3] = op["center"]
    m.apply_transform(T)
    return m


# -------------------------------------------------------------- furniture ---
def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def choose_orientation(otype, size, yaw, center, walls):
    """Pick k*90deg so that the object's back (local -y) faces the closest wall,
    respecting whether the back sits on a long or short side. Returns (yaw, W, D)."""
    sx, sy = float(size[0]), float(size[1])
    rule = F.ORIENTATION_RULE.get(otype)
    cands = []
    for k in range(4):
        W, D = (sx, sy) if k % 2 == 0 else (sy, sx)
        if rule == "long" and W < D * 0.98:
            continue
        if rule == "short" and W > D * 1.02:
            continue
        cands.append((k, W, D))
    if not cands:
        cands = [(0, sx, sy)]
    if rule is None or not walls:
        k, W, D = cands[0]
        return yaw + k * np.pi / 2, W, D
    c = np.array(center[:2], float)
    best = None
    for k, W, D in cands:
        y = yaw + k * np.pi / 2
        back = np.array([math.sin(y), -math.cos(y)])  # R(y) @ (0, -1)
        p = c + back * D / 2
        d = min(_seg_dist(p, np.array(w["a"][:2]), np.array(w["b"][:2])) for w in walls)
        if best is None or d < best[0]:
            best = (d, y, W, D)
    return best[1], best[2], best[3]


def _finish(mesh: trimesh.Trimesh, mat) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.unmerge_vertices()  # flat shading for the low-poly look
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    return mesh


# ------------------------------------------------------------------- run ---
def run(layout_dir: str, aligned_dir: str, out_dir: str, cfg: dict, log=print,
        assets_dir: str | None = None) -> dict:
    from .preview import draw_preview
    import open3d as o3d

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    warnings: list[dict] = []
    lay = read_json(Path(layout_dir) / "layout.json")
    ceiling = float(lay.get("ceiling_height") or cfg.get("default_ceiling", 2.7))
    thick = float(cfg.get("wall_thickness", 0.12))
    sill = float(cfg.get("window_sill_height", 0.9))
    lang = str(cfg.get("label_lang", "zh"))
    walls, objects = lay["walls"], lay["objects"]
    openings = lay.get("doors", []) + lay.get("windows", [])

    floor_xy = np.zeros((0, 2))
    sp = Path(aligned_dir) / "scene_points.ply"
    if sp.exists():
        pts = np.asarray(o3d.io.read_point_cloud(str(sp)).points)
        if len(pts):
            floor_xy = pts[pts[:, 2] < 0.15][:, :2]

    # 1-2) rooms --------------------------------------------------------------
    polys = segment_rooms(walls, objects, floor_xy, cfg, warnings, log)
    rooms = classify_rooms(polys, objects, lang)
    for r in rooms:
        log(f"room {r['id']}: {r['name']} {r['area_m2']:.1f} m2 ({len(r['objects'])} objects)")

    scene = trimesh.Scene()

    # 3) walls ---------------------------------------------------------------
    wall_info, opening_info = [], []
    for i, w in enumerate(walls):
        ops = [o for o in openings if o["wall_id"] == w["id"]]
        mesh, info, h = build_wall(w, ops, ceiling, thick, sill)
        if mesh is None:
            continue
        mesh = _finish(mesh, WALL_MAT)
        mesh.apply_transform(Z_TO_Y)
        name = f"wall_{i}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
        wall_info.append({"node": name, "id": w["id"], "a": w["a"][:2], "b": w["b"][:2],
                          "height": h, "thickness": thick, "source": w.get("source", lay.get("source"))})
        for op in info:
            op["node"] = f"{op['kind']}_{len(opening_info)}"
            if op["kind"] == "window":
                pane = _finish(window_pane(op, thick), GLASS_MAT)
                pane.apply_transform(Z_TO_Y)
                scene.add_geometry(pane, node_name=op["node"], geom_name=op["node"])
            opening_info.append(op)

    # 4) floors ----------------------------------------------------------------
    tex_cache = {}
    for r in rooms:
        kind = r["floor"]
        if kind not in tex_cache:
            gen, rep = TEX[kind]
            tex_cache[kind] = (trimesh.visual.material.PBRMaterial(
                name=f"m_floor_{kind}", baseColorTexture=gen(), metallicFactor=0.0,
                roughnessFactor=0.85 if kind == "wood" else 0.7), rep)
        mat, rep = tex_cache[kind]
        poly = r["polygon"]
        try:
            fm = trimesh.creation.extrude_polygon(poly, height=0.02)
        except Exception as e:  # triangulation failure on odd polygons
            log(f"floor {r['id']} extrude failed ({e}); using convex hull")
            fm = trimesh.creation.extrude_polygon(poly.convex_hull, height=0.02)
        fm.apply_translation([0, 0, -0.02])
        fm.unmerge_vertices()
        uv = fm.vertices[:, :2] / rep
        fm.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        fm.apply_transform(Z_TO_Y)
        scene.add_geometry(fm, node_name=f"floor_{r['id']}", geom_name=f"floor_{r['id']}")

    # 5) furniture -----------------------------------------------------------
    obj_info = []
    counters: dict[str, int] = {}
    assets_dir = assets_dir or str(Path(__file__).resolve().parent.parent / "assets")
    node_of = {}
    for li, o in enumerate(objects):
        otype = o.get("type") or F.category_to_type(o["category"])
        cat = F.normalize_category(o["category"])
        sx, sy, sz = [float(v) for v in o["size"]]
        if max(sx, sy, sz) < 0.05:
            continue
        yaw, W, D = choose_orientation(otype, (sx, sy), float(o.get("yaw", 0.0)), o["center"], walls)
        cx, cy, cz = [float(v) for v in o["center"]]
        H = sz
        bottom = cz - H / 2
        if otype not in FLOOR_STANDING_EXCEPT and bottom < 0.25:
            cz = H / 2  # stand on the floor
        elif bottom < 0:
            cz = H / 2
        cz = min(cz, ceiling - H / 2) if H < ceiling else cz
        idx = counters.get(cat, 0)
        counters[cat] = idx + 1
        node = f"obj_{cat}_{idx}"
        node_of[li] = node
        T = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
        T[:3, 3] = [cx, cy, cz]
        scene.graph.update(frame_from=scene.graph.base_frame, frame_to=node, matrix=Z_TO_Y @ T)
        asset = F.load_asset(assets_dir, [cat, otype], W, D, H)
        if asset:
            for pname, m in asset:
                scene.add_geometry(m, node_name=f"{node}_{pname}", geom_name=f"{node}_{pname}",
                                   parent_node_name=node)
            source = "asset"
        else:
            for pname, m, mkey in F.build(otype, W, D, H):
                scene.add_geometry(_finish(m, F.material(mkey)), node_name=f"{node}_{pname}",
                                   geom_name=f"{node}_{pname}", parent_node_name=node)
            source = "procedural"
        obj_info.append({
            "node": node, "category": o["category"], "type": otype,
            "label_zh": F.TYPE_LABEL_ZH.get(otype, "物件"),
            "size_cm": {"w": round(W * 100), "d": round(D * 100), "h": round(H * 100)},
            "center": [cx, cy, cz], "center_gl": to_gl([cx, cy, cz]), "yaw": yaw,
            "footprint": _footprint(cx, cy, W, D, yaw), "model": source,
        })
    if not objects:
        warn(warnings, "scene", "no_objects", "沒有偵測到家具家電，只顯示牆和地板。", log)

    # 6) export --------------------------------------------------------------
    glb = scene.export(file_type="glb", include_normals=True)
    (out / "scene.glb").write_bytes(glb)
    lo, hi = _bounds(walls, rooms, ceiling)
    scene_json = {
        "units": "meters (sizes in cm where noted)", "up_axis_gltf": "y", "label_lang": lang,
        "ceiling_height": ceiling, "wall_thickness": thick, "layout_source": lay.get("source"),
        "bounds_zup": {"min": lo, "max": hi},
        "bounds_gl": {"min": [lo[0], 0.0, -hi[1]], "max": [hi[0], ceiling, -lo[1]]},
        "rooms": [{
            "id": r["id"], "node": f"floor_{r['id']}", "type": r["type"], "name": r["name"],
            "area_m2": round(r["area_m2"], 2), "area_ping": round(r["area_ping"], 2),
            "area_label": r["area_label"], "floor": r["floor"],
            "polygon": [[round(x, 3), round(y, 3)] for x, y in np.array(r["polygon"].exterior.coords)[:-1]],
            "label_position_gl": to_gl([r["label_xy"][0], r["label_xy"][1], 0.05]),
            "objects": [node_of[i] for i in r["objects"] if i in node_of],
        } for r in rooms],
        "walls": wall_info,
        "openings": [{k: v for k, v in op.items() if k not in ("s0", "s1")} for op in opening_info],
        "objects": obj_info,
    }
    write_json(out / "scene.json", scene_json)
    draw_preview(out / "preview.png", rooms, walls, opening_info, obj_info, thick, lang)
    write_warnings(out, warnings)
    log(f"scene: {len(wall_info)} walls, {len(rooms)} rooms, {len(obj_info)} objects, "
        f"{len(opening_info)} openings -> {out / 'scene.glb'} ({len(glb) / 1e6:.1f} MB)")
    return {"rooms": len(rooms), "objects": len(obj_info), "warnings": warnings}


def _footprint(cx, cy, W, D, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for dx, dy in ((-W / 2, -D / 2), (W / 2, -D / 2), (W / 2, D / 2), (-W / 2, D / 2)):
        pts.append([cx + c * dx - s * dy, cy + s * dx + c * dy])
    return pts


def _bounds(walls, rooms, ceiling):
    pts = [w["a"][:2] for w in walls] + [w["b"][:2] for w in walls]
    for r in rooms:
        b = r["polygon"].bounds
        pts += [[b[0], b[1]], [b[2], b[3]]]
    if not pts:
        return [-1.0, -1.0, 0.0], [1.0, 1.0, ceiling]
    p = np.array(pts, float)
    return [float(p[:, 0].min()), float(p[:, 1].min()), 0.0], [float(p[:, 0].max()), float(p[:, 1].max()), ceiling]
