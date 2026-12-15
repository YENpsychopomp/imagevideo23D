"""Procedural low-poly furniture / appliances (trimesh primitives).

Every builder works in the object's local frame (z up):
    x in [-W/2, W/2]  width
    y in [-D/2, D/2]  depth, the BACK of the object is at -y, the front at +y
    z in [-H/2, H/2]  (the SpatialLM box center is the origin)
and returns a list of parts (part_name, Trimesh, material_key).
Proportions (leg thickness, seam width, ...) are kept in metres so nothing gets
stretched when the unit layout is fitted to the predicted box size.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

# ------------------------------------------------------------ categories ---
# SpatialLM categories (third_party/SpatialLM/inference.py --category choices)
# -> builder type. Anything not listed maps to "generic".
CATEGORY_TO_TYPE = {
    "bed": "bed", "multifunctional_combination_bed": "bed",
    "sofa": "sofa", "combination_sofa": "sofa",
    "chair": "chair", "dining_chair": "chair",
    "bar_chair": "stool", "stool": "stool",
    "dining_table": "dining_table", "dining_table_combination": "dining_table",
    "leisure_table_and_chair_combination": "dining_table",
    "coffee_table": "coffee_table", "side_table": "side_table",
    "desk": "desk", "dressing_table": "desk",
    "wardrobe": "wardrobe", "bookcase": "wardrobe", "clothes_rack": "coat_rack",
    "tv_cabinet": "tv_cabinet", "nightstand": "nightstand",
    "wine_cabinet": "cabinet", "bathroom_cabinet": "cabinet", "shoe_cabinet": "cabinet",
    "entrance_cabinet": "cabinet", "decorative_cabinet": "cabinet", "washing_cabinet": "cabinet",
    "wall_cabinet": "cabinet", "sideboard": "cabinet", "cupboard": "cabinet", "bar": "cabinet",
    "refrigerator": "refrigerator", "washing_machine": "washing_machine",
    "tv": "tv", "computer": "tv", "screen": "panel",
    "air_conditioner": "air_conditioner",
    "toilet": "toilet", "sink": "sink", "hand_sink": "sink",
    "tub": "bathtub", "bathtub": "bathtub", "shower": "shower", "shower_room": "shower",
    "plants": "plants", "potted_bonsai": "plants",
    "stove": "stove", "gas_stove": "stove", "integrated_stove": "stove",
    "range_hood": "range_hood",
    "illumination": "lamp", "chandelier": "lamp", "floor-standing_lamp": "lamp",
    "painting": "panel", "wall_decoration": "panel", "mirror": "panel",
    "curtain": "curtain", "carpet": "carpet", "pillow": "cushion", "cushion": "cushion",
}

# human readable names for the info panel
TYPE_LABEL_ZH = {
    "bed": "床", "sofa": "沙發", "chair": "椅子", "stool": "凳子", "dining_table": "餐桌",
    "coffee_table": "茶几", "side_table": "邊桌", "desk": "書桌", "wardrobe": "衣櫃",
    "cabinet": "櫃子", "coat_rack": "衣帽架", "tv_cabinet": "電視櫃", "nightstand": "床頭櫃", "refrigerator": "冰箱",
    "washing_machine": "洗衣機", "tv": "電視", "air_conditioner": "冷氣", "toilet": "馬桶",
    "sink": "洗手台", "bathtub": "浴缸", "shower": "淋浴間", "plants": "植栽", "stove": "爐具",
    "range_hood": "抽油煙機", "lamp": "燈具", "panel": "掛飾", "curtain": "窗簾",
    "carpet": "地毯", "cushion": "抱枕", "generic": "物件",
}

# which way an object can face, used by the scene builder to put its back to a wall
#   "long": back on a long side, "short": back on a short side, "any": any side, None: symmetric
ORIENTATION_RULE = {
    "bed": "short", "sofa": "long", "tv_cabinet": "long", "wardrobe": "long", "cabinet": "long",
    "tv": "long", "air_conditioner": "long", "desk": "long", "stove": "long", "range_hood": "long",
    "sink": "long", "bathtub": "long", "curtain": "long", "panel": "long",
    "refrigerator": "any", "washing_machine": "any", "toilet": "any", "chair": "any",
    "nightstand": "any",
}


def normalize_category(cat: str) -> str:
    return str(cat).strip().lower().replace(" ", "_")


def category_to_type(cat: str) -> str:
    return CATEGORY_TO_TYPE.get(normalize_category(cat), "generic")


# -------------------------------------------------------------- materials ---
# matte palette: greys, whites, beige, deep green accent
PALETTE = {
    "white": (0.93, 0.93, 0.91, 1), "offwhite": (0.88, 0.87, 0.84, 1),
    "light_grey": (0.76, 0.76, 0.75, 1), "grey": (0.56, 0.56, 0.56, 1),
    "dark_grey": (0.30, 0.30, 0.31, 1), "charcoal": (0.18, 0.18, 0.19, 1),
    "beige": (0.84, 0.78, 0.67, 1), "sand": (0.74, 0.66, 0.54, 1),
    "wood": (0.72, 0.60, 0.45, 1), "green": (0.22, 0.34, 0.25, 1),
    "leaf": (0.30, 0.45, 0.30, 1), "black": (0.10, 0.10, 0.11, 1),
    "seam": (0.35, 0.35, 0.35, 1), "metal": (0.70, 0.71, 0.72, 1),
    "ceramic": (0.96, 0.96, 0.95, 1), "water": (0.80, 0.86, 0.88, 1),
    "glass": (0.80, 0.88, 0.92, 0.35),
}


def srgb_to_linear(c: float) -> float:
    """glTF baseColorFactor is linear; the palette above is written in sRGB."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def material(key: str) -> trimesh.visual.material.PBRMaterial:
    rgba = PALETTE.get(key, PALETTE["light_grey"])
    return trimesh.visual.material.PBRMaterial(
        name=f"m_{key}", baseColorFactor=[srgb_to_linear(c) for c in rgba[:3]] + [float(rgba[3])],
        metallicFactor=0.0, roughnessFactor=0.92,
        alphaMode="BLEND" if rgba[3] < 1 else "OPAQUE", doubleSided=rgba[3] < 1)


# ---------------------------------------------------------------- shapes ---
def box(cx, cy, cz, sx, sy, sz) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=[max(sx, 1e-3), max(sy, 1e-3), max(sz, 1e-3)])
    m.apply_translation([cx, cy, cz])
    return m


def box_z(cx, cy, z0, z1, sx, sy):
    return box(cx, cy, (z0 + z1) / 2, sx, sy, z1 - z0)


def cyl(cx, cy, z0, z1, r, sections=20, rx=None, ry=None) -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=1.0, height=max(z1 - z0, 1e-3), sections=sections)
    m.apply_scale([rx or r, ry or r, 1.0])
    m.apply_translation([cx, cy, (z0 + z1) / 2])
    return m


def cyl_y(cx, cy, cz, r, depth, sections=24):
    """Cylinder whose axis is the y axis (round things on a front face)."""
    m = trimesh.creation.cylinder(radius=r, height=depth, sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    m.apply_translation([cx, cy, cz])
    return m


def rounded_box(sx, sy, sz, r=0.04, cx=0, cy=0, cz=0) -> trimesh.Trimesh:
    r = min(r, sx / 2.2, sy / 2.2, sz / 2.2)
    s = trimesh.creation.icosphere(subdivisions=1, radius=r).vertices
    pts = []
    for dx in (-1, 1):
        for dy in (-1, 1):
            for dz in (-1, 1):
                pts.append(s + [dx * (sx / 2 - r) + cx, dy * (sy / 2 - r) + cy, dz * (sz / 2 - r) + cz])
    return trimesh.convex.convex_hull(np.concatenate(pts))


def blob(cx, cy, cz, r, sz=1.0):
    m = trimesh.creation.icosphere(subdivisions=1, radius=r)
    m.apply_scale([1, 1, sz])
    m.apply_translation([cx, cy, cz])
    return m


# -------------------------------------------------------------- builders ---
def _legs(W, D, z0, z1, t=0.045, inset=0.04, mat="dark_grey"):
    xs = (-W / 2 + inset + t / 2, W / 2 - inset - t / 2)
    ys = (-D / 2 + inset + t / 2, D / 2 - inset - t / 2)
    return [(f"leg{i}", box_z(x, y, z0, z1, t, t), mat) for i, (x, y) in
            enumerate([(x, y) for x in xs for y in ys])]


def _front_seams(W, D, z0, z1, n_doors, mat="seam", handles=True, drawers=0):
    """Door gaps on the front (+y) face: vertical seams between n doors, horizontal
    seams for drawers, small handles."""
    parts, y = [], D / 2 + 0.002
    for i in range(1, n_doors):
        x = -W / 2 + W * i / n_doors
        parts.append((f"seam_v{i}", box_z(x, y, z0 + 0.02, z1 - 0.02, 0.006, 0.006), mat))
    for j in range(1, drawers + 1):
        z = z0 + (z1 - z0) * j / (drawers + 1)
        parts.append((f"seam_h{j}", box(0, y, z, W - 0.04, 0.006, 0.006), mat))
    if handles and n_doors > 0:
        for i in range(n_doors):
            x = -W / 2 + W * (i + 0.5) / n_doors
            x += (W / n_doors) * 0.35 * (1 if i % 2 == 0 else -1) if n_doors > 1 else 0
            hz = min(z1 - 0.15, z0 + (z1 - z0) * 0.55)
            parts.append((f"handle{i}", box(x, y + 0.008, hz, 0.012, 0.016, min(0.18, (z1 - z0) * 0.3)), "metal"))
    return parts


def bed(W, D, H):
    z0 = -H / 2
    base_h = min(0.32, H * 0.45)
    mat_top = z0 + min(0.55, H * 0.7)
    hb_t = min(0.08, D * 0.06)
    p = [("frame", box_z(0, hb_t / 2, z0, z0 + base_h, W, D - hb_t), "beige"),
         ("headboard", box_z(0, -D / 2 + hb_t / 2, z0, H / 2, W, hb_t), "dark_grey"),
         ("mattress", rounded_box(W - 0.06, D - hb_t - 0.06, mat_top - z0 - base_h + 0.02, 0.04,
                                  0, hb_t / 2, (z0 + base_h + mat_top) / 2), "white")]
    blanket_d = (D - hb_t) * 0.42
    p.append(("blanket", rounded_box(W - 0.02, blanket_d, 0.08, 0.03, 0, D / 2 - blanket_d / 2 - 0.01,
                                     mat_top + 0.0), "dark_grey"))
    n = 2 if W >= 1.2 else 1
    pw = min(0.6, (W - 0.2) / n - 0.05)
    for i in range(n):
        x = -W / 2 + W * (i + 0.5) / n
        p.append((f"pillow{i}", rounded_box(pw, 0.35, 0.12, 0.05, x, -D / 2 + hb_t + 0.25, mat_top + 0.05), "offwhite"))
    return p


def sofa(W, D, H):
    z0 = -H / 2
    seat_h = min(0.45, H * 0.55)
    back_t = min(0.22, D * 0.25)
    arm_w = min(0.16, W * 0.1)
    p = [("base", box_z(0, 0, z0 + 0.06, z0 + seat_h - 0.12, W, D), "dark_grey"),
         ("back", rounded_box(W, back_t, H - 0.06, 0.04, 0, -D / 2 + back_t / 2, 0.03), "dark_grey"),
         ("arm_l", rounded_box(arm_w, D, seat_h + 0.18 - 0.06, 0.04, -W / 2 + arm_w / 2, 0, z0 + 0.06 + (seat_h + 0.12) / 2), "dark_grey"),
         ("arm_r", rounded_box(arm_w, D, seat_h + 0.18 - 0.06, 0.04, W / 2 - arm_w / 2, 0, z0 + 0.06 + (seat_h + 0.12) / 2), "dark_grey")]
    inner = W - 2 * arm_w
    n = max(1, min(4, int(round(inner / 0.65))))
    for i in range(n):
        x = -inner / 2 + inner * (i + 0.5) / n
        p.append((f"cushion{i}", rounded_box(inner / n - 0.02, D - back_t - 0.02, 0.14, 0.04,
                                            x, back_t / 2, z0 + seat_h - 0.07), "grey"))
    p += _legs(W, D, z0, z0 + 0.06, t=0.04, inset=0.05, mat="black")
    return p


def chair(W, D, H):
    z0 = -H / 2
    seat = z0 + min(0.46, H * 0.55)
    p = [("seat", box_z(0, 0, seat - 0.04, seat, W, D), "beige"),
         ("back", box_z(0, -D / 2 + 0.025, seat, H / 2, W, 0.04), "beige")]
    p += _legs(W, D, z0, seat - 0.04, t=0.035, inset=0.02, mat="dark_grey")
    return p


def stool(W, D, H):
    z0 = -H / 2
    r = min(W, D) / 2
    return [("seat", cyl(0, 0, H / 2 - 0.05, H / 2, r * 0.95), "dark_grey"),
            ("post", cyl(0, 0, z0 + 0.02, H / 2 - 0.05, 0.025, 12), "metal"),
            ("foot", cyl(0, 0, z0, z0 + 0.02, r * 0.75), "metal")]


def coat_rack(W, D, H):
    """Coat stand (pole + hooks) for a narrow box; a clothes rail for a wide one."""
    z0 = -H / 2
    if max(W, D) > 0.7:  # rail: two uprights, a top bar and two feet along the long side
        L, along_x = (W, True) if W >= D else (D, False)
        def at(u, v=0.0):  # u along the rail, v across
            return (u, v) if along_x else (v, u)
        p = []
        for i, u in enumerate((-L / 2 + 0.03, L / 2 - 0.03)):
            x, y = at(u)
            p.append((f"upright{i}", cyl(x, y, z0 + 0.03, H / 2 - 0.02, 0.015, 10), "dark_grey"))
            fx, fy = at(u)
            p.append((f"foot{i}", box(fx, fy, z0 + 0.015, *((0.05, min(D, W) * 0.9) if along_x else (min(D, W) * 0.9, 0.05)), 0.03), "dark_grey"))
        bx, by = at(0)
        p.append(("bar", box(bx, by, H / 2 - 0.02, *((L, 0.03) if along_x else (0.03, L)), 0.03), "dark_grey"))
        return p
    r = min(W, D) / 2
    top = H / 2
    p = [("base", cyl(0, 0, z0, z0 + 0.03, r * 0.8, 20), "dark_grey"),
         ("pole", cyl(0, 0, z0 + 0.03, top, 0.018, 10), "dark_grey")]
    for i in range(4):  # hooks: short arms near the top, pointing out in four directions
        a = i * np.pi / 2 + np.pi / 4
        for j, zz in enumerate((top - 0.06, top - 0.28)):
            L = r * (0.75 if j == 0 else 0.55)
            p.append((f"hook{i}_{j}", box(np.cos(a) * L / 2, np.sin(a) * L / 2, zz,
                                          abs(np.cos(a)) * L + 0.02, abs(np.sin(a)) * L + 0.02, 0.02), "dark_grey"))
    return p


def table(W, D, H, top="wood", round_top=False):
    z0 = -H / 2
    t = 0.04
    if round_top:
        return [("top", cyl(0, 0, H / 2 - t, H / 2, 0.5, 32, rx=W / 2, ry=D / 2), top),
                ("post", cyl(0, 0, z0 + 0.03, H / 2 - t, 0.04, 12), "dark_grey"),
                ("foot", cyl(0, 0, z0, z0 + 0.03, 0.5, 24, rx=W * 0.3, ry=D * 0.3), "dark_grey")]
    return [("top", box_z(0, 0, H / 2 - t, H / 2, W, D), top)] + _legs(W, D, z0, H / 2 - t)


def dining_table(W, D, H):
    return table(W, D, H, "wood")


def coffee_table(W, D, H):
    return table(W, D, H, "offwhite", round_top=abs(W - D) < 0.1 * max(W, D))


def side_table(W, D, H):
    return table(W, D, H, "beige", round_top=abs(W - D) < 0.1 * max(W, D))


def desk(W, D, H):
    z0, t = -H / 2, 0.035
    return [("top", box_z(0, 0, H / 2 - t, H / 2, W, D), "wood"),
            ("side_l", box_z(-W / 2 + 0.02, 0, z0, H / 2 - t, 0.04, D - 0.04), "offwhite"),
            ("side_r", box_z(W / 2 - 0.02, 0, z0, H / 2 - t, 0.04, D - 0.04), "offwhite"),
            ("modesty", box_z(0, -D / 2 + 0.03, H / 2 - t - 0.3, H / 2 - t, W - 0.08, 0.02), "offwhite")]


def _carcass(W, D, H, mat, n_doors, drawers=0, plinth=0.06):
    z0 = -H / 2
    p = [("body", box_z(0, 0, z0 + plinth, H / 2, W, D), mat)]
    if plinth > 0:
        p.append(("plinth", box_z(0, -0.02, z0, z0 + plinth, W - 0.04, D - 0.04), "dark_grey"))
    p += _front_seams(W, D, z0 + plinth, H / 2, n_doors, drawers=drawers)
    return p


def wardrobe(W, D, H):
    return _carcass(W, D, H, "offwhite", max(1, int(round(W / 0.5))))


def cabinet(W, D, H):
    return _carcass(W, D, H, "offwhite", max(1, int(round(W / 0.45))), plinth=0.05 if H > 0.5 else 0.0)


def tv_cabinet(W, D, H):
    return _carcass(W, D, H, "beige", max(2, int(round(W / 0.6))), drawers=1 if H > 0.35 else 0, plinth=0.04)


def nightstand(W, D, H):
    p = _carcass(W, D, H, "beige", 1, drawers=1, plinth=0.03)
    return [x for x in p if not x[0].startswith("seam_v")]


def refrigerator(W, D, H):
    z0 = -H / 2
    split = z0 + H * 0.38
    y = D / 2 + 0.003
    return [("body", rounded_box(W, D, H, 0.02), "white"),
            ("split", box(0, y, split, W - 0.02, 0.008, 0.008), "seam"),
            ("handle_top", box(W / 2 - 0.08, y + 0.015, split + 0.25, 0.02, 0.025, 0.35), "metal"),
            ("handle_bottom", box(W / 2 - 0.08, y + 0.015, split - 0.15, 0.02, 0.025, 0.2), "metal")]


def washing_machine(W, D, H):
    r = min(W, H) * 0.3
    y = D / 2
    cz = -H / 2 + H * 0.45
    return [("body", rounded_box(W, D, H, 0.02), "white"),
            ("panel", box(0, y + 0.002, H / 2 - 0.07, W - 0.04, 0.006, 0.08), "light_grey"),
            ("door_ring", cyl_y(0, y + 0.01, cz, r, 0.025), "grey"),
            ("door_glass", cyl_y(0, y + 0.02, cz, r * 0.72, 0.012), "charcoal")]


def tv(W, D, H):
    t = min(D, 0.05)
    return [("frame", box(0, -D / 2 + t / 2, 0, W, t, H), "black"),
            ("screen", box(0, -D / 2 + t + 0.001, 0, W - 0.03, 0.003, H - 0.03), "charcoal")]


def air_conditioner(W, D, H):
    if H > 1.2:  # floor standing unit
        return [("body", rounded_box(W, D, H, 0.03), "white"),
                ("vent", box(0, D / 2 + 0.002, H / 2 - 0.25, W - 0.08, 0.006, 0.25), "light_grey")]
    return [("body", rounded_box(W, D, H, min(0.04, H / 3)), "white"),
            ("vent", box(0, D / 2 - 0.01, -H / 2 + 0.03, W - 0.1, 0.03, 0.025), "dark_grey")]


def toilet(W, D, H):
    z0 = -H / 2
    tank_d = min(0.2, D * 0.3)
    seat_h = z0 + min(0.42, H * 0.6)
    bowl_d = D - tank_d
    return [("tank", rounded_box(W * 0.9, tank_d, H, 0.03, 0, -D / 2 + tank_d / 2, 0), "ceramic"),
            ("bowl", cyl(0, -D / 2 + tank_d + bowl_d / 2, z0, seat_h - 0.03, 0.5, 24,
                         rx=W * 0.42, ry=bowl_d / 2), "ceramic"),
            ("seat", cyl(0, -D / 2 + tank_d + bowl_d / 2, seat_h - 0.03, seat_h, 0.5, 24,
                         rx=W * 0.46, ry=bowl_d / 2), "white")]


def sink(W, D, H):
    z0 = -H / 2
    p = []
    top = H / 2
    if H > 0.45:
        p += _carcass(W, D, H - 0.12, "offwhite", 2 if W > 0.7 else 1, plinth=0.0)
        p = [(n, m.apply_translation([0, 0, -0.06]) or m, k) for n, m, k in p]
    basin_h = min(0.12, H)
    p.append(("counter", box_z(0, 0, top - basin_h, top, W, D), "ceramic"))
    p.append(("basin", box_z(0, 0.02, top - 0.003, top + 0.001, W * 0.6, D * 0.55), "light_grey"))
    p.append(("faucet", cyl(0, -D / 2 + 0.06, top, top + 0.18, 0.015, 10), "metal"))
    return p


def bathtub(W, D, H):
    z0 = -H / 2
    t = 0.07
    return [("bottom", box_z(0, 0, z0, z0 + 0.08, W, D), "ceramic"),
            ("water", box_z(0, 0, z0 + 0.08, H / 2 - 0.1, W - 2 * t, D - 2 * t), "water"),
            ("rim_b", box_z(0, -D / 2 + t / 2, z0, H / 2, W, t), "ceramic"),
            ("rim_f", box_z(0, D / 2 - t / 2, z0, H / 2, W, t), "ceramic"),
            ("rim_l", box_z(-W / 2 + t / 2, 0, z0, H / 2, t, D - 2 * t), "ceramic"),
            ("rim_r", box_z(W / 2 - t / 2, 0, z0, H / 2, t, D - 2 * t), "ceramic")]


def shower(W, D, H):
    z0 = -H / 2
    return [("tray", box_z(0, 0, z0, z0 + 0.05, W, D), "light_grey"),
            ("glass_f", box_z(0, D / 2 - 0.005, z0 + 0.05, H / 2, W, 0.01), "glass"),
            ("glass_s", box_z(W / 2 - 0.005, 0, z0 + 0.05, H / 2, 0.01, D), "glass"),
            ("head", cyl(0, -D / 2 + 0.1, H / 2 - 0.25, H / 2 - 0.22, 0.09, 16), "metal")]


def plants(W, D, H):
    z0 = -H / 2
    r = min(W, D) / 2
    pot_h = min(0.35, H * 0.35)
    p = [("pot", cyl(0, 0, z0, z0 + pot_h, r * 0.55, 16), "light_grey")]
    fol_h = H - pot_h
    p.append(("leaves0", blob(0, 0, z0 + pot_h + fol_h * 0.55, r * 0.85, sz=max(0.6, fol_h / (2 * r * 0.85))), "green"))
    p.append(("leaves1", blob(r * 0.3, -r * 0.2, z0 + pot_h + fol_h * 0.8, r * 0.55), "leaf"))
    return p


def stove(W, D, H):
    p = cabinet(W, D, H)
    p.append(("hob", box_z(0, 0, H / 2, H / 2 + 0.01, W - 0.02, D - 0.04), "black"))
    n = 2 if W < 0.75 else 3
    for i in range(n):
        x = -W / 2 + W * (i + 0.5) / n
        p.append((f"burner{i}", cyl(x, 0.02, H / 2 + 0.01, H / 2 + 0.025, 0.08, 16), "dark_grey"))
    return p


def range_hood(W, D, H):
    return [("hood", box_z(0, 0, -H / 2, -H / 2 + min(0.15, H / 2), W, D), "metal"),
            ("chimney", box_z(0, -D / 2 + D * 0.2, -H / 2 + min(0.15, H / 2), H / 2, W * 0.35, D * 0.4), "metal")]


def lamp(W, D, H):
    r = min(W, D) / 2
    sh = min(0.3, H * 0.35)
    return [("shade", cyl(0, 0, H / 2 - sh, H / 2, r * 0.9, 20), "offwhite"),
            ("stem", cyl(0, 0, -H / 2, H / 2 - sh, 0.015, 8), "dark_grey")]


def panel(W, D, H):
    t = min(D, 0.04)
    return [("panel", box(0, -D / 2 + t / 2, 0, W, t, H), "beige")]


def curtain(W, D, H):
    t = min(D, 0.12)
    n = max(4, int(W / 0.12))
    p = []
    for i in range(n):
        x = -W / 2 + W * (i + 0.5) / n
        p.append((f"fold{i}", box(x, -D / 2 + t / 2 + (0.02 if i % 2 else 0), 0, W / n, t * 0.5, H), "offwhite"))
    return p


def carpet(W, D, H):
    return [("carpet", box_z(0, 0, -H / 2, -H / 2 + 0.012, W, D), "sand")]


def cushion(W, D, H):
    return [("cushion", rounded_box(W, D, H, 0.04), "beige")]


def generic(W, D, H):
    return [("body", rounded_box(W, D, H, min(0.05, min(W, D, H) / 4)), "light_grey")]


BUILDERS = {
    "bed": bed, "sofa": sofa, "chair": chair, "stool": stool,
    "dining_table": dining_table, "coffee_table": coffee_table, "side_table": side_table, "desk": desk,
    "wardrobe": wardrobe, "cabinet": cabinet, "coat_rack": coat_rack, "tv_cabinet": tv_cabinet, "nightstand": nightstand,
    "refrigerator": refrigerator, "washing_machine": washing_machine, "tv": tv,
    "air_conditioner": air_conditioner, "toilet": toilet, "sink": sink, "bathtub": bathtub,
    "shower": shower, "plants": plants, "stove": stove, "range_hood": range_hood, "lamp": lamp,
    "panel": panel, "curtain": curtain, "carpet": carpet, "cushion": cushion, "generic": generic,
}


def build(obj_type: str, W: float, D: float, H: float) -> list[tuple[str, trimesh.Trimesh, str]]:
    W, D, H = max(W, 0.05), max(D, 0.05), max(H, 0.03)
    parts = BUILDERS.get(obj_type, generic)(W, D, H)
    return [(n, m, k) for n, m, k in parts if m is not None and len(m.faces)]


# ------------------------------------------------------------ asset files ---
def load_asset(assets_dir: str | Path, names: list[str], W: float, D: float, H: float):
    """assets/<name>.glb (glTF, y-up, front facing +z) fitted to the W x D x H box.
    Returns [(part_name, Trimesh with its own visual)] or None."""
    for name in names:
        path = Path(assets_dir) / f"{name}.glb"
        if not path.exists():
            continue
        scene = trimesh.load(str(path), force="scene")
        meshes = [g for g in scene.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
        if not meshes:
            continue
        # glTF (y up, front +z) -> local (z up, front +y): (x, y, z) -> (-x, z, y), a proper
        # rotation (det = +1, 180 deg about the (0, 1, 1) axis)
        R = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
        for m in meshes:
            m.apply_transform(R)
        lo = np.min([m.bounds[0] for m in meshes], axis=0)
        hi = np.max([m.bounds[1] for m in meshes], axis=0)
        ext = np.maximum(hi - lo, 1e-6)
        S = np.diag([W / ext[0], D / ext[1], H / ext[2], 1.0])
        T = trimesh.transformations.translation_matrix(-(lo + hi) / 2)
        for m in meshes:
            m.apply_transform(S @ T)
        return [(f"asset{i}", m) for i, m in enumerate(meshes)]
    return None
