"""Room segmentation on a top-down grid + room type voting (env: app)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.validation import make_valid

from .common import warn
from .furniture import normalize_category

PING = 3.3058  # m^2 per ping

ROOM_VOTES = {
    "bedroom": {"bed", "multifunctional_combination_bed"},
    "bathroom": {"toilet", "tub", "bathtub", "shower", "shower_room", "hand_sink", "bathroom_cabinet"},
    "kitchen": {"stove", "gas_stove", "integrated_stove", "refrigerator", "range_hood",
                "kitchen_cabinet", "cupboard", "sink", "micro-wave_oven"},
    "living": {"sofa", "combination_sofa", "tv", "tv_cabinet", "coffee_table"},
    "dining": {"dining_table", "dining_table_combination", "dining_chair"},
}
# items that are strong evidence for a room type (weight 3 in the vote)
STRONG = {"bed": "bedroom", "toilet": "bathroom", "tub": "bathroom", "bathtub": "bathroom",
          "shower": "bathroom", "shower_room": "bathroom", "stove": "kitchen", "gas_stove": "kitchen",
          "integrated_stove": "kitchen", "range_hood": "kitchen"}
TIE_ORDER = ["bathroom", "kitchen", "bedroom", "living", "dining"]

LABELS = {
    "zh": {"master": "主臥", "bedroom": "臥室", "bathroom": "浴室", "kitchen": "廚房", "living": "客廳",
           "dining": "餐廳", "hallway": "走道", "balcony": "陽台", "room": "房間"},
    "en": {"master": "MASTER ROOM", "bedroom": "BEDROOM", "bathroom": "BATHROOM", "kitchen": "KITCHEN",
           "living": "LIVING ROOM", "dining": "DINING ROOM", "hallway": "HALLWAY", "balcony": "BALCONY",
           "room": "ROOM"},
}
TILE_TYPES = {"bathroom", "kitchen", "balcony"}


def _poly_from_contour(c: np.ndarray, lo: np.ndarray, res: float) -> Polygon | None:
    c = c.reshape(-1, 2)
    if len(c) < 3:
        return None
    pts = (c + 0.5) * res + lo
    poly = make_valid(Polygon(pts))
    if poly.geom_type != "Polygon":
        polys = [g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon"]
        if not polys:
            return None
        poly = max(polys, key=lambda g: g.area)
    return poly


def segment_rooms(walls: list[dict], objects: list[dict], floor_xy: np.ndarray, cfg: dict,
                  warnings: list, log=print) -> list[Polygon]:
    res = 0.05
    min_area = float(cfg.get("min_room_area", 1.5))
    pts = [w["a"][:2] for w in walls] + [w["b"][:2] for w in walls]
    pts += [o["center"][:2] for o in objects]
    if len(floor_xy):
        pts += [floor_xy.min(0).tolist(), floor_xy.max(0).tolist()]
    if not pts:
        return []
    pts = np.array(pts, float)
    lo = pts.min(0) - 1.0
    hi = pts.max(0) + 1.0
    W, H = (np.ceil((hi - lo) / res).astype(int) + 1).tolist()
    polys: list[Polygon] = []

    if walls:
        grid = np.zeros((H, W), np.uint8)
        t_px = max(3, int(math.ceil((float(cfg.get("wall_thickness", 0.12)) + 0.08) / res)))
        for w in walls:
            a, b = np.array(w["a"][:2], float), np.array(w["b"][:2], float)
            u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            a, b = a - u * 0.08, b + u * 0.08  # close small corner gaps
            pa = tuple(np.round((a - lo) / res).astype(int).tolist())
            pb = tuple(np.round((b - lo) / res).astype(int).tolist())
            # doors / windows are not cut out: openings are sealed for segmentation
            cv2.line(grid, pa, pb, 255, thickness=t_px)
        free = (grid == 0).astype(np.uint8)
        # flood fill the outside from the grid border
        mask = np.zeros((H + 2, W + 2), np.uint8)
        outside = free.copy()
        cv2.floodFill(outside, mask, (0, 0), 2)
        interior = (outside == 1).astype(np.uint8)
        n, lab = cv2.connectedComponents(interior, connectivity=4)
        grow = (t_px / 2 + 1) * res  # extend floors to (slightly past) the wall centre line
        for k in range(1, n):
            comp = (lab == k).astype(np.uint8)
            if comp.sum() * res * res < min_area:
                continue
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            poly = _poly_from_contour(max(cnts, key=cv2.contourArea), lo, res)
            if poly is None:
                continue
            poly = poly.buffer(grow, join_style=2).simplify(0.02)
            polys.append(poly)
        # make floors disjoint so neighbouring slabs don't z-fight inside door gaps
        disjoint = []
        for poly in polys:
            for prev in disjoint:
                poly = poly.difference(prev)
            if poly.geom_type == "MultiPolygon":
                poly = max(poly.geoms, key=lambda g: g.area)
            if poly.geom_type == "Polygon" and poly.area > 0:
                disjoint.append(poly)
        polys = disjoint
        log(f"rooms: {len(polys)} enclosed regions > {min_area} m2")

    if not polys:
        from .layout_spatiallm import occupancy_outline
        outline = occupancy_outline(floor_xy, res=res, close_m=0.4) if len(floor_xy) >= 10 else None
        poly = None
        if outline is not None and len(outline) >= 3:
            poly = make_valid(Polygon(outline))
            if poly.geom_type != "Polygon":
                poly = max([g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon"],
                           key=lambda g: g.area, default=None)
        if poly is None and len(pts) >= 3:
            poly = MultiPoint(pts.tolist()).convex_hull
        if poly is not None and poly.area > 0.2:
            polys = [poly.simplify(0.03)]
            if walls:
                warn(warnings, "rooms", "open_walls",
                     "牆沒有圍成封閉空間，已用地板範圍當作單一房間。", log)
    return polys


def classify_rooms(polys: list[Polygon], objects: list[dict], lang: str = "zh") -> list[dict]:
    labels = LABELS.get(lang, LABELS["zh"])
    rooms = []
    assigned = {}
    for i, o in enumerate(objects):
        p = Point(o["center"][:2])
        best = None
        for r, poly in enumerate(polys):
            if poly.contains(p):
                best = r
                break
        if best is None and polys:
            d = [poly.distance(p) for poly in polys]
            if min(d) < 0.3:
                best = int(np.argmin(d))
        if best is not None:
            assigned.setdefault(best, []).append(i)

    for r, poly in enumerate(polys):
        cats = [normalize_category(objects[i]["category"]) for i in assigned.get(r, [])]
        # strong items (bed, toilet, stove...) count 3, other indicative items 1
        votes = {t: sum((3 if STRONG.get(c) == t else 1) for c in cats if c in s)
                 for t, s in ROOM_VOTES.items()}
        if max(votes.values(), default=0) > 0:
            best = max(votes.values())
            rtype = min([t for t, v in votes.items() if v == best], key=TIE_ORDER.index)
        else:
            rtype = "room"
            mrr = poly.minimum_rotated_rectangle
            if mrr.geom_type == "Polygon":
                c = np.array(mrr.exterior.coords)[:4]
                e = sorted([np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])])
                if e[0] < 1.4 and e[1] / max(e[0], 1e-6) > 2.5:
                    rtype = "hallway"
        lp = poly.centroid if poly.contains(poly.centroid) else poly.representative_point()
        rooms.append({"id": r, "type": rtype, "polygon": poly, "area_m2": float(poly.area),
                      "label_xy": [float(lp.x), float(lp.y)], "objects": assigned.get(r, [])})

    bedrooms = [r for r in rooms if r["type"] == "bedroom"]
    master = max(bedrooms, key=lambda r: r["area_m2"])["id"] if bedrooms else None
    for r in rooms:
        key = "master" if r["id"] == master and len(bedrooms) >= 1 else r["type"]
        r["name"] = labels[key]
        if key == "master":
            r["type"] = "master_bedroom"
        r["area_ping"] = r["area_m2"] / PING
        unit = "坪" if lang == "zh" else "PING"
        r["area_label"] = f"{r['area_ping']:.1f} {unit}"
        base = r["type"].replace("master_bedroom", "bedroom")
        r["floor"] = "tile" if base in TILE_TYPES else "wood"
    return rooms
