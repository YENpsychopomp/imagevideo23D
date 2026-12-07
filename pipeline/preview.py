"""Top-down matplotlib plan of the built scene, for self-checking (scene/preview.png)."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402

CJK_FONTS = ["Noto Sans CJK TC", "Noto Sans CJK SC", "Noto Sans TC", "PingFang TC", "Heiti TC",
             "Microsoft JhengHei", "WenQuanYi Zen Hei", "Source Han Sans TW", "Arial Unicode MS"]


def _cjk_font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in CJK_FONTS if f in have), None)


def draw_preview(path, rooms, walls, openings, objects, thick, lang="zh"):
    font = _cjk_font()
    use_zh = lang == "zh" and font is not None
    if font:
        plt.rcParams["font.family"] = [font, "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(10, 10), dpi=110)
    ax.set_facecolor("#efede9")
    for r in rooms:
        xy = list(r["polygon"].exterior.coords)
        ax.add_patch(MplPolygon(xy, closed=True, fc="#d9c7ad" if r["floor"] == "wood" else "#d4d4d2",
                                ec="none", zorder=1))
    lw = max(2.0, thick * 40)
    for w in walls:
        ax.plot([w["a"][0], w["b"][0]], [w["a"][1], w["b"][1]], color="#4a4a4b", lw=lw,
                solid_capstyle="projecting", zorder=3)
    for op in openings:
        c, a, half = op["center"], op["angle"], op["width"] / 2
        dx, dy = math.cos(a) * half, math.sin(a) * half
        color = "#e8a33c" if op["kind"] == "door" else "#5aa9e6"
        ax.plot([c[0] - dx, c[0] + dx], [c[1] - dy, c[1] + dy], color=color, lw=lw * 0.8, zorder=4)
    for o in objects:
        ax.add_patch(MplPolygon(o["footprint"], closed=True, fc="#ffffff", ec="#555", lw=0.8,
                                alpha=0.85, zorder=5))
        ax.text(o["center"][0], o["center"][1], o["label_zh"] if use_zh else o["type"],
                fontsize=6, ha="center", va="center", zorder=6, color="#333")
    for r in rooms:
        if use_zh or lang != "zh":
            text = f"{r['name']}\n{r['area_label']}"
        else:  # no CJK font on this machine: fall back to ASCII
            text = f"{r['type'].upper()}\n{r['area_m2']:.1f} m2"
        ax.text(r["label_xy"][0], r["label_xy"][1], text,
                fontsize=10, ha="center", va="center", zorder=7, weight="bold", color="#222",
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=2))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.margins(0.05)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Top-down preview  (orange = door, blue = window)", fontsize=10)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
