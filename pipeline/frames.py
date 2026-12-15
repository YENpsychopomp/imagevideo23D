"""Stage 1: photos / videos -> frames/*.jpg + frames/manifest.json  (env: app)."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .common import PipelineError, warn, write_json, write_warnings

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

try:  # HEIC / HEIF support
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_OK = True
except Exception:  # pragma: no cover
    HEIF_OK = False


def display_name(path: str) -> str:
    """Original file name (drops the NNN_ order prefix added when the upload is saved)."""
    return re.sub(r"^\d{3}_", "", Path(path).name)


def classify(path: str) -> str | None:
    ext = Path(path).suffix.lower()
    if ext in VIDEO_EXT:
        return "video"
    if ext in PHOTO_EXT:
        return "photo"
    return None


def _resize_long(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1.0:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def sharpness(bgr: np.ndarray) -> float:
    grey = cv2.cvtColor(_resize_long(bgr, 512), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def _thumb(bgr: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def video_duration(path: str) -> float:
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return float(n / fps) if fps > 0 and n > 0 else 0.0


def sample_video(path: str, fps_out: float, long_side: int) -> list[dict]:
    """Decode at fps_out; keep downscaled frames (as JPEG bytes) + sharpness + thumbnail."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(fps / fps_out, 1.0)
    out, idx, next_t = [], 0, 0.0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx + 1e-6 >= next_t:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                frame = _resize_long(frame, long_side)
                ok2, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if ok2:
                    out.append({"time": idx / fps, "sharpness": sharpness(frame),
                                "thumb": _thumb(frame), "jpg": buf.tobytes(),
                                "size": frame.shape[:2]})
            next_t += step
        idx += 1
    cap.release()
    return out


def filter_video_frames(cands: list[dict], drop_ratio: float, dedup_thr: float) -> list[dict]:
    if not cands:
        return []
    # 1) drop the blurriest `drop_ratio`
    if len(cands) >= 4 and drop_ratio > 0:
        thr = np.quantile([c["sharpness"] for c in cands], drop_ratio)
        cands = [c for c in cands if c["sharpness"] >= thr]
    # 2) remove near duplicates (compared to the last kept frame)
    kept = []
    for c in cands:
        if kept and float(np.mean(np.abs(c["thumb"] - kept[-1]["thumb"]))) < dedup_thr:
            if c["sharpness"] > kept[-1]["sharpness"]:
                kept[-1] = c  # keep the sharper of two duplicates
            continue
        kept.append(c)
    return kept


def allocate_quota(durations: list[float], total: int) -> list[int]:
    """Split `total` frames over videos proportional to their duration (>=1 each)."""
    n = len(durations)
    if n == 0:
        return []
    d = np.array([max(x, 0.1) for x in durations])
    raw = d / d.sum() * total
    q = np.maximum(np.floor(raw).astype(int), 1)
    # hand out remaining slots by largest remainder
    rest = total - q.sum()
    for i in np.argsort(-(raw - np.floor(raw))):
        if rest <= 0:
            break
        q[i] += 1
        rest -= 1
    return q.tolist()


def _even_subsample(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    idx = np.round(np.linspace(0, len(items) - 1, k)).astype(int)
    return [items[i] for i in idx]


def load_photo(path: str, long_side: int) -> np.ndarray:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    s = long_side / max(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def run(inputs: list[str], out_dir: str, cfg: dict, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    warnings: list[dict] = []
    long_side = int(cfg.get("frame_long_side", 1024))

    videos = [p for p in inputs if classify(p) == "video"]
    photos = [p for p in inputs if classify(p) == "photo"]
    unknown = [p for p in inputs if classify(p) is None]
    for p in unknown:
        warn(warnings, "frames", "unsupported_file", f"不支援的檔案格式，已略過：{Path(p).name}", log)
    max_photos = int(cfg.get("max_photos", 200))
    if len(photos) > max_photos:
        warn(warnings, "frames", "too_many_photos",
             f"照片超過 {max_photos} 張，只使用前 {max_photos} 張", log)
        photos = photos[:max_photos]

    frames: list[dict] = []  # {source, type, time, sharpness, bgr|jpg}

    # ---- photos (input order) ---------------------------------------------
    for p in photos:
        if Path(p).suffix.lower() in (".heic", ".heif") and not HEIF_OK:
            warn(warnings, "frames", "heic_unsupported", f"無法讀取 HEIC：{Path(p).name}（缺 pillow-heif）", log)
            continue
        try:
            bgr = load_photo(p, long_side)
        except Exception as e:
            warn(warnings, "frames", "bad_photo", f"照片無法讀取，已略過：{Path(p).name}（{e}）", log)
            continue
        frames.append({"source": display_name(p), "type": "photo", "time": None,
                       "sharpness": sharpness(bgr), "bgr": bgr})
    log(f"photos: {len(photos)} given, {len(frames)} usable")

    # ---- videos (upload order, quota by duration) ---------------------------
    if videos:
        durations = [video_duration(v) for v in videos]
        quotas = allocate_quota(durations, int(cfg.get("max_frames", 120)))
        for v, dur, q in zip(videos, durations, quotas):
            cands = sample_video(v, float(cfg.get("video_fps", 3)), long_side)
            if not cands:
                warn(warnings, "frames", "bad_video", f"影片無法解碼，已略過：{Path(v).name}", log)
                continue
            kept = filter_video_frames(cands, float(cfg.get("blur_drop_ratio", 0.3)),
                                       float(cfg.get("dedup_threshold", 2.5)))
            kept = _even_subsample(kept, q)
            log(f"video {Path(v).name}: {dur:.1f}s, {len(cands)} sampled -> {len(kept)} kept (quota {q})")
            for c in kept:
                frames.append({"source": display_name(v), "type": "video", "time": round(c["time"], 3),
                               "sharpness": c["sharpness"], "jpg": c["jpg"], "size": c["size"]})

    if not frames:
        write_warnings(out, warnings)
        raise PipelineError("沒有可用的影格：請確認上傳的是照片（jpg/png/webp/heic）或影片（mp4/mov），且檔案沒有損壞。")

    manifest = []
    for i, f in enumerate(frames):
        name = f"{i:06d}.jpg"
        if "jpg" in f:
            (out / name).write_bytes(f["jpg"])
            h, w = f["size"]
        else:
            cv2.imwrite(str(out / name), f["bgr"], [cv2.IMWRITE_JPEG_QUALITY, 92])
            h, w = f["bgr"].shape[:2]
        manifest.append({"file": name, "source": f["source"], "type": f["type"],
                         "time": f["time"], "sharpness": round(f["sharpness"], 2), "width": w, "height": h})

    if len(frames) == 1:
        warn(warnings, "frames", "single_view", "只有一張影像：只會重建拍到的範圍，產生局部模型。", log)
    elif len(frames) < 5:
        warn(warnings, "frames", "few_frames",
             f"影格太少（{len(frames)} 張），重建可能不完整；建議環繞房間多拍幾張或錄一段影片。", log)

    write_json(out / "manifest.json", {"count": len(manifest), "frames": manifest})
    write_warnings(out, warnings)
    log(f"frames: wrote {len(manifest)} frames to {out}")
    return {"count": len(manifest), "warnings": warnings}
