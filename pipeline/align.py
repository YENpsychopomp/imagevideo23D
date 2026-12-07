"""Stage 3: recon/points.ply -> aligned/{scene_points,viewer_points}.ply + transform.json (env: app)

Output convention (what SpatialLM expects): z up, walls parallel to x/y, 1 unit = 1 m,
floor at z = 0.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d

from .common import PipelineError, read_json, warn, write_json, write_ply, write_warnings


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def rotation_between(a, b) -> np.ndarray:
    """Rotation matrix taking unit vector a onto unit vector b (Rodrigues)."""
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1 + 1e-9:  # opposite: rotate 180 deg about any axis orthogonal to a
        axis = _unit(np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]))
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def camera_up(cameras: list[dict]) -> np.ndarray | None:
    """Mean of the cameras' up vectors: OpenCV camera -Y expressed in world."""
    ups = []
    for c in cameras:
        T = np.asarray(c["camera_pose"], dtype=np.float64)
        ups.append(T[:3, :3] @ np.array([0.0, -1.0, 0.0]))
    if not ups:
        return None
    return _unit(np.mean(ups, axis=0))


def find_plane(pcd: o3d.geometry.PointCloud, ref_normal: np.ndarray, max_angle_deg: float,
               dist: float = 0.03, tries: int = 3, min_inliers: int = 500):
    """RANSAC planes in `pcd`; return (normal oriented like ref, inlier idx) of the first
    plane whose normal is within max_angle of ref_normal, else (None, None)."""
    rest = pcd
    index_map = np.arange(len(pcd.points))
    for _ in range(tries):
        if len(rest.points) < min_inliers:
            break
        model, inl = rest.segment_plane(distance_threshold=dist, ransac_n=3, num_iterations=1000)
        if len(inl) < min_inliers:
            break
        n = _unit(model[:3])
        if np.dot(n, ref_normal) < 0:
            n = -n
        ang = np.degrees(np.arccos(np.clip(np.dot(n, ref_normal), -1, 1)))
        if ang < max_angle_deg:
            return n, index_map[np.asarray(inl)]
        keep = np.setdiff1d(np.arange(len(rest.points)), inl)
        rest = rest.select_by_index(keep)
        index_map = index_map[keep]
    return None, None


def manhattan_angle(pts: np.ndarray, log=print) -> float | None:
    """Dominant wall direction (radians, in [0, pi/2)) from horizontal-pointing normals."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd = pcd.voxel_down_sample(0.04)
    if len(pcd.points) < 50:
        return None
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=30))
    n = np.asarray(pcd.normals)
    horiz = n[np.abs(n[:, 2]) < 0.2]
    if len(horiz) < 100:
        return None
    ang = np.mod(np.arctan2(horiz[:, 1], horiz[:, 0]), np.pi / 2)  # 90 deg period
    hist, edges = np.histogram(ang, bins=90, range=(0, np.pi / 2))
    k = np.array([1, 2, 3, 2, 1], float)
    smooth = np.convolve(np.concatenate([hist[-2:], hist, hist[:2]]), k / k.sum(), mode="valid")
    peak = (edges[np.argmax(smooth)] + edges[np.argmax(smooth) + 1]) / 2
    # refine: circular mean (period 90 deg) of angles within +-5 deg of the peak
    d = np.angle(np.exp(1j * 4 * (ang - peak))) / 4
    near = np.abs(d) < np.radians(5)
    if near.sum() > 10:
        peak = peak + np.angle(np.mean(np.exp(1j * 4 * d[near]))) / 4
    log(f"manhattan: {len(horiz)} horizontal normals, peak {np.degrees(peak):.1f} deg")
    return float(np.mod(peak, np.pi / 2))


def run(recon_dir: str, out_dir: str, cfg: dict, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    warnings: list[dict] = []

    pcd = o3d.io.read_point_cloud(str(Path(recon_dir) / "points.ply"))
    pts = np.asarray(pcd.points, dtype=np.float64)
    cols = np.asarray(pcd.colors) if pcd.has_colors() else np.full_like(pts, 0.6)
    if len(pts) < 100:
        raise PipelineError("3D 重建的點太少，無法對齊。請多拍幾張不同角度、光線充足的照片或影片。")
    cams = read_json(Path(recon_dir) / "cameras.json")["cameras"]
    log(f"align: {len(pts)} points, {len(cams)} cameras")

    # 1) initial up from cameras -------------------------------------------
    up = camera_up(cams)
    if up is None:
        up = np.array([0, -1.0, 0])

    # 2) floor plane among the lowest points ---------------------------------
    h = pts @ up
    low = h <= np.quantile(h, 0.25)
    low_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[low]))
    low_pcd = low_pcd.voxel_down_sample(0.02)
    floor_n, floor_inl = find_plane(low_pcd, up, 20.0, dist=0.03,
                                    min_inliers=max(200, len(low_pcd.points) // 50))
    floor_found = floor_n is not None
    if floor_found:
        up = floor_n
        floor_pts_up = np.asarray(low_pcd.points)[floor_inl]
        log(f"floor plane found ({len(floor_inl)} inliers)")
    else:
        warn(warnings, "align", "no_floor", "找不到地板，已改用相機方向估計上方向。", log)

    # 3) rotate up -> +Z, floor -> z=0 ---------------------------------------
    R1 = rotation_between(up, [0, 0, 1])
    p = pts @ R1.T
    if floor_found:
        z0 = float(np.median(floor_pts_up @ R1.T[:, 2]))
    else:
        z0 = float(np.quantile(p[:, 2], 0.01))
    p[:, 2] -= z0

    # 4) Manhattan alignment around z ----------------------------------------
    theta = manhattan_angle(p[(p[:, 2] > 0.2)], log)
    if theta is None:
        theta = 0.0
        warn(warnings, "align", "no_manhattan", "找不到足夠的牆面，牆的方向未對齊（可能影響格局辨識）。", log)
    Rz = rot_z(-theta)
    p = p @ Rz.T
    R = Rz @ R1
    t = Rz @ np.array([0, 0, -z0])

    # 5) scale check by ceiling height ----------------------------------------
    ceil = None
    top = p[p[:, 2] > np.quantile(p[:, 2], 0.9)]
    if len(top) > 500:
        top_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(top)).voxel_down_sample(0.03)
        cn, cinl = find_plane(top_pcd, np.array([0, 0, 1.0]), 10.0, dist=0.03,
                              min_inliers=max(200, len(top_pcd.points) // 10))
        if cn is not None:
            ceil = float(np.median(np.asarray(top_pcd.points)[cinl][:, 2]))
            log(f"ceiling plane at {ceil:.2f} m")
    if ceil is None:
        ceil = float(np.quantile(p[:, 2], 0.99))
        log(f"ceiling (99th percentile z) at {ceil:.2f} m")
    scale = 1.0
    cmin, cmax = float(cfg.get("ceiling_min", 2.2)), float(cfg.get("ceiling_max", 3.5))
    default_ceiling = float(cfg.get("default_ceiling", 2.7))
    if not (cmin <= ceil <= cmax) and ceil > 0.05:
        scale = default_ceiling / ceil
        warn(warnings, "align", "rescaled",
             f"估計的天花板高度 {ceil:.2f} m 不合理，已等比縮放成 {default_ceiling} m（尺寸可能有誤差）。", log)
        p *= scale
        t *= scale
        ceil = default_ceiling

    # 6) cleanup ----------------------------------------------------------
    keep = (p[:, 2] >= -0.1) & (p[:, 2] <= ceil + 0.1)
    p, c = p[keep], cols[keep]
    clean = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
    clean.colors = o3d.utility.Vector3dVector(c)
    clean = clean.voxel_down_sample(0.0075)  # speeds up SOR on dense clouds; finer than final voxel
    clean, _ = clean.remove_statistical_outlier(nb_neighbors=10, std_ratio=1.5)
    clean = clean.voxel_down_sample(float(cfg.get("voxel_size", 0.015)))
    sp = np.asarray(clean.points)
    sc = np.asarray(clean.colors)
    if len(sp) < 100:
        raise PipelineError("清理後剩下的點太少，無法辨識格局。請重拍光線充足、涵蓋地板與牆面的影像。")
    log(f"cleaned cloud: {len(sp)} points, extent {np.ptp(sp, axis=0).round(2).tolist()} m")

    write_ply(out / "scene_points.ply", sp, sc)
    vmax = int(cfg.get("viewer_max_points", 500_000))
    if len(sp) > vmax:
        sel = np.random.default_rng(0).choice(len(sp), vmax, replace=False)
        write_ply(out / "viewer_points.ply", sp[sel], sc[sel])
    else:
        write_ply(out / "viewer_points.ply", sp, sc)

    # 7) transform: p_aligned = scale * (R @ p + t/scale) = M @ [p,1] -----
    M = np.eye(4)
    M[:3, :3] = scale * R
    M[:3, 3] = t
    aligned_cams = []
    for cam in cams:
        T = np.asarray(cam["camera_pose"], dtype=np.float64)
        Ta = np.eye(4)
        Ta[:3, :3] = R @ T[:3, :3]
        Ta[:3, 3] = (M @ np.append(T[:3, 3], 1.0))[:3]
        aligned_cams.append({"file": cam["file"], "camera_pose": Ta.tolist()})
    write_json(out / "transform.json", {
        "matrix": M.tolist(), "rotation": R.tolist(), "scale": scale,
        "floor_found": floor_found, "manhattan_angle_deg": float(np.degrees(theta)),
        "ceiling_height": ceil, "cameras": aligned_cams,
    })
    write_warnings(out, warnings)
    return {"points": len(sp), "ceiling_height": ceil, "warnings": warnings}
