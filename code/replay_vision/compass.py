"""顶部指南针方位角辅助与小地图旋转模式判别"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def circular_diff_deg(a_deg: float, b_deg: float) -> float:
    """计算两个方位角的最短有符号夹角 范围负一百八十至一百八十度"""
    return float(((float(a_deg) - float(b_deg) + 180.0) % 360.0) - 180.0)


def wrap_deg(deg: float) -> float:
    return float(float(deg) % 360.0)


def detect_minimap_rotation_mode(
    minimap_crops: Sequence[np.ndarray],
    headings_deg: Sequence[float | None],
    *,
    t_secs: Sequence[float] | None = None,
    max_dt_sec: float = 3.0,
    min_yaw_delta: float = 15.0,
    max_pairs: int = 32,
) -> tuple[str, float]:
    """用刚体二维光流对比直配与预旋内点数 判别固定北向或旋转小地图"""
    n = min(len(minimap_crops), len(headings_deg))
    sz = 96
    c = (sz - 1) / 2.0
    yy, xx = np.ogrid[:sz, :sz]
    dist2 = (xx - c) ** 2 + (yy - c) ** 2
    annulus = ((dist2 >= 13.0 ** 2) & (dist2 <= 41.0 ** 2)).astype(np.uint8) * 255
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)

    def _rigid_match(g0: np.ndarray, g1: np.ndarray) -> tuple[int, float]:
        mask = ((annulus > 0) & (g0 <= 235)).astype(np.uint8) * 255
        p0 = cv2.goodFeaturesToTrack(g0, maxCorners=80, qualityLevel=0.03, minDistance=4, mask=mask, blockSize=5)
        if p0 is None or len(p0) < 6:
            return 0, 999.0
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(15, 15), maxLevel=3, criteria=criteria)
        if p1 is None or st is None:
            return 0, 999.0
        g0p = p0[st.ravel() == 1].reshape(-1, 2)
        g1p = p1[st.ravel() == 1].reshape(-1, 2)
        if len(g0p) < 6:
            return 0, 999.0
        pb, stb, _ = cv2.calcOpticalFlowPyrLK(
            g1, g0, g1p.reshape(-1, 1, 2), None, winSize=(15, 15), maxLevel=3, criteria=criteria
        )
        if pb is None or stb is None:
            return 0, 999.0
        keep = (stb.ravel() == 1) & (np.linalg.norm(g0p - pb.reshape(-1, 2), axis=1) < 1.2)
        g0p, g1p = g0p[keep], g1p[keep]
        if len(g0p) < 6:
            return 0, 999.0
        mat, inl = cv2.estimateAffinePartial2D(
            g0p - c, g1p - c, method=cv2.RANSAC, ransacReprojThreshold=1.0, maxIters=400, confidence=0.99
        )
        if mat is None or inl is None:
            return 0, 999.0
        sc = float(np.hypot(mat[0, 0], mat[1, 0]))
        if not (0.90 <= sc <= 1.10):
            return 0, 999.0
        rot_cw = float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0])))
        return int(inl.sum()), rot_cw

    votes_rot = 0
    votes_fix = 0
    rot_ratios: list[float] = []
    checked = 0

    for i in range(1, n):
        if checked >= max_pairs:
            break
        if t_secs is not None and (t_secs[i] - t_secs[i - 1]) > max_dt_sec:
            continue
        h0, h1 = headings_deg[i - 1], headings_deg[i]
        if h0 is None or h1 is None:
            continue
        dtheta = circular_diff_deg(h1, h0)
        if abs(dtheta) < min_yaw_delta or abs(dtheta) > 150.0:
            continue
        m0, m1 = minimap_crops[i - 1], minimap_crops[i]
        if m0 is None or m1 is None or m0.size == 0 or m1.size == 0:
            continue

        r0 = cv2.resize(m0, (sz, sz), interpolation=cv2.INTER_AREA) if m0.shape[:2] != (sz, sz) else m0
        r1 = cv2.resize(m1, (sz, sz), interpolation=cv2.INTER_AREA) if m1.shape[:2] != (sz, sz) else m1
        g0 = cv2.cvtColor(r0, cv2.COLOR_BGR2GRAY) if r0.ndim == 3 else r0
        g1 = cv2.cvtColor(r1, cv2.COLOR_BGR2GRAY) if r1.ndim == 3 else r1
        if g0.dtype != np.uint8:
            g0 = np.clip(g0, 0, 255).astype(np.uint8)
        if g1.dtype != np.uint8:
            g1 = np.clip(g1, 0, 255).astype(np.uint8)

        # 分别测试直接匹配与顺时针预旋抵消视角转角后的刚体匹配
        in_dir, rot_dir = _rigid_match(g0, g1)
        rot_mat = cv2.getRotationMatrix2D((c, c), -dtheta, 1.0)
        g1_derot = cv2.warpAffine(g1, rot_mat, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        in_rot, rot_res = _rigid_match(g0, g1_derot)

        # 固定北向时直接匹配内点多且旋转角近零 旋转模式时预旋后内点多且残余角近零
        tol = max(6.0, 0.35 * abs(dtheta))
        dir_is_zero = in_dir >= 6 and abs(rot_dir) <= min(5.0, 0.25 * abs(dtheta))
        dir_tracks_rot = in_dir >= 6 and abs(circular_diff_deg(rot_dir, -dtheta)) <= tol
        derot_is_zero = in_rot >= 6 and abs(rot_res) <= tol

        if dir_tracks_rot or (derot_is_zero and not dir_is_zero) or (derot_is_zero and in_rot >= in_dir + 4):
            votes_rot += 1
            rot_ratios.append((in_dir + 1.0) / (in_rot + 1.0))
            checked += 1
        elif dir_is_zero and (not derot_is_zero or in_dir >= in_rot + 4):
            votes_fix += 1
            rot_ratios.append((in_dir + 1.0) / (in_rot + 1.0))
            checked += 1

    if votes_rot + votes_fix < 2:
        return "unknown", 1.0
    med_ratio = round(float(np.median(rot_ratios)), 4) if rot_ratios else 1.0
    if votes_rot >= max(2, int(round((votes_rot + votes_fix) * 0.65))):
        return "rotate", med_ratio
    if votes_fix >= max(2, int(round((votes_rot + votes_fix) * 0.65))):
        return "fixed_north", med_ratio
    return "unknown", med_ratio


__all__ = ["circular_diff_deg", "wrap_deg", "detect_minimap_rotation_mode"]
