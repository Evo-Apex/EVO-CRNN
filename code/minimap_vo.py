"""零 PyTorch 双路融合小地图视觉里程计（同步自 EVO-CRNN v2.2 preprocess/minimap_vo.py）。

主路：稀疏 Lucas-Kanade 光流 + 双向一致性校验 + 纯平移 RANSAC（0.01 px 级，抗 Ping / 技能圈）；
兜底：96x96 环形掩码梯度场 2D FFT 相位相关（约 0.48 ms/帧，抗毒圈线性混色）。
同时兼容 96x96 uint8 灰度、96x96x3 BGR 与压缩图像 bytes，灰度和 BGR 同场景逐比特一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

VO_SIZE = 96
VO_CENTER = (VO_SIZE - 1) / 2.0

_YY, _XX = np.mgrid[0:VO_SIZE, 0:VO_SIZE]
_RR = np.hypot(_XX - VO_CENTER, _YY - VO_CENTER)
_RING_MASK = ((_RR >= 13.0) & (_RR <= 42.0)).astype(np.uint8) * 255
_HANNING_2D = np.outer(np.hanning(VO_SIZE), np.hanning(VO_SIZE)).astype(np.float32)


@dataclass(frozen=True)
class VoStep:
    t: float
    segment_id: int
    dx_px: float | None
    dy_px: float | None
    cum_x_px: float
    cum_y_px: float
    method: str
    state: str
    confidence: float
    inliers: int
    psr: float
    dt: float


def circular_diff_deg(a_deg: float, b_deg: float) -> float:
    return float(((float(a_deg) - float(b_deg) + 180.0) % 360.0) - 180.0)


def detect_minimap_rotation_mode(
    minimap_crops: Sequence[np.ndarray],
    headings_deg: Sequence[float | None],
    *,
    t_secs: Sequence[float] | None = None,
    max_dt_sec: float = 3.0,
    min_yaw_delta: float = 20.0,
    max_pairs: int = 24,
) -> tuple[str, float]:
    """结合相邻小地图帧与指南针朝向自动判别固定北向或旋转小地图模式。"""
    n = min(len(minimap_crops), len(headings_deg))
    ratios: list[float] = []
    for i in range(1, n):
        if len(ratios) >= max_pairs:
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

        r0 = cv2.resize(m0, (VO_SIZE, VO_SIZE), interpolation=cv2.INTER_AREA) if m0.shape[:2] != (VO_SIZE, VO_SIZE) else m0
        r1 = cv2.resize(m1, (VO_SIZE, VO_SIZE), interpolation=cv2.INTER_AREA) if m1.shape[:2] != (VO_SIZE, VO_SIZE) else m1
        g0 = (cv2.cvtColor(r0, cv2.COLOR_BGR2GRAY) if r0.ndim == 3 else r0).astype(np.float32)
        g1 = (cv2.cvtColor(r1, cv2.COLOR_BGR2GRAY) if r1.ndim == 3 else r1).astype(np.float32)
        annulus = (_RR >= 14.0) & (_RR <= 40.0)
        e0 = cv2.magnitude(cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3))
        e1 = cv2.magnitude(cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3))
        rot_mat = cv2.getRotationMatrix2D((VO_CENTER, VO_CENTER), -dtheta, 1.0)
        e1_derot = cv2.warpAffine(e1, rot_mat, (VO_SIZE, VO_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        diff_direct = float(np.mean(np.abs(e0[annulus] - e1[annulus])))
        diff_derot = float(np.mean(np.abs(e0[annulus] - e1_derot[annulus])))
        if max(diff_direct, diff_derot) > 1e-3:
            ratios.append((diff_derot + 1e-3) / (diff_direct + 1e-3))

    if len(ratios) < 2:
        return "unknown", 1.0
    med = float(np.median(ratios))
    if med < 0.85:
        return "rotate", round(med, 4)
    if med > 1.08:
        return "fixed_north", round(med, 4)
    return "unknown", round(med, 4)


def decode_minimap_frame_96(frame: np.ndarray | bytes | bytearray | memoryview | None) -> np.ndarray | None:
    if frame is None:
        return None
    if isinstance(frame, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(frame, dtype=np.uint8)
        if buf.size == 0:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if img is None or img.size == 0:
            return None
    else:
        img = np.asarray(frame)
        if img.size == 0:
            return None
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.ndim != 2:
            return None
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape != (VO_SIZE, VO_SIZE):
        img = cv2.resize(img, (VO_SIZE, VO_SIZE), interpolation=cv2.INTER_AREA)
    return img


def derotate_minimap_96(gray_96: np.ndarray, heading_deg: float) -> np.ndarray:
    rot_mat = cv2.getRotationMatrix2D((VO_CENTER, VO_CENTER), -float(heading_deg), 1.0)
    return cv2.warpAffine(
        gray_96,
        rot_mat,
        (VO_SIZE, VO_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _build_mask_and_grad(gray_96: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = ((_RING_MASK > 0) & (gray_96 <= 235)).astype(np.uint8) * 255
    gf = gray_96.astype(np.float32)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy) * (mask > 0).astype(np.float32)
    return mask, mag


def estimate_vo_step_lk_ransac(
    g1: np.ndarray,
    g2: np.ndarray,
    mask1: np.ndarray,
    *,
    max_corners: int = 60,
    fb_tol_px: float = 1.0,
    ransac_tol_px: float = 0.8,
    min_inliers: int = 6,
    min_inlier_ratio: float = 0.35,
) -> tuple[bool, float, float, int, float]:
    pts0 = cv2.goodFeaturesToTrack(
        g1,
        maxCorners=max_corners,
        qualityLevel=0.04,
        minDistance=5,
        mask=mask1,
        blockSize=5,
    )
    if pts0 is None or len(pts0) < min_inliers:
        return False, 0.0, 0.0, 0, 0.0

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
    pts1, st, _ = cv2.calcOpticalFlowPyrLK(
        g1, g2, pts0, None, winSize=(13, 13), maxLevel=2, criteria=criteria
    )
    if pts1 is None or st is None:
        return False, 0.0, 0.0, 0, 0.0

    ok_fwd = st.ravel() == 1
    good0 = pts0[ok_fwd].reshape(-1, 2)
    good1 = pts1[ok_fwd].reshape(-1, 2)
    if len(good0) < min_inliers:
        return False, 0.0, 0.0, len(good0), 0.0

    pts0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(
        g2, g1, good1.reshape(-1, 1, 2), None, winSize=(13, 13), maxLevel=2, criteria=criteria
    )
    if pts0_back is None or st_b is None:
        return False, 0.0, 0.0, 0, 0.0

    fb_err = np.linalg.norm(good0 - pts0_back.reshape(-1, 2), axis=1)
    keep = (st_b.ravel() == 1) & (fb_err < fb_tol_px)
    good0 = good0[keep]
    good1 = good1[keep]
    if len(good0) < min_inliers:
        return False, 0.0, 0.0, len(good0), 0.0

    flow = good1 - good0
    best_inliers = np.zeros(len(flow), dtype=bool)
    for k in range(len(flow)):
        inl = np.hypot(flow[:, 0] - flow[k, 0], flow[:, 1] - flow[k, 1]) <= ransac_tol_px
        if inl.sum() > best_inliers.sum():
            best_inliers = inl

    n_in = int(best_inliers.sum())
    ratio = float(n_in / max(len(flow), 1))
    if n_in < min_inliers or ratio < min_inlier_ratio:
        return False, 0.0, 0.0, n_in, ratio

    tx, ty = np.median(flow[best_inliers], axis=0)
    return True, float(-tx), float(-ty), n_in, ratio


def estimate_vo_step_fft(mag1: np.ndarray, mag2: np.ndarray) -> tuple[float, float, float]:
    f1 = mag1 * _HANNING_2D
    f2 = mag2 * _HANNING_2D
    if float(f1.max()) < 1e-3 or float(f2.max()) < 1e-3:
        return 0.0, 0.0, 0.0

    (tx, ty), _ = cv2.phaseCorrelate(f1, f2)
    F1 = np.fft.rfft2(f1)
    F2 = np.fft.rfft2(f2)
    cross = F2 * np.conj(F1)
    cross /= np.abs(cross) + 1e-6
    corr = np.fft.fftshift(np.fft.irfft2(cross, s=(VO_SIZE, VO_SIZE)))
    cy, cx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = float(corr[cy, cx])
    sidelobe = corr.copy()
    sidelobe[max(0, cy - 4) : min(VO_SIZE, cy + 5), max(0, cx - 4) : min(VO_SIZE, cx + 5)] = np.nan
    mu = float(np.nanmean(sidelobe))
    sd = float(np.nanstd(sidelobe)) + 1e-8
    psr = (peak - mu) / sd
    return float(-tx), float(-ty), float(psr)


def estimate_trajectory_odometry(
    frames_96: Sequence[np.ndarray | bytes | bytearray | memoryview | None],
    t_secs: Sequence[float],
    segment_ids: Sequence[int],
    *,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    max_dt_sec: float = 4.0,
    max_speed_px_per_sec: float = 28.0,
    min_lk_inliers: int = 6,
    min_fft_psr: float = 8.0,
) -> list[VoStep]:
    """统一入口：输出北向地图坐标系下的小地图相对位移序列 跨 segment 自动重置防假连线。"""
    n = len(frames_96)
    if n == 0:
        return []
    if len(t_secs) != n or len(segment_ids) != n:
        raise ValueError("frames_96, t_secs, and segment_ids must have equal length")
    if headings_deg is not None and len(headings_deg) != n:
        raise ValueError("headings_deg must match frames_96 length when provided")

    decoded = [decode_minimap_frame_96(f) for f in frames_96]

    use_rotate = False
    if minimap_rotate is True:
        use_rotate = True
    elif minimap_rotate is None and headings_deg is not None:
        valid_pairs = [
            (decoded[i], headings_deg[i], t_secs[i])
            for i in range(n)
            if decoded[i] is not None and headings_deg[i] is not None
        ]
        if len(valid_pairs) >= 4:
            mode, _ = detect_minimap_rotation_mode(
                [p[0] for p in valid_pairs],  # type: ignore[misc]
                [p[1] for p in valid_pairs],
                t_secs=[p[2] for p in valid_pairs],
                max_dt_sec=max_dt_sec,
            )
            use_rotate = mode == "rotate"

    prepped: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
    for i in range(n):
        g = decoded[i]
        if g is None:
            prepped.append(None)
            continue
        if use_rotate:
            h = headings_deg[i] if headings_deg is not None else None
            if h is None:
                prepped.append(None)
                continue
            g = derotate_minimap_96(g, float(h))
        mask, mag = _build_mask_and_grad(g)
        prepped.append((g, mask, mag))

    steps: list[VoStep] = []
    cum_x = 0.0
    cum_y = 0.0
    prev_seg: int | None = None

    for i in range(n):
        t_cur = float(t_secs[i])
        seg_cur = int(segment_ids[i])

        if prev_seg is None or seg_cur != prev_seg:
            cum_x = 0.0
            cum_y = 0.0
            prev_seg = seg_cur
            if prepped[i] is None:
                steps.append(VoStep(t_cur, seg_cur, None, None, 0.0, 0.0, "lost", "lost", 0.0, 0, 0.0, 0.0))
            else:
                steps.append(VoStep(t_cur, seg_cur, 0.0, 0.0, 0.0, 0.0, "anchor", "locked", 1.0, 0, 0.0, 0.0))
            continue

        dt = t_cur - float(t_secs[i - 1])
        p_prev = prepped[i - 1]
        p_cur = prepped[i]
        if p_prev is None or p_cur is None or dt <= 0.0 or dt > max_dt_sec:
            steps.append(
                VoStep(t_cur, seg_cur, None, None, round(cum_x, 4), round(cum_y, 4), "lost", "lost", 0.0, 0, 0.0, round(max(dt, 0.0), 4))
            )
            continue

        g1, mask1, mag1 = p_prev
        g2, _, mag2 = p_cur
        max_step = max(6.0, float(max_speed_px_per_sec) * max(dt, 0.25))

        lk_ok, lx, ly, n_in, in_ratio = estimate_vo_step_lk_ransac(g1, g2, mask1, min_inliers=min_lk_inliers)
        lk_step_ok = lk_ok and (float(np.hypot(lx, ly)) <= max_step)

        dx_out: float | None = None
        dy_out: float | None = None
        method = "lost"
        state = "lost"
        conf = 0.0
        psr = 0.0

        if lk_step_ok and n_in >= 12:
            dx_out, dy_out = lx, ly
            method = "lk_ransac"
            state = "locked"
            conf = min(1.0, 0.65 + 0.35 * min(1.0, n_in / 35.0) * in_ratio)
        else:
            fx, fy, psr = estimate_vo_step_fft(mag1, mag2)
            fft_step_ok = (psr >= min_fft_psr) and (float(np.hypot(fx, fy)) <= max_step)
            if lk_step_ok:
                if fft_step_ok and psr >= 18.0 and float(np.hypot(lx - fx, ly - fy)) > 3.5:
                    dx_out, dy_out = fx, fy
                    method = "fft_fallback"
                    state = "locked"
                    conf = min(1.0, psr / 45.0)
                else:
                    dx_out, dy_out = lx, ly
                    method = "lk_ransac"
                    state = "locked" if (n_in >= 8 or (fft_step_ok and float(np.hypot(lx - fx, ly - fy)) <= 2.0)) else "estimated"
                    conf = min(1.0, 0.55 + 0.35 * min(1.0, n_in / 20.0))
            elif fft_step_ok:
                dx_out, dy_out = fx, fy
                method = "fft_fallback"
                state = "locked" if psr >= 14.0 else "estimated"
                conf = min(1.0, psr / 45.0)

        if dx_out is not None and dy_out is not None:
            cum_x += dx_out
            cum_y += dy_out
            dx_out = round(dx_out, 4)
            dy_out = round(dy_out, 4)

        steps.append(
            VoStep(
                t=t_cur,
                segment_id=seg_cur,
                dx_px=dx_out,
                dy_px=dy_out,
                cum_x_px=round(cum_x, 4),
                cum_y_px=round(cum_y, 4),
                method=method,
                state=state,
                confidence=round(conf, 4),
                inliers=n_in,
                psr=round(psr, 2),
                dt=round(dt, 4),
            )
        )

    return steps
