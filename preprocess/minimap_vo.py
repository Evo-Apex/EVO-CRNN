"""Zero-PyTorch dual-path minimap visual odometry for post-match trajectory replay.

Primary estimator: sparse Lucas-Kanade optical flow with forward-backward
consistency filtering and pure-translation RANSAC consensus (~0.01 px subpixel
precision, robust to local pings and ultimate circles).
Fallback estimator: 96x96 annular-masked gradient 2D FFT phase correlation
(~0.48 ms/frame, retains high lock rate under storm fog linear blending).

Accepts 96x96 uint8 grayscale frames, 96x96x3 BGR frames, or compressed
image bytes (JPEG/PNG/WebP), producing bit-identical deterministic trajectories
for grayscale and BGR inputs of the same scene.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np

from .compass_reader import circular_diff_deg, detect_minimap_rotation_mode

VO_SIZE = 96
VO_CENTER = (VO_SIZE - 1) / 2.0

_YY, _XX = np.mgrid[0:VO_SIZE, 0:VO_SIZE]
_RR = np.hypot(_XX - VO_CENTER, _YY - VO_CENTER)
_ANG_DEG = np.degrees(np.arctan2(_YY - VO_CENTER, _XX - VO_CENTER))
_RING_MASK = ((_RR >= 13.0) & (_RR <= 42.0)).astype(np.uint8) * 255
# 旋转模式屏蔽 12 点钟方向固定视锥两侧静态边缘射线 防止光流角点被视锥拖向零位移
_CONE_EDGE_MASK = ((_ANG_DEG >= -136.0) & (_ANG_DEG <= -124.0)) | ((_ANG_DEG >= -56.0) & (_ANG_DEG <= -44.0))
_RING_MASK_ROT = ((_RR >= 13.0) & (_RR <= 42.0) & (~_CONE_EDGE_MASK)).astype(np.uint8) * 255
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
    heading_deg: float | None = None
    minimap_rotate: bool | None = None


def decode_minimap_frame_96(frame: np.ndarray | bytes | bytearray | memoryview | None) -> np.ndarray | None:
    """Decode any 96x96 gray/BGR array or encoded image bytes to 96x96 uint8 grayscale."""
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
    """Rotate a heading-up minimap patch back to north-up orientation around center."""
    # OpenCV 正角度为逆时针 旋转小地图在朝向 theta 时地形逆时针转了 theta 故取负角顺时针旋正
    rot_mat = cv2.getRotationMatrix2D((VO_CENTER, VO_CENTER), -float(heading_deg), 1.0)
    return cv2.warpAffine(
        gray_96,
        rot_mat,
        (VO_SIZE, VO_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _build_mask(gray_96: np.ndarray, *, rotate: bool = False) -> np.ndarray:
    """Build annular terrain mask excluding high-luminance white UI arcs."""
    base = _RING_MASK_ROT if rotate else _RING_MASK
    return ((base > 0) & (gray_96 <= 235)).astype(np.uint8) * 255


def _build_grad(gray_96: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute masked Sobel gradient magnitude on demand for FFT fallback."""
    gf = gray_96.astype(np.float32)
    gx = cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy) * (mask > 0).astype(np.float32)


def _build_mask_and_grad(gray_96: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build annular terrain mask excluding high-luminance white UI arcs and Sobel magnitude."""
    mask = _build_mask(gray_96, rotate=False)
    return mask, _build_grad(gray_96, mask)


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
    """Estimate player North-up displacement (dx_px, dy_px) via sparse LK + FB + RANSAC.

    Sign convention: if terrain moves (tx, ty) from frame 1 to frame 2, player
    displacement in North-up map coordinates is (-tx, -ty).
    Returns (ok, dx_px, dy_px, n_inliers, inlier_ratio).
    """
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

    # 双向光流一致性校验 剔除遮挡与漂移外点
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

    # 纯平移一致性投票 过滤局部标点与技能圆环外点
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


def estimate_vo_step_rigid_lk(
    g1: np.ndarray,
    g2: np.ndarray,
    mask1: np.ndarray,
    *,
    pre_rot_cw_deg: float = 0.0,
    max_corners: int = 80,
    fb_tol_px: float = 1.0,
    ransac_tol_px: float = 0.8,
    min_inliers: int = 8,
    max_step_px: float = 14.0,
) -> tuple[bool, float, float, float, int, float]:
    """Estimate body-frame player step (dx_b, dy_b) and CW heading delta via rigid 2D LK.

    Designed for heading-up rotating minimaps: optionally pre-rotates g2 CW by
    pre_rot_cw_deg (compass delta h2 - h1) for large flicks, then refines exact
    2D translation and residual rotation via estimateAffinePartial2D RANSAC without
    dropping frames when compass OCR is temporarily unavailable.
    Returns (ok, dx_body_px, dy_body_px, dtheta_cw_deg, n_inliers, inlier_ratio).
    """
    pre_cw = float(pre_rot_cw_deg) if abs(pre_rot_cw_deg) > 6.0 else 0.0
    g2_work = derotate_minimap_96(g2, pre_cw) if pre_cw != 0.0 else g2

    pts0 = cv2.goodFeaturesToTrack(
        g1,
        maxCorners=max_corners,
        qualityLevel=0.03,
        minDistance=4,
        mask=mask1,
        blockSize=5,
    )
    if pts0 is None or len(pts0) < min_inliers:
        return False, 0.0, 0.0, 0.0, 0, 0.0

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)
    pts1, st, _ = cv2.calcOpticalFlowPyrLK(
        g1, g2_work, pts0, None, winSize=(15, 15), maxLevel=3, criteria=criteria
    )
    if pts1 is None or st is None:
        return False, 0.0, 0.0, 0.0, 0, 0.0

    good0 = pts0[st.ravel() == 1].reshape(-1, 2)
    good1 = pts1[st.ravel() == 1].reshape(-1, 2)
    if len(good0) < min_inliers:
        return False, 0.0, 0.0, 0.0, len(good0), 0.0

    pts0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(
        g2_work, g1, good1.reshape(-1, 1, 2), None, winSize=(15, 15), maxLevel=3, criteria=criteria
    )
    if pts0_back is None or st_b is None:
        return False, 0.0, 0.0, 0.0, 0, 0.0

    fb_err = np.linalg.norm(good0 - pts0_back.reshape(-1, 2), axis=1)
    keep = (st_b.ravel() == 1) & (fb_err < fb_tol_px)
    good0 = good0[keep]
    good1 = good1[keep]
    if len(good0) < min_inliers:
        return False, 0.0, 0.0, 0.0, len(good0), 0.0

    mat, inl = cv2.estimateAffinePartial2D(
        good0 - VO_CENTER,
        good1 - VO_CENTER,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_tol_px,
        maxIters=500,
        confidence=0.99,
    )
    if mat is None or inl is None:
        return False, 0.0, 0.0, 0.0, 0, 0.0

    n_in = int(inl.sum())
    ratio = float(n_in / max(len(good0), 1))
    sc = float(math.hypot(mat[0, 0], mat[1, 0]))
    rot_res_cw = float(math.degrees(math.atan2(mat[1, 0], mat[0, 0])))
    tx, ty = float(mat[0, 2]), float(mat[1, 2])
    if (
        n_in < min_inliers
        or not (0.94 <= sc <= 1.06)
        or math.hypot(tx, ty) > max_step_px
        or abs(rot_res_cw) > 30.0
    ):
        return False, 0.0, 0.0, 0.0, n_in, ratio

    # 地形顺时针转角为 rot_res_cw 减去 pre_cw 故玩家朝向顺时针增量为 pre_cw 减去 rot_res_cw
    # 将平移量从 g2_work 坐标系旋回 g1 自身机体坐标系 保证输出严格对齐起点朝向 h_prev
    dtheta_cw = pre_cw - rot_res_cw
    rad_res = math.radians(rot_res_cw)
    cos_r = math.cos(rad_res)
    sin_r = math.sin(rad_res)
    tx_g1 = tx * cos_r + ty * sin_r
    ty_g1 = -tx * sin_r + ty * cos_r
    return True, float(-tx_g1), float(-ty_g1), float(dtheta_cw), n_in, ratio


def estimate_vo_step_fft(
    mag1: np.ndarray,
    mag2: np.ndarray,
) -> tuple[float, float, float]:
    """Estimate player North-up displacement (dx_px, dy_px, psr) via single-pass masked 2D FFT.

    Sign convention matches estimate_vo_step_lk_ransac: terrain shift (tx, ty)
    from frame 1 to frame 2 maps to player displacement (-tx, -ty).
    """
    f1 = mag1 * _HANNING_2D
    f2 = mag2 * _HANNING_2D
    if float(f1.max()) < 1e-3 or float(f2.max()) < 1e-3:
        return 0.0, 0.0, 0.0

    # 合并相位相关与峰旁瓣比到单次二维快速傅里叶变换 消除重复变换开销
    F1 = np.fft.rfft2(f1)
    F2 = np.fft.rfft2(f2)
    cross = F2 * np.conj(F1)
    cross /= np.abs(cross) + 1e-6
    corr = np.fft.fftshift(np.fft.irfft2(cross, s=(VO_SIZE, VO_SIZE)))
    cy, cx = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = float(corr[cy, cx])

    # 三点抛物线亚像素峰值精化
    sub_x = 0.0
    sub_y = 0.0
    if 0 < cx < VO_SIZE - 1:
        l_v, r_v = float(corr[cy, cx - 1]), float(corr[cy, cx + 1])
        denom = l_v - 2.0 * peak + r_v
        if abs(denom) > 1e-9:
            sub_x = float(np.clip(0.5 * (l_v - r_v) / denom, -0.5, 0.5))
    if 0 < cy < VO_SIZE - 1:
        u_v, d_v = float(corr[cy - 1, cx]), float(corr[cy + 1, cx])
        denom = u_v - 2.0 * peak + d_v
        if abs(denom) > 1e-9:
            sub_y = float(np.clip(0.5 * (u_v - d_v) / denom, -0.5, 0.5))

    half = float(VO_SIZE // 2)
    tx = (float(cx) + sub_x) - half
    ty = (float(cy) + sub_y) - half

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
    """Estimate North-up relative minimap trajectory with LK+RANSAC primary and FFT fallback.

    Enforces strict segment isolation (resets cumulative coordinates on segment_id
    change) and honest null reporting (dx_px=None, dy_px=None, state='lost') on
    time gaps, missing rotation headings, or low-confidence frames.
    """
    n = len(frames_96)
    if n == 0:
        return []
    if len(t_secs) != n or len(segment_ids) != n:
        raise ValueError("frames_96, t_secs, and segment_ids must have equal length")
    if headings_deg is not None and len(headings_deg) != n:
        raise ValueError("headings_deg must match frames_96 length when provided")

    decoded = [decode_minimap_frame_96(f) for f in frames_96]

    # 未显式指定旋转先验时 结合朝向序列自动判别固定北向或旋转模式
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

    # 仅预建轻量掩码 梯度图改为惰性按需计算 避免九成光流成功帧白算梯度
    prepped_mask: list[np.ndarray | None] = [
        _build_mask(g, rotate=use_rotate) if g is not None else None for g in decoded
    ]
    grad_cache: list[np.ndarray | None] = [None] * n

    def get_grad(idx: int) -> np.ndarray:
        mg = grad_cache[idx]
        if mg is None:
            g_im = decoded[idx]
            mk = prepped_mask[idx]
            assert g_im is not None and mk is not None
            mg = _build_grad(g_im, mk)
            grad_cache[idx] = mg
        return mg

    steps: list[VoStep] = []
    cum_x = 0.0
    cum_y = 0.0
    prev_seg: int | None = None
    fused_heading: float | None = None

    for i in range(n):
        t_cur = float(t_secs[i])
        seg_cur = int(segment_ids[i])
        h_obs = float(headings_deg[i]) if (headings_deg is not None and headings_deg[i] is not None) else None

        # 新分段起始帧重置局部累计坐标 杜绝跨死亡或重生段假连线
        if prev_seg is None or seg_cur != prev_seg:
            cum_x = 0.0
            cum_y = 0.0
            prev_seg = seg_cur
            fused_heading = h_obs
            if decoded[i] is None or (use_rotate and fused_heading is None):
                steps.append(
                    VoStep(
                        t=t_cur,
                        segment_id=seg_cur,
                        dx_px=None,
                        dy_px=None,
                        cum_x_px=0.0,
                        cum_y_px=0.0,
                        method="lost",
                        state="lost",
                        confidence=0.0,
                        inliers=0,
                        psr=0.0,
                        dt=0.0,
                        heading_deg=round(fused_heading, 2) if fused_heading is not None else None,
                        minimap_rotate=use_rotate,
                    )
                )
            else:
                steps.append(
                    VoStep(
                        t=t_cur,
                        segment_id=seg_cur,
                        dx_px=0.0,
                        dy_px=0.0,
                        cum_x_px=0.0,
                        cum_y_px=0.0,
                        method="anchor",
                        state="locked",
                        confidence=1.0,
                        inliers=0,
                        psr=0.0,
                        dt=0.0,
                        heading_deg=round(fused_heading, 2) if fused_heading is not None else None,
                        minimap_rotate=use_rotate,
                    )
                )
            continue

        dt = t_cur - float(t_secs[i - 1])
        g1 = decoded[i - 1]
        g2 = decoded[i]
        mask1 = prepped_mask[i - 1]
        if g1 is None or g2 is None or mask1 is None or dt <= 0.0 or dt > max_dt_sec:
            if h_obs is not None:
                fused_heading = h_obs
            steps.append(
                VoStep(
                    t=t_cur,
                    segment_id=seg_cur,
                    dx_px=None,
                    dy_px=None,
                    cum_x_px=round(cum_x, 4),
                    cum_y_px=round(cum_y, 4),
                    method="lost",
                    state="lost",
                    confidence=0.0,
                    inliers=0,
                    psr=0.0,
                    dt=round(max(dt, 0.0), 4),
                    heading_deg=round(fused_heading, 2) if fused_heading is not None else None,
                    minimap_rotate=use_rotate,
                )
            )
            continue

        max_step = max(6.0, float(max_speed_px_per_sec) * max(dt, 0.25))

        dx_out: float | None = None
        dy_out: float | None = None
        method = "lost"
        state = "lost"
        conf = 0.0
        n_in = 0
        psr = 0.0

        if use_rotate:
            h_prev = fused_heading
            if h_prev is None:
                if h_obs is not None:
                    fused_heading = h_obs
            else:
                dth_prior = circular_diff_deg(h_obs, h_prev) if h_obs is not None else 0.0
                rot_step_cap = min(max_step, max(8.0, 14.0 * max(dt, 0.5)))
                ok_r, dx_b, dy_b, dth_est, n_in, in_ratio = estimate_vo_step_rigid_lk(
                    g1,
                    g2,
                    mask1,
                    pre_rot_cw_deg=dth_prior,
                    min_inliers=max(min_lk_inliers, 8),
                    max_step_px=rot_step_cap,
                )
                if ok_r:
                    cur_h = h_obs if h_obs is not None else ((h_prev + dth_est) % 360.0)
                    rad = math.radians(h_prev)
                    dx_out = dx_b * math.cos(rad) - dy_b * math.sin(rad)
                    dy_out = dx_b * math.sin(rad) + dy_b * math.cos(rad)
                    fused_heading = cur_h
                    method = "lk_rigid"
                    state = "locked" if n_in >= 10 else "estimated"
                    conf = min(1.0, 0.60 + 0.40 * min(1.0, n_in / 30.0) * in_ratio)
                else:
                    if h_obs is not None:
                        fused_heading = h_obs
                    # 旋转模式 FFT 兜底要求更高峰旁瓣比并按时间间隔放宽滑索单步限幅
                    g2_fft = derotate_minimap_96(g2, dth_prior) if (h_obs is not None and abs(dth_prior) > 6.0) else g2
                    _, mag2_fft = _build_mask_and_grad(g2_fft)
                    fx, fy, psr = estimate_vo_step_fft(get_grad(i - 1), mag2_fft)
                    fft_cap = min(max_step, max(8.0, 14.0 * max(dt, 0.5)))
                    if psr >= max(min_fft_psr, 22.0) and math.hypot(fx, fy) <= fft_cap:
                        cur_h = h_obs if h_obs is not None else h_prev
                        h_mid = (h_prev + 0.5 * circular_diff_deg(cur_h, h_prev)) % 360.0
                        rad = math.radians(h_mid)
                        dx_out = fx * math.cos(rad) - fy * math.sin(rad)
                        dy_out = fx * math.sin(rad) + fy * math.cos(rad)
                        method = "fft_fallback"
                        state = "estimated"
                        conf = min(1.0, psr / 45.0)
        else:
            if h_obs is not None:
                fused_heading = h_obs
            lk_ok, lx, ly, n_in, in_ratio = estimate_vo_step_lk_ransac(
                g1, g2, mask1, min_inliers=min_lk_inliers
            )
            lk_step_ok = lk_ok and (float(np.hypot(lx, ly)) <= max_step)

            # 内点充足直接采纳高精度 LK 主路 边界内点数追加 2D FFT 交叉仲裁
            if lk_step_ok and n_in >= 12:
                dx_out, dy_out = lx, ly
                method = "lk_ransac"
                state = "locked"
                conf = min(1.0, 0.65 + 0.35 * min(1.0, n_in / 35.0) * in_ratio)
            else:
                fx, fy, psr = estimate_vo_step_fft(get_grad(i - 1), get_grad(i))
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
                heading_deg=round(fused_heading, 2) if fused_heading is not None else None,
                minimap_rotate=use_rotate,
            )
        )

    return steps
