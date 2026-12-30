"""Top compass heading reader with 1D phase-correlation dropout bridge.

Zero PyTorch dependency (pure NumPy + OpenCV). Primary path reuses the existing
0.300 MiB ConvCTCv2 model on the center numeric heading readout (0-359), while
a 0.02 ms 1D horizontal gradient phase-correlation bridge spans short bright-sky
dropouts and auto-calibrates pixels-per-degree for any FOV or aspect ratio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from .inmatch_cropper import COMPASS_ANCHOR, COMPASS_HEADING_ROI, COMPASS_STRIP_ROI, resolve_bars, unsqueeze_crop_to_base_aspect
from .screen_cropper import ScreenMapping
from .summary_gate import has_foreground_signal


@dataclass(frozen=True)
class CompassReading:
    heading_deg: float | None
    raw_text: str
    confidence: float
    valid_prob: float
    source: str


def circular_diff_deg(a_deg: float, b_deg: float) -> float:
    """Signed minimal angular difference (a - b) wrapped into [-180, 180)."""
    return float(((float(a_deg) - float(b_deg) + 180.0) % 360.0) - 180.0)


def wrap_deg(deg: float) -> float:
    return float(float(deg) % 360.0)


def _strip_to_1d_profile(strip_bgr: np.ndarray, target_len: int = 256) -> np.ndarray | None:
    if strip_bgr is None or strip_bgr.size == 0 or strip_bgr.shape[0] < 4 or strip_bgr.shape[1] < 32:
        return None
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # 沿垂直方向取均值并算水平一阶差分 压制均匀天空亮度保留刻度竖线与方向字母
    prof = gray.mean(axis=0)
    if prof.shape[0] != target_len:
        prof = cv2.resize(prof[None, :], (target_len, 1), interpolation=cv2.INTER_AREA)[0]
    grad = np.diff(prof, prepend=prof[0])
    grad = grad - float(grad.mean())
    std = float(grad.std())
    if std < 1.0:
        return None
    window = np.hanning(target_len).astype(np.float32)
    return (grad / std) * window


def estimate_compass_strip_shift_px(
    prev_strip_bgr: np.ndarray,
    curr_strip_bgr: np.ndarray,
    *,
    fft_len: int = 256,
) -> tuple[float, float]:
    """Estimate horizontal pixel shift of compass markings from prev to curr frame.

    Returns (shift_in_orig_px, peak_response). When camera turns clockwise
    (heading increases), compass strip scrolls LEFT so shift_in_orig_px < 0.
    """
    p0 = _strip_to_1d_profile(prev_strip_bgr, target_len=fft_len)
    p1 = _strip_to_1d_profile(curr_strip_bgr, target_len=fft_len)
    if p0 is None or p1 is None:
        return 0.0, 0.0

    f0 = np.fft.rfft(p0)
    f1 = np.fft.rfft(p1)
    cross = f1 * np.conj(f0)
    mag = np.abs(cross)
    # 加入白化正则项 防止高频天空噪声放大
    norm_cross = cross / np.maximum(mag, 1e-4)
    corr = np.fft.irfft(norm_cross, n=fft_len)

    peak_idx = int(np.argmax(corr))
    peak_val = float(corr[peak_idx])

    # 三点抛物线亚像素插值
    left = float(corr[(peak_idx - 1) % fft_len])
    right = float(corr[(peak_idx + 1) % fft_len])
    denom = left - 2.0 * peak_val + right
    sub = 0.0
    if abs(denom) > 1e-9:
        sub = float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))

    signed_shift = float(peak_idx) + sub
    if signed_shift > fft_len / 2.0:
        signed_shift -= float(fft_len)

    orig_w = float(prev_strip_bgr.shape[1])
    shift_orig_px = signed_shift * (orig_w / float(fft_len))
    return shift_orig_px, round(peak_val, 4)


def read_compass_heading_frame(
    frame_bgr: np.ndarray,
    inferencer: Any,
    *,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
    unsqueeze: bool = True,
    min_fg_span: float = 20.0,
    min_conf: float | None = None,
    min_valid_prob: float | None = None,
) -> CompassReading:
    """Read exact 0-359 integer heading from the center compass readout box."""
    asp, resolved_bars = resolve_bars(frame_bgr, aspect=aspect, bars=bars)
    mapper = ScreenMapping.create(frame_bgr.shape, COMPASS_ANCHOR, asp, resolved_bars)
    crop = mapper.cut(frame_bgr, COMPASS_HEADING_ROI)
    if unsqueeze:
        crop = unsqueeze_crop_to_base_aspect(crop, mapper)

    if crop.size == 0 or not has_foreground_signal(crop, min_inner_span=min_fg_span):
        return CompassReading(None, "", 0.0, 0.0, "none")

    kwargs: dict[str, Any] = {"fields": ["compass_heading"], "width": 96}
    if min_conf is not None:
        kwargs["min_conf"] = min_conf
    if min_valid_prob is not None:
        kwargs["min_valid_prob"] = min_valid_prob
    decoded = inferencer.infer_crops_v2([crop], **kwargs)[0]
    if decoded.rejected or not decoded.text:
        return CompassReading(None, decoded.text, decoded.confidence, decoded.valid_prob, "none")

    val = int(decoded.text)
    if not (0 <= val <= 359):
        return CompassReading(None, decoded.text, decoded.confidence, decoded.valid_prob, "none")
    return CompassReading(float(val), decoded.text, decoded.confidence, decoded.valid_prob, "crnn")


def bridge_compass_sequence(
    readings: Sequence[CompassReading],
    strips: Sequence[np.ndarray | None],
    t_secs: Sequence[float],
    *,
    segment_ids: Sequence[int] | None = None,
    px_per_deg_prior: float = 3.6,
    min_corr_response: float = 0.22,
    max_gap_sec: float = 3.0,
) -> tuple[list[CompassReading], float]:
    """Bridge short overexposed-sky heading dropouts via 1D strip phase correlation.

    Auto-calibrates px_per_deg online from adjacent valid CRNN pairs so any FOV
    or resolution is handled without hardcoding constants.
    """
    n = len(readings)
    if n == 0:
        return [], px_per_deg_prior
    segs = list(segment_ids) if segment_ids is not None else [0] * n

    # 预计算相邻帧 1D 刻度条平移量
    step_dx = [0.0] * n
    step_resp = [0.0] * n
    cal_ratios: list[float] = []

    for i in range(1, n):
        if segs[i] != segs[i - 1]:
            continue
        s0, s1 = strips[i - 1], strips[i]
        if s0 is None or s1 is None:
            continue
        dx, resp = estimate_compass_strip_shift_px(s0, s1)
        step_dx[i] = dx
        step_resp[i] = resp
        h0 = readings[i - 1].heading_deg
        h1 = readings[i].heading_deg
        if h0 is not None and h1 is not None and resp >= min_corr_response:
            dtheta = circular_diff_deg(h1, h0)
            # 朝向增加时刻度向左移动 因此 -dx 与 dtheta 同号
            if 3.0 <= abs(dtheta) <= 45.0 and (-dx * dtheta) > 0:
                ratio = (-dx) / dtheta
                if 1.0 <= ratio <= 12.0:
                    cal_ratios.append(ratio)

    px_per_deg = float(np.median(cal_ratios)) if cal_ratios else float(px_per_deg_prior)
    out = list(readings)

    # 仅对首尾存在有效锚点且总时长受控的短空档进行双向闭合积分桥接
    i = 0
    while i < n:
        if out[i].heading_deg is not None:
            i += 1
            continue
        j = i
        while j < n and out[j].heading_deg is None and segs[j] == segs[i]:
            j += 1
        left_idx = i - 1
        right_idx = j
        can_bridge = (
            left_idx >= 0
            and right_idx < n
            and segs[left_idx] == segs[i]
            and segs[right_idx] == segs[i]
            and out[left_idx].heading_deg is not None
            and out[right_idx].heading_deg is not None
            and (t_secs[right_idx] - t_secs[left_idx]) <= max_gap_sec
        )
        if can_bridge:
            min_r = min(step_resp[k] for k in range(i, right_idx + 1))
            if min_r >= min_corr_response:
                # 从左锚点累加步进位移 并把首尾闭合残差线性平摊
                cum = [0.0]
                for k in range(i, right_idx + 1):
                    cum.append(cum[-1] + (-step_dx[k]) / px_per_deg)
                h_start = float(out[left_idx].heading_deg)
                h_end = float(out[right_idx].heading_deg)
                total_true = circular_diff_deg(h_end, h_start)
                closure_err = circular_diff_deg(h_start + cum[-1], h_end)
                # 仅在闭合误差受控时接受桥接 避免大甩枪混叠引入假角度
                if abs(closure_err) <= 18.0 and abs(total_true) <= 140.0:
                    steps = right_idx - left_idx
                    for idx_pos, k in enumerate(range(i, right_idx), start=1):
                        est = wrap_deg(h_start + cum[idx_pos] - closure_err * (idx_pos / steps))
                        out[k] = CompassReading(
                            heading_deg=round(est, 2),
                            raw_text="",
                            confidence=round(min_r, 4),
                            valid_prob=round(min_r, 4),
                            source="phase_bridge",
                        )
        i = j

    return out, round(px_per_deg, 4)


def detect_minimap_rotation_mode(
    minimap_crops: Sequence[np.ndarray],
    headings_deg: Sequence[float | None],
    *,
    t_secs: Sequence[float] | None = None,
    max_dt_sec: float = 3.0,
    min_yaw_delta: float = 15.0,
    max_pairs: int = 32,
) -> tuple[str, float]:
    """Infer whether minimap is fixed-north or rotating from paired frames and headings.

    Uses rigid 2D optical flow (estimateAffinePartial2D with RANSAC) on an annular
    terrain mask to compare direct vs compass-derotated alignment, remaining immune
    to static view-cone overlays and player translation.
    Returns (mode, score_ratio) where mode in {'fixed_north', 'rotate', 'unknown'}.
    """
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
