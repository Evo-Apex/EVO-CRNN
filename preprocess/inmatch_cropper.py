"""Post-match in-match HUD cropper and physical -1 s/s ring clock solver.

Zero PyTorch dependency (pure NumPy + OpenCV). Crops ring countdown clock,
ring closing status bar, top compass strip/heading, and minimap regions across
all supported aspect ratios and letterbox configurations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .screen_cropper import ScreenMapping, detect_letterbox_bars, parse_aspect

RING_PHASE_TEMPLATES_PATH = Path(__file__).resolve().parent / "assets" / "ring_phase_templates.npz"
_RING_BADGE_YY, _RING_BADGE_XX = np.ogrid[:25, :25]
_RING_BADGE_RR = np.hypot(_RING_BADGE_XX - 12.0, _RING_BADGE_YY - 12.0)
_RING_BADGE_RING_MASK = (_RING_BADGE_RR >= 9.4) & (_RING_BADGE_RR <= 11.8)
_RING_BADGE_MOAT_MASK = (_RING_BADGE_RR >= 5.2) & (_RING_BADGE_RR <= 8.8)
_RING_BADGE_CORE_MASK = _RING_BADGE_RR <= 5.2
_RING_BADGE_TPL = np.zeros((25, 25), dtype=np.float32)
_RING_BADGE_TPL[_RING_BADGE_RING_MASK] = 1.0
_RING_BADGE_TPL[_RING_BADGE_MOAT_MASK] = -float(_RING_BADGE_RING_MASK.sum()) / float(_RING_BADGE_MOAT_MASK.sum())
_RING_PHASE_CACHE: tuple[np.ndarray, np.ndarray] | None = None

# 1920x1080 基准参考坐标 均贴顶部对应边缘换算
MINIMAP_ANCHOR: tuple[str, str] = ("top", "left")
MINIMAP_ROI: tuple[int, int, int, int] = (49, 48, 244, 242)

RING_ANCHOR: tuple[str, str] = ("top", "left")
RING_CLOSING_BAR_ROI: tuple[int, int, int, int] = (49, 314, 244, 16)
RING_CLOCK_WAIT_ROI: tuple[int, int, int, int] = (144, 308, 114, 36)
RING_CLOCK_CLOSE_ROI: tuple[int, int, int, int] = (208, 330, 88, 30)
RING_PHASE_BADGE_ROI: tuple[int, int, int, int] = (92, 302, 48, 48)

COMPASS_ANCHOR: tuple[str, str] = ("top", "center")
COMPASS_STRIP_ROI: tuple[int, int, int, int] = (660, 48, 600, 36)
COMPASS_HEADING_ROI: tuple[int, int, int, int] = (934, 87, 52, 32)


def resolve_bars(
    img_bgr: np.ndarray,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
) -> tuple[float | None, tuple[float, float, float, float] | None]:
    asp = parse_aspect(aspect)
    resolved = detect_letterbox_bars(img_bgr, game_aspect=asp) if bars == "auto" else bars
    return asp, resolved


def unsqueeze_crop_to_base_aspect(
    crop_bgr: np.ndarray,
    mapper: ScreenMapping,
    *,
    min_ratio_delta: float = 0.05,
) -> np.ndarray:
    """Restore stretched aspect crops such as 4:3-stretch back to 1:1 base proportions."""
    if crop_bgr.size == 0 or mapper.sx <= 1e-6 or mapper.sy <= 1e-6:
        return crop_bgr
    stretch = mapper.sx / mapper.sy
    if abs(stretch - 1.0) < min_ratio_delta:
        return crop_bgr
    h, w = crop_bgr.shape[:2]
    target_w = max(4, int(round(w / stretch)))
    if target_w == w:
        return crop_bgr
    interp = cv2.INTER_AREA if target_w < w else cv2.INTER_LINEAR
    return cv2.resize(crop_bgr, (target_w, h), interpolation=interp)


def has_minimap_frame(
    img_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
    min_tb: float = 0.42,
    min_right: float = 0.25,
) -> tuple[bool, float]:
    """Verify Apex minimap top/bottom white borders and right center tick (~0.1 ms)."""
    asp, resolved_bars = resolve_bars(img_bgr, aspect=aspect, bars=bars)
    mp = ScreenMapping.create(img_bgr.shape, MINIMAP_ANCHOR, asp, resolved_bars)
    x0, y0, x1, y1 = mp.box(MINIMAP_ROI, img_bgr.shape)
    h, w = img_bgr.shape[:2]
    if x1 - x0 < 60 or y1 - y0 < 60 or y0 < 5 or y1 >= h - 5 or x0 < 5 or x1 >= w - 5:
        return False, 0.0
    g = cv2.cvtColor(img_bgr[y0 - 5 : y1 + 6, x0 - 5 : x1 + 6], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gh, gw = g.shape
    ix0, ix1 = int(gw * 0.12), int(gw * 0.88)
    iy0, iy1 = int(gh * 0.12), int(gh * 0.88)
    top_strip = g[:11, ix0:ix1]
    bot_strip = g[-11:, ix0:ix1]
    right_strip = g[iy0:iy1, -11:]
    # 沿单行和单列检测直线亮边 过滤非局内桌面或跳伞画面
    top_diff = top_strip - np.median(top_strip, axis=0, keepdims=True)
    bot_diff = bot_strip - np.median(bot_strip, axis=0, keepdims=True)
    right_diff = right_strip - np.median(right_strip, axis=1, keepdims=True)
    t_row = float((top_diff >= 18.0).mean(axis=1).max())
    b_row = float((bot_diff >= 18.0).mean(axis=1).max())
    r_col = float((right_diff >= 18.0).mean(axis=0).max())
    tb = min(t_row, b_row)
    present = bool(tb >= min_tb and r_col >= min_right)
    return present, round(min(tb, r_col), 4)


def detect_ring_closing_bar(bar_bgr: np.ndarray) -> tuple[bool, float]:
    """Detect whether the horizontal ring closing progress bar is active.

    Combines full-width light rectangular border continuity (works at 0%-5% fill
    and under all colorblind modes) with left-aligned warm fill evidence.
    """
    if bar_bgr.size == 0 or bar_bgr.shape[0] < 6 or bar_bgr.shape[1] < 40:
        return False, 0.0
    h, w = bar_bgr.shape[:2]
    g = cv2.cvtColor(bar_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ix0, ix1 = int(w * 0.04), int(w * 0.88)
    # 缩圈条上下存在贯通全宽的细亮边框 内部填充比边框暗
    top_band = g[: max(2, h // 3), ix0:ix1]
    bot_band = g[h - max(2, h // 3) :, ix0:ix1]
    mid_band = g[max(1, h // 3) : max(2, h - h // 3), ix0:ix1]
    top_max = top_band.max(axis=0)
    bot_max = bot_band.max(axis=0)
    mid_med = np.median(mid_band, axis=0)
    top_edge = float((top_max >= mid_med + 18.0).mean())
    bot_edge = float((bot_max >= mid_med + 18.0).mean())
    border_score = min(top_edge, bot_edge)

    # 同步检测从左端开始的暖橙填充条 应对亮背景降低边框对比度
    band = bar_bgr[max(0, int(h * 0.20)) : max(1, int(h * 0.80)), :]
    b = band[:, :, 0].astype(np.int16)
    g_ch = band[:, :, 1].astype(np.int16)
    r = band[:, :, 2].astype(np.int16)
    warm = (r >= 120) & ((r - b) >= 40) & ((r - g_ch) >= 12)
    col_hit = warm.mean(axis=0) >= 0.30
    left_edge_hit = float(col_hit[: max(1, w // 6)].mean())
    best_run = 0
    cur_run = 0
    for hit in col_hit:
        if hit:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0
    run_ratio = best_run / max(1, w)
    warm_ok = bool(run_ratio >= 0.18 and left_edge_hit >= 0.60)
    border_ok = bool(border_score >= 0.68)
    return bool(border_ok or warm_ok), round(max(border_score, run_ratio), 4)


def _load_ring_phase_templates() -> tuple[np.ndarray, np.ndarray] | None:
    """Load and unit-normalize the 6 pure inner-digit 13x11 ring phase templates."""
    global _RING_PHASE_CACHE
    if _RING_PHASE_CACHE is not None:
        return _RING_PHASE_CACHE
    if not RING_PHASE_TEMPLATES_PATH.is_file():
        return None
    z = np.load(RING_PHASE_TEMPLATES_PATH, allow_pickle=False)
    tpl_u8 = z["templates_u8"].astype(np.float32) / 255.0
    rounds = z["rounds"].astype(np.int32)
    zm = tpl_u8 - tpl_u8.mean(axis=(1, 2), keepdims=True)
    flat = zm.reshape(len(rounds), -1)
    norms = np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-6)
    _RING_PHASE_CACHE = (flat / norms, rounds)
    return _RING_PHASE_CACHE


def read_ring_phase_badge_crop(
    badge_img: np.ndarray,
    *,
    min_ring_ncc: float = 0.48,
    min_digit_ncc: float = 0.72,
    min_margin: float = 0.035,
) -> tuple[int | None, float]:
    """Read ring round 1..6 from a cropped RING_PHASE_BADGE_ROI via ring alignment and 6 inner templates.

    Avoids outer white-ring confusion on small badges and rejects closing-bar,
    Tab, and non-badge frames without invoking ConvCTCv2.
    """
    if badge_img is None or badge_img.size == 0 or badge_img.shape[0] < 12 or badge_img.shape[1] < 12:
        return None, 0.0
    loaded = _load_ring_phase_templates()
    if loaded is None:
        return None, 0.0
    tpl_flat, rounds = loaded

    if badge_img.ndim == 3:
        g = cv2.cvtColor(badge_img, cv2.COLOR_BGR2GRAY)
    else:
        g = badge_img
    if g.shape != (32, 32):
        interp = cv2.INTER_AREA if g.shape[0] > 32 else cv2.INTER_LINEAR
        g32 = cv2.resize(g, (32, 32), interpolation=interp)
    else:
        g32 = g

    gf = g32.astype(np.float32)
    if float(gf.std()) < 12.0:
        return None, 0.0

    # 先用白色外环与暗色护城河模板精确定位圆心 兼容多画幅纵向偏移并拦截非徽章画面
    gpad = cv2.copyMakeBorder(gf, 2, 4, 2, 2, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(gpad, _RING_BADGE_TPL, cv2.TM_CCOEFF_NORMED)
    _, mv, _, ml = cv2.minMaxLoc(res)
    if not np.isfinite(mv) or float(mv) < min_ring_ncc or ml[0] < 0 or ml[1] < 0:
        return None, 0.0

    patch = gpad[ml[1] : ml[1] + 25, ml[0] : ml[0] + 25]
    r_vals = patch[_RING_BADGE_RING_MASK]
    m_vals = patch[_RING_BADGE_MOAT_MASK]
    c_vals = patch[_RING_BADGE_CORE_MASK]
    r_val = float(r_vals.mean())
    m_val = float(m_vals.mean())
    c_span = float(c_vals.max() - c_vals.min())
    if r_val < 135.0 or (r_val - m_val) < 60.0 or c_span < 55.0:
        return None, 0.0

    cx = int(ml[0]) + 10
    cy = int(ml[1]) + 10
    if not (6 <= cx <= 25 and 6 <= cy <= 26):
        return None, 0.0

    # 仅截取圆内纯数字核心避开白色外环 做九邻域微移向量化点积匹配六套数字模板
    dpad = cv2.copyMakeBorder(gf, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    y0 = cy + 2
    x0 = cx + 3
    patches = np.stack(
        [dpad[y0 + dy : y0 + 13 + dy, x0 + dx : x0 + 11 + dx].reshape(-1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
        axis=0,
    )
    patches -= patches.mean(axis=1, keepdims=True)
    p_norms = np.linalg.norm(patches, axis=1, keepdims=True)
    if float(p_norms.max()) < 1e-3:
        return None, 0.0
    sim = (patches / np.maximum(p_norms, 1e-6)) @ tpl_flat.T
    scores = sim.max(axis=0)
    order = np.argsort(scores)[::-1]
    best_i = int(order[0])
    best_s = float(scores[best_i])
    margin = best_s - float(scores[int(order[1])])
    if best_s >= min_digit_ncc and margin >= min_margin:
        return int(rounds[best_i]), round(best_s, 4)
    return None, round(best_s, 4)


def read_ring_phase_badge(
    img_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
    ring_closing: bool | None = None,
) -> tuple[int | None, float]:
    """Crop RING_PHASE_BADGE_ROI from a full frame and decode round 1..6 during wait phase."""
    if ring_closing is True or img_bgr is None or img_bgr.size == 0:
        return None, 0.0
    asp, resolved_bars = resolve_bars(img_bgr, aspect=aspect, bars=bars)
    m_tl = ScreenMapping.create(img_bgr.shape, RING_ANCHOR, asp, resolved_bars)
    if ring_closing is None:
        is_close, _ = detect_ring_closing_bar(m_tl.cut(img_bgr, RING_CLOSING_BAR_ROI))
        if is_close:
            return None, 0.0
    badge = unsqueeze_crop_to_base_aspect(m_tl.cut(img_bgr, RING_PHASE_BADGE_ROI), m_tl)
    return read_ring_phase_badge_crop(badge)


@dataclass(frozen=True)
class InMatchCrops:
    ring_closing: bool
    ring_bar_ratio: float
    ring_clock: np.ndarray
    ring_clock_wait: np.ndarray
    ring_clock_close: np.ndarray
    compass_heading: np.ndarray
    compass_strip: np.ndarray
    minimap: np.ndarray
    bars: tuple[float, float, float, float] | None


def crop_inmatch_regions(
    img_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
    unsqueeze_clock: bool = True,
    unsqueeze_compass: bool = False,
    unsqueeze_minimap: bool = True,
) -> InMatchCrops:
    """Crop ring clock, compass heading/strip, and minimap from one full in-match frame."""
    asp, resolved_bars = resolve_bars(img_bgr, aspect=aspect, bars=bars)
    m_tl = ScreenMapping.create(img_bgr.shape, MINIMAP_ANCHOR, asp, resolved_bars)
    m_tc = ScreenMapping.create(img_bgr.shape, COMPASS_ANCHOR, asp, resolved_bars)

    bar_crop = m_tl.cut(img_bgr, RING_CLOSING_BAR_ROI)
    ring_closing, bar_ratio = detect_ring_closing_bar(bar_crop)

    wait_crop = m_tl.cut(img_bgr, RING_CLOCK_WAIT_ROI)
    close_crop = m_tl.cut(img_bgr, RING_CLOCK_CLOSE_ROI)
    if unsqueeze_clock:
        wait_crop = unsqueeze_crop_to_base_aspect(wait_crop, m_tl)
        close_crop = unsqueeze_crop_to_base_aspect(close_crop, m_tl)

    comp_heading = m_tc.cut(img_bgr, COMPASS_HEADING_ROI)
    if unsqueeze_compass:
        comp_heading = unsqueeze_crop_to_base_aspect(comp_heading, m_tc)
    comp_strip = m_tc.cut(img_bgr, COMPASS_STRIP_ROI)

    minimap = m_tl.cut(img_bgr, MINIMAP_ROI)
    if unsqueeze_minimap:
        minimap = unsqueeze_crop_to_base_aspect(minimap, m_tl)

    active_clock = close_crop if ring_closing else wait_crop
    return InMatchCrops(
        ring_closing=ring_closing,
        ring_bar_ratio=bar_ratio,
        ring_clock=active_clock,
        ring_clock_wait=wait_crop,
        ring_clock_close=close_crop,
        compass_heading=comp_heading,
        compass_strip=comp_strip,
        minimap=minimap,
        bars=resolved_bars,
    )


def parse_clock_to_seconds(text: str | None) -> int | None:
    """Parse MM:SS or M:SS string into total seconds or None if malformed."""
    if not text or ":" not in text:
        return None
    parts = text.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        minutes = int(parts[0])
        seconds = int(parts[1])
    except ValueError:
        return None
    if not (0 <= minutes <= 59 and 0 <= seconds <= 59):
        return None
    return minutes * 60 + seconds


def format_seconds_to_clock(sec: int | None, *, leading_zero_min: bool = True) -> str | None:
    if sec is None or sec < 0:
        return None
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}" if leading_zero_min else f"{m}:{s:02d}"


@dataclass(frozen=True)
class RingClockSample:
    t: float
    raw_text: str | None
    ring_closing: bool
    confidence: float = 0.0
    segment_id: int = 0


@dataclass(frozen=True)
class SolvedRingClock:
    t: float
    ring_clock: str | None
    ring_clock_sec: int | None
    ring_closing: bool
    locked: bool
    inlier_count: int


def solve_ring_clock_timeline(
    samples: Sequence[RingClockSample],
    *,
    inlier_tol_sec: float = 1.5,
    min_inliers: int = 3,
    min_span_sec: float = 2.0,
    reset_jump_sec: float = 15.0,
    max_closing_sec: int = 299,
) -> list[SolvedRingClock]:
    """Denoise and backfill post-match ring countdowns via -1 s/s RANSAC phase-lock.

    Each contiguous round of identical (segment_id, ring_closing) follows
    remaining_sec(t) = T_zero - t with slope strictly -1 s/s. Filters sub-10s
    S.CC decimal-dot aliasing (e.g. '9.22' misread as '9:22' with ~ -60 s/s
    slope) so the locked -1 s/s countdown extrapolates cleanly down to 0:00.
    Returns None when consensus cannot be established rather than fabricating guesses.
    """
    n = len(samples)
    if n == 0:
        return []

    raw_parsed: list[int | None] = [parse_clock_to_seconds(s.raw_text) for s in samples]
    parsed: list[int | None] = list(raw_parsed)

    # 护栏一 缩圈态不存在超过五分钟的倒计时 直接过滤五至九秒小数点误读成冒号的别名
    for i, s in enumerate(samples):
        val = parsed[i]
        if val is not None and s.ring_closing and val > max_closing_sec:
            parsed[i] = None

    # 护栏二 缩圈态连续出现约负六十秒每秒陡降且无负一斜率邻点支持时判定为小数秒别名并剔除
    run_start = 0
    while run_start < n:
        run_end = run_start + 1
        while (
            run_end < n
            and samples[run_end].segment_id == samples[run_start].segment_id
            and samples[run_end].ring_closing == samples[run_start].ring_closing
        ):
            run_end += 1
        if samples[run_start].ring_closing:
            valid_idx = [k for k in range(run_start, run_end) if parsed[k] is not None]
            has_minus1_neighbor: set[int] = set()
            for pos, k in enumerate(valid_idx):
                t0_k = samples[k].t + float(parsed[k])  # type: ignore[arg-type]
                for nb in (pos - 1, pos + 1):
                    if 0 <= nb < len(valid_idx):
                        kn = valid_idx[nb]
                        dt_nb = abs(samples[kn].t - samples[k].t)
                        t0_nb = samples[kn].t + float(parsed[kn])  # type: ignore[arg-type]
                        if 0.15 <= dt_nb <= 6.0 and abs(t0_nb - t0_k) <= inlier_tol_sec:
                            has_minus1_neighbor.add(k)
                            break
            alias_drop: set[int] = set()
            for pos in range(1, len(valid_idx)):
                k1, k2 = valid_idx[pos - 1], valid_idx[pos]
                dt = samples[k2].t - samples[k1].t
                if 0.15 <= dt <= 6.0:
                    slope = (float(parsed[k2]) - float(parsed[k1])) / dt  # type: ignore[arg-type]
                    if -90.0 <= slope <= -35.0:
                        if k1 not in has_minus1_neighbor:
                            alias_drop.add(k1)
                        if k2 not in has_minus1_neighbor:
                            alias_drop.add(k2)
            for k in alias_drop:
                parsed[k] = None
        run_start = run_end

    # 按分段和缩圈状态以及倒计时显著回升切分独立计时轮次
    groups: list[list[int]] = []
    cur: list[int] = [0]
    last_valid_t0: float | None = (
        samples[0].t + parsed[0] if parsed[0] is not None else None
    )
    confirmed_t0: float | None = None

    for i in range(1, n):
        prev = samples[i - 1]
        s = samples[i]
        split = (s.segment_id != prev.segment_id) or (s.ring_closing != prev.ring_closing)
        # 护栏三 缩圈态已锁相进入最后十二点五秒尾段时 丢弃偏离锁相值的突发跳变读数且不拆轮
        if (
            not split
            and s.ring_closing
            and confirmed_t0 is not None
            and parsed[i] is not None
        ):
            expected_rem = confirmed_t0 - s.t
            if -0.5 <= expected_rem <= 12.5 and abs(float(parsed[i]) - expected_rem) > inlier_tol_sec:
                parsed[i] = None

        if not split and parsed[i] is not None and last_valid_t0 is not None:
            t0_cur = s.t + parsed[i]
            # 只有连续两帧支持新零点才切轮 防止单帧误读把同一轮拆碎
            if t0_cur - last_valid_t0 > reset_jump_sec:
                next_confirms = False
                for j in range(i + 1, min(n, i + 4)):
                    if (
                        samples[j].segment_id == s.segment_id
                        and samples[j].ring_closing == s.ring_closing
                        and parsed[j] is not None
                        and abs((samples[j].t + parsed[j]) - t0_cur) <= 3.0
                    ):
                        next_confirms = True
                        break
                if next_confirms:
                    split = True
        if split:
            groups.append(cur)
            cur = [i]
            last_valid_t0 = s.t + parsed[i] if parsed[i] is not None else None
            confirmed_t0 = None
        else:
            cur.append(i)
            if parsed[i] is not None:
                cand_t0 = s.t + parsed[i]
                if last_valid_t0 is None:
                    last_valid_t0 = cand_t0
                elif abs(cand_t0 - last_valid_t0) <= inlier_tol_sec:
                    confirmed_t0 = cand_t0
                    last_valid_t0 = cand_t0
                elif abs(cand_t0 - last_valid_t0) <= reset_jump_sec:
                    last_valid_t0 = cand_t0
    groups.append(cur)

    solved: list[SolvedRingClock | None] = [None] * n

    for idxs in groups:
        valid_pts = [(idx, samples[idx].t, parsed[idx]) for idx in idxs if parsed[idx] is not None]
        closing_flag = samples[idxs[0]].ring_closing
        best_t0: float | None = None
        best_inliers: list[tuple[int, float, int]] = []

        # 一维零点共识搜索 候选点即为各观测的 t + sec
        for _, t_c, sec_c in valid_pts:
            t0_cand = t_c + float(sec_c)
            inliers = [
                pt for pt in valid_pts if abs((pt[1] + float(pt[2])) - t0_cand) <= inlier_tol_sec
            ]
            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_t0 = float(np.median([pt[1] + float(pt[2]) for pt in inliers]))

        span_ok = False
        if best_inliers:
            ts = [pt[1] for pt in best_inliers]
            span_ok = (max(ts) - min(ts)) >= min_span_sec or len(best_inliers) >= max(min_inliers, 4)

        if best_t0 is not None and len(best_inliers) >= min_inliers and span_ok:
            t_first_inlier = min(pt[1] for pt in best_inliers)
            t_last_inlier = max(pt[1] for pt in best_inliers)
            for idx in idxs:
                t_val = samples[idx].t
                rem_f = best_t0 - t_val
                rem = int(round(rem_f))
                # 仅在物理非负且不过度外推超出锚点范围时回填 避免在无时钟开局阶段伪造读数
                within_bounds = (
                    0 <= rem <= 3600
                    and (t_val >= t_first_inlier - 15.0)
                    and (t_val <= t_last_inlier + 15.0)
                )
                # 缩圈归零后游戏会保留约四秒归零显示 仅在原读数为零且贴近零点时保留零秒
                zero_hold = (
                    closing_flag
                    and raw_parsed[idx] == 0
                    and -5.0 <= rem_f < 0.0
                )
                if within_bounds or zero_hold:
                    sec_out = 0 if zero_hold else rem
                    solved[idx] = SolvedRingClock(
                        t=t_val,
                        ring_clock=format_seconds_to_clock(sec_out, leading_zero_min=not closing_flag),
                        ring_clock_sec=sec_out,
                        ring_closing=closing_flag,
                        locked=True,
                        inlier_count=len(best_inliers),
                    )
                else:
                    solved[idx] = SolvedRingClock(
                        t=t_val,
                        ring_clock=None,
                        ring_clock_sec=None,
                        ring_closing=closing_flag,
                        locked=False,
                        inlier_count=len(best_inliers),
                    )
        else:
            for idx in idxs:
                solved[idx] = SolvedRingClock(
                    t=samples[idx].t,
                    ring_clock=None,
                    ring_clock_sec=None,
                    ring_closing=closing_flag,
                    locked=False,
                    inlier_count=len(best_inliers),
                )

    return [item for item in solved if item is not None]
