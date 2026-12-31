"""局内小地图 缩圈条 圈号六模板与指南针基准裁剪 零 PyTorch 依赖"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from preprocess.screen_cropper import ScreenMapping, detect_letterbox_bars, parse_aspect

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MINIMAP_LAYOUT_PATH = ASSETS_DIR / "minimap_layout.json"
RING_PHASE_TEMPLATES_PATH = ASSETS_DIR / "ring_phase_templates.npz"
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
    """将四比三拉伸等非标准画幅裁片还原为一比一物理比例"""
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
    """校验小地图上下白边与右缘刻度 过滤大厅与跳伞画面"""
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
    """结合全宽亮框与左端暖色填充判断当前是否处于缩圈态"""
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
    """加载并单位归一化六套纯内核圈号模板"""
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
    """先对齐外环圆心再匹配纯数字内核 读取一至六圈号"""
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
    """从全屏帧裁剪圈号徽章并解码等待期当前轮次"""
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
    """单帧一次性裁出缩圈时钟 指南针条与小地图区域"""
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
