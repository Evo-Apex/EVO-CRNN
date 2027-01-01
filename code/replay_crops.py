"""赛后复盘纯图像裁剪与视觉门控模块 供局内热路径与离线流式解码共用"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

import hud as hud_mod
import layout
from crnn_runtime import get_canonical_hud_cropper
from paths import CONFIG_DIR, DATA_DIR

_MINIMAP_LAYOUT_PATH = CONFIG_DIR / "crnn_hud" / "minimap_layout.json"
_MINIMAP_CFG = json.loads(_MINIMAP_LAYOUT_PATH.read_text(encoding="utf-8")) if _MINIMAP_LAYOUT_PATH.is_file() else {}
_MINIMAP_BASE = tuple(_MINIMAP_CFG.get("base_resolution", (1920, 1080)))
_MINIMAP_REGIONS = _MINIMAP_CFG.get("regions") or {}

_FULLMAP_DETECTOR_OVERRIDE: Callable[..., bool] | None = None
_MAP_REGISTER_OVERRIDE: Any = False
_MAP_REGISTER_CACHE: Any = False
_MICRO_HUD_CACHE: Any = False

FULLMAP_SIZE = 512
FULLMAP_JPEG_QUALITY = 88
FULLMAP_MIN_INTERVAL_SEC = 5.0
MAX_FULLMAP_FRAMES = 16
MINIMAP_BGR_INTERVAL_SEC = 8.0
MINIMAP_BGR_MIN_INTERVAL_SEC = 6.5
MINIMAP_BGR_MAX_INTERVAL_SEC = 10.0
VITALS_SWATCH_INTERVAL_SEC = 15.0
RING_PHASE_SAMPLE_INTERVAL_SEC = 15.0

RING_PHASE_TEMPLATES_PATH = CONFIG_DIR / "crnn_hud" / "ring_phase_templates.npz"
_RING_BADGE_YY, _RING_BADGE_XX = np.ogrid[:25, :25]
_RING_BADGE_RR = np.hypot(_RING_BADGE_XX - 12.0, _RING_BADGE_YY - 12.0)
_RING_BADGE_RING_MASK = (_RING_BADGE_RR >= 9.4) & (_RING_BADGE_RR <= 11.8)
_RING_BADGE_MOAT_MASK = (_RING_BADGE_RR >= 5.2) & (_RING_BADGE_RR <= 8.8)
_RING_BADGE_CORE_MASK = _RING_BADGE_RR <= 5.2
_RING_BADGE_TPL = np.zeros((25, 25), dtype=np.float32)
_RING_BADGE_TPL[_RING_BADGE_RING_MASK] = 1.0
_RING_BADGE_TPL[_RING_BADGE_MOAT_MASK] = -float(_RING_BADGE_RING_MASK.sum()) / float(_RING_BADGE_MOAT_MASK.sum())
_RING_PHASE_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def extract_hud_field_crops(hud: hud_mod.Hud, snip: hud_mod.Snip) -> dict[str, np.ndarray]:
    """优先使用规范画布锚点裁剪器 缺失配置时回退默认右上角定位"""
    cropper = get_canonical_hud_cropper()
    if cropper is not None and snip is not None and snip.img.size and not getattr(snip, "custom", False):
        return cropper.crop_strip(snip.img)

    top = hud.cfg["top_right"]
    crops: dict[str, np.ndarray] = {}

    for name, spec in top["fields"].items():
        if name == "rp_delta" and getattr(snip, "custom", False):
            continue
        piece = snip.region(spec["roi"]).crop(spec["roi"], upscale=1, gray=False, pad=0)
        if piece.size:
            crops[name] = piece

    if hud._icon_outline is not None:
        d = top["damage"]
        cell = d["cell"]
        d_snip = snip.region(cell)
        score, x, _ = hud_mod._best_match_region(d_snip.gray(cell), hud._icon_outline)
        if score >= d["min_similarity"]:
            left = cell[0] + x + d["template_box"][2] + 1
            right = cell[0] + cell[2]
            if right - left >= hud_mod.MIN_DIGIT_WIDTH:
                piece = d_snip.crop([left, cell[1], right - left, cell[3]], upscale=1, gray=False, pad=0)
                if piece.size:
                    crops["damage"] = piece

    row = top["kp_row"]
    icons = hud._kp_icons(snip, row)
    if any(k in icons for k in hud_mod.KP_ROW):
        y, h = row["digits"]
        area_right = row["area"][0] + row["area"][2]
        r_snip = snip.region(row["area"])
        for name in hud_mod.KP_ROW:
            if name not in icons:
                continue
            left = icons[name][1] + 1
            right = min(left + row["digit_width"], area_right)
            later = [icons[k][0] for k in hud_mod.KP_ROW[hud_mod.KP_ROW.index(name) + 1 :] if k in icons]
            if later:
                right = min(right, later[0] - row["gap_before_next"])
            if right - left >= hud_mod.MIN_DIGIT_WIDTH:
                piece = r_snip.crop([left, y, right - left, h], upscale=1, gray=False, pad=0)
                if piece.size:
                    crops[name] = piece
    return crops


def _crop_region_from_layout(
    frame: np.ndarray,
    region_key: str,
    *,
    game_ratio: float | None = None,
) -> np.ndarray | None:
    spec = _MINIMAP_REGIONS.get(region_key)
    if not spec or frame is None or frame.size == 0:
        return None
    anchor = tuple(spec["anchor"])
    roi = tuple(spec["roi"])
    prev_aspect = layout.game_aspect()
    try:
        if game_ratio is not None:
            layout.set_game_aspect(float(game_ratio))
        mapping = layout.Mapping(frame.shape, _MINIMAP_BASE, anchor)
        x0, y0, x1, y1 = mapping.box(roi)
        sx, sy = float(mapping.sx), float(mapping.sy)
    finally:
        if game_ratio is not None:
            layout.set_game_aspect(prev_aspect)
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, min(fw, x0)), max(0, min(fh, y0))
    x1, y1 = max(x0, min(fw, x1)), max(y0, min(fh, y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    sub = frame[y0:y1, x0:x1].copy()
    if spec.get("unsqueeze_to_base_aspect") and sx > 1e-6 and sy > 1e-6:
        stretch = sx / sy
        if abs(stretch - 1.0) >= 0.05:
            target_w = max(8, int(round(sub.shape[1] / stretch)))
            if target_w != sub.shape[1]:
                interp = cv2.INTER_AREA if target_w < sub.shape[1] else cv2.INTER_LINEAR
                sub = cv2.resize(sub, (target_w, sub.shape[0]), interpolation=interp)
    return sub


def detect_ring_closing(frame: np.ndarray, *, game_ratio: float | None = None) -> bool:
    """用白框贯通边界与左端暖橙色条双条件判定是否正在缩圈"""
    bar = _crop_region_from_layout(frame, "ring_closing_bar", game_ratio=game_ratio)
    if bar is None or bar.size == 0 or bar.ndim != 3 or bar.shape[0] < 6 or bar.shape[1] < 40:
        return False
    spec = _MINIMAP_REGIONS.get("ring_closing_bar") or {}
    h, w = bar.shape[:2]
    g = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ix0, ix1 = int(w * 0.04), int(w * 0.88)
    top_band = g[: max(2, h // 3), ix0:ix1]
    bot_band = g[h - max(2, h // 3) :, ix0:ix1]
    mid_band = g[max(1, h // 3) : max(2, h - h // 3), ix0:ix1]
    mid_med = np.median(mid_band, axis=0)
    top_edge = float((top_band.max(axis=0) >= mid_med + 18.0).mean())
    bot_edge = float((bot_band.max(axis=0) >= mid_med + 18.0).mean())
    border_ok = min(top_edge, bot_edge) >= float(spec.get("border_continuity_min", 0.68))

    band = bar[max(0, int(h * 0.20)) : max(1, int(h * 0.80)), :]
    b = band[:, :, 0].astype(np.int16)
    g_ch = band[:, :, 1].astype(np.int16)
    r = band[:, :, 2].astype(np.int16)
    warm = (r >= 120) & ((r - b) >= 40) & ((r - g_ch) >= 12)
    col_hit = warm.mean(axis=0) >= 0.30
    left_edge_hit = float(col_hit[: max(1, w // 6)].mean())
    best_run = cur_run = 0
    for hit in col_hit:
        if hit:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0
    warm_ok = (best_run / max(1, w)) >= float(spec.get("warm_run_ratio_min", 0.18)) and left_edge_hit >= 0.60
    return bool(border_ok or warm_ok)


def extract_clock_crop(
    frame: np.ndarray,
    *,
    game_ratio: float | None = None,
    closing: bool | None = None,
) -> tuple[np.ndarray | None, bool]:
    """按标定布局裁出缩圈时钟区域 并返回是否处于缩圈状态"""
    is_closing = detect_ring_closing(frame, game_ratio=game_ratio) if closing is None else bool(closing)
    key = "ring_clock_close" if is_closing else "ring_clock_wait"
    return _crop_region_from_layout(frame, key, game_ratio=game_ratio), is_closing


def _load_ring_phase_templates() -> tuple[np.ndarray, np.ndarray] | None:
    """加载并归一化六套纯数字内核模板"""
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
    """对齐白环圆心后匹配六套内核模板 识别一到六轮圈号"""
    if badge_img is None or badge_img.size == 0 or badge_img.shape[0] < 12 or badge_img.shape[1] < 12:
        return None, 0.0
    loaded = _load_ring_phase_templates()
    if loaded is None:
        return None, 0.0
    tpl_flat, rounds = loaded

    g = cv2.cvtColor(badge_img, cv2.COLOR_BGR2GRAY) if badge_img.ndim == 3 else badge_img
    if g.shape != (32, 32):
        interp = cv2.INTER_AREA if g.shape[0] > 32 else cv2.INTER_LINEAR
        g32 = cv2.resize(g, (32, 32), interpolation=interp)
    else:
        g32 = g

    gf = g32.astype(np.float32)
    if float(gf.std()) < 12.0:
        return None, 0.0

    gpad = cv2.copyMakeBorder(gf, 2, 4, 2, 2, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(gpad, _RING_BADGE_TPL, cv2.TM_CCOEFF_NORMED)
    _, mv, _, ml = cv2.minMaxLoc(res)
    if not np.isfinite(mv) or float(mv) < min_ring_ncc or ml[0] < 0 or ml[1] < 0:
        return None, 0.0

    patch = gpad[ml[1] : ml[1] + 25, ml[0] : ml[0] + 25]
    r_val = float(patch[_RING_BADGE_RING_MASK].mean())
    m_val = float(patch[_RING_BADGE_MOAT_MASK].mean())
    c_vals = patch[_RING_BADGE_CORE_MASK]
    c_span = float(c_vals.max() - c_vals.min())
    if r_val < 135.0 or (r_val - m_val) < 60.0 or c_span < 55.0:
        return None, 0.0

    cx = int(ml[0]) + 10
    cy = int(ml[1]) + 10
    if not (6 <= cx <= 25 and 6 <= cy <= 26):
        return None, 0.0

    dpad = cv2.copyMakeBorder(gf, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    y0, x0 = cy + 2, cx + 3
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
    frame: np.ndarray,
    *,
    game_ratio: float | None = None,
    ring_closing: bool | None = None,
) -> tuple[int | None, float]:
    """在缩圈等待期读取圈号 缩圈中直接短路返回"""
    if ring_closing is True or frame is None or frame.size == 0:
        return None, 0.0
    if ring_closing is None and detect_ring_closing(frame, game_ratio=game_ratio):
        return None, 0.0
    badge = _crop_region_from_layout(frame, "ring_phase_badge", game_ratio=game_ratio)
    if badge is None or badge.size == 0:
        return None, 0.0
    return read_ring_phase_badge_crop(badge)


def extract_compass_heading_crop(frame: np.ndarray, *, game_ratio: float | None = None) -> np.ndarray | None:
    """裁出顶部指南针中心方位角格 并过滤低对比过曝帧"""
    sub = _crop_region_from_layout(frame, "compass_heading", game_ratio=game_ratio)
    if sub is None or sub.size == 0:
        return None
    spec = _MINIMAP_REGIONS.get("compass_heading") or {}
    min_span = float(spec.get("min_fg_inner_span", 20.0))
    h, w = sub.shape[:2]
    inner = sub[max(1, h // 6) : max(2, h - h // 6), max(1, w // 8) : max(2, w - w // 8)]
    if inner.size:
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY) if inner.ndim == 3 else inner
        span = float(np.percentile(gray, 98) - np.percentile(gray, 2))
        if span < min_span:
            return None
    return sub


def extract_minimap_96_gray(frame: np.ndarray, *, game_ratio: float | None = None) -> np.ndarray | None:
    """裁出小地图并反拉伸为 96x96 灰度图"""
    sub = _crop_region_from_layout(frame, "minimap", game_ratio=game_ratio)
    if sub is None or sub.size == 0:
        return None
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
    if gray.shape != (96, 96):
        gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    return gray.astype(np.uint8, copy=False)


def extract_minimap_96_bgr(frame: np.ndarray, *, game_ratio: float | None = None) -> np.ndarray | None:
    """裁出小地图并反拉伸为 96x96 彩色关键帧"""
    sub = _crop_region_from_layout(frame, "minimap", game_ratio=game_ratio)
    if sub is None or sub.size == 0:
        return None
    bgr = cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR) if sub.ndim == 2 else sub[:, :, :3]
    if bgr.shape[:2] != (96, 96):
        bgr = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    return bgr.astype(np.uint8, copy=False)


def extract_minimap_160_bgr(frame: np.ndarray, *, game_ratio: float | None = None) -> np.ndarray | None:
    """从原生小地图裁片反拉伸并缩放到一百六十彩色图 供无底图队友检测器使用"""
    _, mm_160 = extract_minimap_96_and_160_bgr(frame, game_ratio=game_ratio)
    return mm_160


def extract_minimap_96_and_160_bgr(
    frame: np.ndarray,
    *,
    game_ratio: float | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """单次裁出反拉伸小地图并分别直接缩放至九十六与一百六十 避免二次重采样模糊"""
    sub = _crop_region_from_layout(frame, "minimap", game_ratio=game_ratio)
    if sub is None or sub.size == 0:
        return None, None
    bgr = cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR) if sub.ndim == 2 else sub[:, :, :3]
    h, w = bgr.shape[:2]
    mm_96 = bgr if (h == 96 and w == 96) else cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    if h == 160 and w == 160:
        mm_160 = bgr
    else:
        interp_160 = cv2.INTER_AREA if (h > 160 or w > 160) else cv2.INTER_LINEAR
        mm_160 = cv2.resize(bgr, (160, 160), interpolation=interp_160)
    return mm_96.astype(np.uint8, copy=False), mm_160.astype(np.uint8, copy=False)


def set_fullmap_detector(fn: Callable[..., bool] | None) -> None:
    """覆盖全屏大地图判定回调 供单测或外部模块注入"""
    global _FULLMAP_DETECTOR_OVERRIDE
    _FULLMAP_DETECTOR_OVERRIDE = fn


def set_map_register_module(mod: Any) -> None:
    """覆盖全局配准模块 传 False 恢复自动加载"""
    global _MAP_REGISTER_OVERRIDE
    _MAP_REGISTER_OVERRIDE = mod


def try_load_map_register() -> Any:
    """按需发现并缓存纯视觉地图配准模块"""
    global _MAP_REGISTER_CACHE
    if _MAP_REGISTER_OVERRIDE is not False:
        return _MAP_REGISTER_OVERRIDE
    if _MAP_REGISTER_CACHE is not False:
        return _MAP_REGISTER_CACHE
    try:
        _MAP_REGISTER_CACHE = importlib.import_module("map_register")
    except ImportError:
        _MAP_REGISTER_CACHE = None
    return _MAP_REGISTER_CACHE


def try_load_micro_hud() -> Any:
    """按需发现并缓存左下角血甲与阵型微视觉模块"""
    global _MICRO_HUD_CACHE
    if _MICRO_HUD_CACHE is not False:
        return _MICRO_HUD_CACHE
    try:
        _MICRO_HUD_CACHE = importlib.import_module("inmatch_micro_hud")
    except ImportError:
        _MICRO_HUD_CACHE = None
    return _MICRO_HUD_CACHE


def is_minimap_steady(prev_gray_96: np.ndarray | None, curr_gray_96: np.ndarray | None) -> bool:
    """平稳帧差门控 用于在平稳窗口捕获清晰彩色小地图关键帧"""
    mod = try_load_map_register()
    fn = getattr(mod, "is_minimap_steady_96", None) if mod is not None else None
    if callable(fn):
        ok, _ = fn(prev_gray_96, curr_gray_96)
        return bool(ok)
    return True


def has_minimap_frame(
    frame: np.ndarray,
    *,
    game_ratio: float | None = None,
    min_tb: float | None = None,
    min_right: float | None = None,
) -> bool:
    """校验小地图上下亮边与右边框 区分正常对局与跳伞和大地图"""
    spec = _MINIMAP_REGIONS.get("minimap") or {}
    if not spec or frame is None or frame.size == 0:
        return False
    gate = spec.get("border_gate") or {}
    tb_thr = float(gate.get("min_top_bottom_continuity", 0.42) if min_tb is None else min_tb)
    rt_thr = float(gate.get("min_right_tick_continuity", 0.25) if min_right is None else min_right)

    prev_aspect = layout.game_aspect()
    try:
        if game_ratio is not None:
            layout.set_game_aspect(float(game_ratio))
        mapping = layout.Mapping(frame.shape, _MINIMAP_BASE, tuple(spec["anchor"]))
        x0, y0, x1, y1 = mapping.box(tuple(spec["roi"]))
    finally:
        if game_ratio is not None:
            layout.set_game_aspect(prev_aspect)

    h, w = frame.shape[:2]
    if x1 - x0 < 60 or y1 - y0 < 60 or y0 < 5 or y1 >= h - 5 or x0 < 5 or x1 >= w - 5:
        return False
    patch = frame[y0 - 5 : y1 + 6, x0 - 5 : x1 + 6]
    g = (cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch).astype(np.float32)
    gh, gw = g.shape
    ix0, ix1 = int(gw * 0.12), int(gw * 0.88)
    iy0, iy1 = int(gh * 0.12), int(gh * 0.88)
    top_strip = g[:11, ix0:ix1]
    bot_strip = g[-11:, ix0:ix1]
    right_strip = g[iy0:iy1, -11:]
    top_diff = top_strip - np.median(top_strip, axis=0, keepdims=True)
    bot_diff = bot_strip - np.median(bot_strip, axis=0, keepdims=True)
    right_diff = right_strip - np.median(right_strip, axis=1, keepdims=True)
    t_row = float((top_diff >= 18.0).mean(axis=1).max())
    b_row = float((bot_diff >= 18.0).mean(axis=1).max())
    r_col = float((right_diff >= 18.0).mean(axis=0).max())
    return bool(min(t_row, b_row) >= tb_thr and r_col >= rt_thr)


def is_fullmap_open_probe_160x90(thumb_bgr: np.ndarray) -> bool:
    """基于 160x90 缩略图的轻量化大地图初筛 命中后再单帧精准补抓"""
    if thumb_bgr is None or thumb_bgr.size == 0 or thumb_bgr.ndim < 2:
        return False
    h, w = thumb_bgr.shape[:2]
    if h < 48 or w < 80:
        return False
    gray = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2GRAY) if thumb_bgr.ndim == 3 else thumb_bgr
    bot_y0 = max(0, min(h - 3, int(round(h * 0.935))))
    bot_band = gray[bot_y0:h, int(w * 0.10) : int(w * 0.90)]
    if bot_band.size == 0:
        return False
    if float(np.median(bot_band)) > 42.0 or float(np.percentile(bot_band, 85)) > 82.0:
        return False
    side = max(16, min(w, bot_y0))
    sq_x0 = max(0, (w - side) // 2)
    sq_x1 = min(w, sq_x0 + side)
    center_sq = gray[int(bot_y0 * 0.12) : int(bot_y0 * 0.88), sq_x0 + int(side * 0.12) : sq_x1 - int(side * 0.12)]
    if center_sq.size == 0 or (float(np.std(center_sq)) < 11.0 and float(np.mean(center_sq)) < 25.0):
        return False
    # 拦截顶部背包标签亮条 捍卫者展示页由补抓阶段全分辨率 is_fullmap_open 复核
    top_strip = gray[int(h * 0.015) : int(h * 0.085), int(w * 0.28) : int(w * 0.72)]
    if top_strip.size > 0:
        bright_ratio = float((top_strip >= 165).mean())
        if bright_ratio >= 0.12 and float(np.percentile(top_strip, 90) - np.percentile(top_strip, 20)) >= 90.0:
            return False
    if sq_x0 >= 10 and (w - sq_x1) >= 10:
        left_wing = gray[int(h * 0.18) : int(h * 0.84), 2 : sq_x0 - 2]
        right_wing = gray[int(h * 0.18) : int(h * 0.84), sq_x1 + 2 : w - 2]
        if left_wing.size > 0 and right_wing.size > 0:
            if float(np.percentile(left_wing, 75)) > 68.0 or float(np.percentile(right_wing, 75)) > 68.0:
                return False
    return True


def is_fullmap_open(
    frame_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: Any = "auto",
    game_ratio: float | None = None,
) -> bool:
    """判定全屏大地图界面 联合小地图消失 底部黑栏与排除背包标签"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return False
    if _FULLMAP_DETECTOR_OVERRIDE is not None:
        return bool(_FULLMAP_DETECTOR_OVERRIDE(frame_bgr, aspect=aspect, bars=bars))
    mod = try_load_map_register()
    if mod is not None and callable(getattr(mod, "is_fullmap_open", None)):
        return bool(mod.is_fullmap_open(frame_bgr, aspect=aspect, bars=bars))

    eff_ratio = game_ratio
    if eff_ratio is None and isinstance(aspect, (int, float)):
        eff_ratio = float(aspect)
    if has_minimap_frame(frame_bgr, game_ratio=eff_ratio):
        return False

    h, w = frame_bgr.shape[:2]
    if h < 160 or w < 160:
        return False
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr

    bot_y0 = max(0, min(h - 4, int(round(h * 0.935))))
    bot_band = gray[bot_y0:h, int(w * 0.10) : int(w * 0.90)]
    if bot_band.size == 0:
        return False
    if float(np.median(bot_band)) > 38.0 or float(np.percentile(bot_band, 85)) > 75.0:
        return False

    side = max(16, min(w, bot_y0))
    sq_x0 = max(0, (w - side) // 2)
    sq_x1 = min(w, sq_x0 + side)
    center_sq = gray[int(bot_y0 * 0.10) : int(bot_y0 * 0.90), sq_x0 + int(side * 0.10) : sq_x1 - int(side * 0.10)]
    if center_sq.size == 0 or float(np.std(center_sq)) < 12.0:
        return False

    top_strip = gray[int(h * 0.015) : int(h * 0.080), int(w * 0.28) : int(w * 0.72)]
    if top_strip.size > 0:
        bright_ratio = float((top_strip >= 165).mean())
        if bright_ratio >= 0.12 and float(np.percentile(top_strip, 90) - np.percentile(top_strip, 20)) >= 95.0:
            return False

    if sq_x0 >= 24 and (w - sq_x1) >= 24:
        left_wing = gray[int(h * 0.18) : int(h * 0.84), 4 : sq_x0 - 4]
        right_wing = gray[int(h * 0.18) : int(h * 0.84), sq_x1 + 4 : w - 4]
        if left_wing.size > 0 and right_wing.size > 0:
            if float(np.percentile(left_wing, 75)) > 65.0 or float(np.percentile(right_wing, 75)) > 65.0:
                return False
    return True


def extract_fullmap_512_jpeg(
    frame_bgr: np.ndarray,
    *,
    quality: int = FULLMAP_JPEG_QUALITY,
    game_ratio: float | None = None,
    bars: Any = "auto",
) -> bytes | None:
    """裁出居中大地图方框并编码为 512x512 内存 JPEG"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return None
    mod = try_load_map_register()
    crop_fn = getattr(mod, "crop_fullmap_512", None) if mod is not None else None
    if callable(crop_fn):
        resized = crop_fn(frame_bgr, aspect=game_ratio, bars=bars, out_size=FULLMAP_SIZE)
        if resized is None or resized.size == 0:
            return None
        if resized.ndim == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    else:
        h, w = frame_bgr.shape[:2]
        map_h = max(16, min(h, int(round(h * 0.935))))
        side = min(w, map_h)
        x0 = max(0, (w - side) // 2)
        crop = frame_bgr[0:map_h, x0 : x0 + side]
        if crop.size == 0:
            return None
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        interp = cv2.INTER_AREA if (crop.shape[0] > FULLMAP_SIZE or crop.shape[1] > FULLMAP_SIZE) else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (FULLMAP_SIZE, FULLMAP_SIZE), interpolation=interp)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


SPECTATE_TOP_HUD_DY_1080 = 48


def compute_video_roi_boxes(vw: int, vh: int, game_ratio: float | None = None) -> dict[str, tuple[int, int, int, int]]:
    """按目标分辨率与画面比例计算四块核心区域的偶数像素裁框 用于单次多区域滤镜打包"""
    def _even_box(x0: int, y0: int, x1: int, y1: int, pad: int = 0) -> tuple[int, int, int, int]:
        ex0 = max(0, ((x0 - pad) // 2) * 2)
        ey0 = max(0, ((y0 - pad) // 2) * 2)
        ex1 = min(vw, ((x1 + pad + 1) // 2) * 2)
        ey1 = min(vh, ((y1 + pad + 1) // 2) * 2)
        w = max(16, min(vw - ex0, ((ex1 - ex0) // 2) * 2))
        h = max(16, min(vh - ey0, ((ey1 - ey0) // 2) * 2))
        return (ex0, ey0, ex0 + w, ey0 + h)

    top_cfg = hud_mod.load_config(hud_mod.CONFIG_NAME)
    hud_base = tuple(top_cfg["base_resolution"])
    top_box = top_cfg["top_right"]["box"]
    top_anchor = top_cfg["top_right"].get("anchor")

    prev_aspect = layout.game_aspect()
    try:
        if game_ratio is not None:
            layout.set_game_aspect(float(game_ratio))
        tr_map = layout.Mapping((vh, vw), hud_base, top_anchor)
        tx0, ty0, tx1, ty1 = tr_map.box(top_box)

        # 左上超级框同时覆盖小地图 缩圈条 时钟 圈号徽章与观战下移四十八像素余量
        spec_dy = int(round(SPECTATE_TOP_HUD_DY_1080 * vh / 1080.0))
        tl_xs, tl_ys = [], []
        for rkey in ("minimap", "ring_closing_bar", "ring_clock_wait", "ring_clock_close", "ring_phase_badge"):
            spec = _MINIMAP_REGIONS.get(rkey)
            if not spec:
                continue
            m = layout.Mapping((vh, vw), _MINIMAP_BASE, tuple(spec["anchor"]))
            bx0, by0, bx1, by1 = m.box(tuple(spec["roi"]))
            tl_xs.extend((bx0, bx1))
            tl_ys.extend((by0, by1))
        if tl_xs and tl_ys:
            tl_box = _even_box(min(tl_xs), min(tl_ys), max(tl_xs), max(tl_ys) + spec_dy, pad=12)
        else:
            tl_box = _even_box(0, 0, int(vw * 0.22), int(vh * 0.36) + spec_dy)

        cspec = _MINIMAP_REGIONS.get("compass_heading")
        if cspec:
            cm = layout.Mapping((vh, vw), _MINIMAP_BASE, tuple(cspec["anchor"]))
            cx0, cy0, cx1, cy1 = cm.box(tuple(cspec["roi"]))
            cmp_box = _even_box(cx0, cy0, cx1, cy1 + spec_dy, pad=8)
        else:
            cmp_box = _even_box(int(vw * 0.44), 0, int(vw * 0.56), int(vh * 0.08) + spec_dy)

        # 左下血甲区覆盖自身与两位队友全部血条 护甲 倒地与复活提示框
        bl_map = layout.Mapping((vh, vw), (1920, 1080), ("bottom", "left"))
        bx0, by0, bx1, by1 = bl_map.box((30, 760, 410, 315))
        bl_box = _even_box(bx0, by0, bx1, by1, pad=8)
    finally:
        if game_ratio is not None:
            layout.set_game_aspect(prev_aspect)

    tr_box = _even_box(tx0, ty0, tx1, ty1, pad=0)
    # 观战右上条带独立下移裁框 保持存活裁框零偏移
    tr_spec_box = _even_box(tx0, min(vh - 16, ty0 + spec_dy), tx1, min(vh, ty1 + spec_dy), pad=0)
    return {
        "top_right": tr_box,
        "top_right_spec": tr_spec_box,
        "top_left": tl_box,
        "compass": cmp_box,
        "bottom_left": bl_box,
    }


def load_map_calibration(map_slug: str | None = None, base_dir: Path | None = None) -> dict[str, Any] | None:
    """读取统一地图标定表 优先环境变量 其次本地地图目录 最后随包配置"""
    cands: list[Path] = []
    env_p = (os.environ.get("EVO_MAP_CALIBRATION_PATH") or "").strip().strip('"')
    if env_p:
        cands.append(Path(env_p))
    root_dir = Path(base_dir) if base_dir is not None else Path(DATA_DIR)
    cands.append(root_dir / "maps" / "map_calibration.json")
    cands.append(CONFIG_DIR / "crnn_hud" / "map_calibration.json")
    raw_data: dict[str, Any] | None = None
    for fp in cands:
        if not fp.is_file():
            continue
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            raw_data = data
            break
    if raw_data is None:
        return None
    if map_slug is None:
        return raw_data
    mod = try_load_map_register()
    res_fn = getattr(mod, "resolve_map_calib", None) if mod is not None else None
    if callable(res_fn):
        entry = res_fn(raw_data, map_slug)
        return dict(entry) if isinstance(entry, dict) and entry else None
    maps = raw_data.get("maps") if isinstance(raw_data.get("maps"), dict) else raw_data
    if not isinstance(maps, dict):
        return None
    entry = maps.get(map_slug)
    if not isinstance(entry, dict) and "__" in str(map_slug):
        entry = maps.get(str(map_slug).split("__", 1)[0])
    return dict(entry) if isinstance(entry, dict) else None
