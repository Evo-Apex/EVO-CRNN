"""Evo 适配层：桥接 replay_vision 所需的黑边解析与小地图白框检测（零 PyTorch）。"""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np

import game_aspect
import layout
from paths import CONFIG_DIR

_MINIMAP_LAYOUT_FILE = CONFIG_DIR / "crnn_hud" / "minimap_layout.json"
_MINIMAP_LAYOUT_CFG = json.loads(_MINIMAP_LAYOUT_FILE.read_text(encoding="utf-8")) if _MINIMAP_LAYOUT_FILE.is_file() else {}
_MINIMAP_BASE_RES = tuple(_MINIMAP_LAYOUT_CFG.get("base_resolution", (1920, 1080)))
_MINIMAP_SPEC = (_MINIMAP_LAYOUT_CFG.get("regions") or {}).get("minimap") or {}
_MINIMAP_ANCHOR = tuple(_MINIMAP_SPEC.get("anchor", ("top", "left")))
_MINIMAP_ROI = tuple(_MINIMAP_SPEC.get("roi", (49, 48, 244, 242)))
MINIMAP_BASE_RES = _MINIMAP_BASE_RES
MINIMAP_ANCHOR = _MINIMAP_ANCHOR
MINIMAP_ROI = _MINIMAP_ROI
_ASPECT_MAP = {
    "16:9": 16 / 9, "16:10": 16 / 10, "4:3": 4 / 3, "4:3-stretch": 4 / 3,
    "4:3-bars": 4 / 3, "5:4": 5 / 4, "21:9": 64 / 27, "16:11": 16 / 11,
}
_BAR_RULES_CACHE: dict[str, Any] | None = None


def _parse_aspect(aspect: str | float | None) -> float | None:
    if aspect is None:
        return None
    if isinstance(aspect, (int, float)):
        return float(aspect) if aspect > 0 else None
    key = str(aspect).strip()
    if not key or key in ("unknown", "other", "auto"):
        return None
    if key in _ASPECT_MAP:
        return _ASPECT_MAP[key]
    if ":" in key:
        a, b = key.split(":", 1)
        try:
            fa, fb = float(a), float(b)
            return fa / fb if fa > 0 and fb > 0 else None
        except ValueError:
            return None
    return None


def resolve_bars(
    img_bgr: np.ndarray,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
) -> tuple[float | None, tuple[float, float, float, float] | None]:
    global _BAR_RULES_CACHE
    asp = _parse_aspect(aspect)
    if bars == "auto":
        if _BAR_RULES_CACHE is None:
            _BAR_RULES_CACHE = game_aspect.bar_rules()
        found = game_aspect.find_bars(img_bgr, rules=_BAR_RULES_CACHE, aspect=asp)
        resolved = tuple(found) if isinstance(found, tuple) and len(found) == 4 and any(found) else None
    elif isinstance(bars, (tuple, list)) and len(bars) == 4 and any(bars):
        resolved = (float(bars[0]), float(bars[1]), float(bars[2]), float(bars[3]))
    else:
        resolved = None
    return asp, resolved


def unsqueeze_crop_to_base_aspect(crop: np.ndarray, mapping: layout.Mapping) -> np.ndarray:
    """按横向纵向缩放比还原拉伸画幅下的物理正方形裁片"""
    if crop is None or crop.size == 0:
        return crop
    sx, sy = float(mapping.sx), float(mapping.sy)
    if sx > 1e-6 and sy > 1e-6:
        stretch = sx / sy
        if abs(stretch - 1.0) >= 0.05:
            target_w = max(8, int(round(crop.shape[1] / stretch)))
            if target_w != crop.shape[1]:
                interp = cv2.INTER_AREA if target_w < crop.shape[1] else cv2.INTER_LINEAR
                return cv2.resize(crop, (target_w, crop.shape[0]), interpolation=interp)
    return crop


def has_minimap_frame(
    img_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
    min_tb: float = 0.42,
    min_right: float = 0.25,
) -> tuple[bool, float]:
    asp, resolved = resolve_bars(img_bgr, aspect=aspect, bars=bars)
    mp = layout.Mapping(img_bgr.shape, _MINIMAP_BASE_RES, _MINIMAP_ANCHOR, aspect=asp, bars=resolved)
    x0, y0, x1, y1 = mp.box(_MINIMAP_ROI)
    h, w = img_bgr.shape[:2]
    if x1 - x0 < 60 or y1 - y0 < 60 or y0 < 5 or y1 >= h - 5 or x0 < 5 or x1 >= w - 5:
        return False, 0.0
    patch = img_bgr[y0 - 5 : y1 + 6, x0 - 5 : x1 + 6]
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
    tb = min(t_row, b_row)
    return bool(tb >= min_tb and r_col >= min_right), round(min(tb, r_col), 4)
