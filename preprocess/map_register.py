"""Zero-PyTorch pure-CV map registration and absolute [0, 1] trajectory closure.

Implements the four post-match absolute localization primitives:
1. is_fullmap_open / crop_fullmap_512: sub-millisecond in-match M full-screen
   map detector and 512x512 square map cropper immune to Tab false positives.
2. extract_fullmap_anchor: registers unzoomed (fast path) or scroll-zoomed M
   frames onto a reference map atlas, extracts colorblind-invariant squad arrows
   with nearby-minimap self-centering or view-cone local-player disambiguation,
   and detects the safe-zone circle via vectorized atlas-subtracted RANSAC.
3. register_vo_mosaic_to_map: fast 256-pyramid cached-variance coarse search
   plus 1024 sub-pixel refinement over 96x96 minimap keyframes with VO-guided
   RANSAC consensus, supporting fixed-north, heading-up rotating minimaps with
   micro-angle sweep, optional M-anchor seeds, and late-ring auto-zoom.
4. fuse_vo_and_anchors: uncertainty-weighted bidirectional anchor-pinned smoother
   converting relative VoStep chains into absolute [0, 1] minimap_xy trajectories
   with explicit four-state status (skydive / locked / estimated / lost).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .compass_reader import circular_diff_deg
from .inmatch_cropper import has_minimap_frame, resolve_bars
from .minimap_vo import VoStep, derotate_minimap_96

DEFAULT_CALIB_PATH = Path(__file__).resolve().parent.parent / "config" / "map_calibration.json"
FULLMAP_CROP_SIZE = 512
FULLMAP_FOOTER_Y = 0.935
_ATLAS_PYR_CACHE: OrderedDict[tuple[str, int], "MapAtlasPyramid"] = OrderedDict()
_ATLAS_PYR_CACHE_MAX = 8

_GUIDE_ANGLES_DEG = np.arange(0, 360, 2, dtype=np.float32)
_GUIDE_ANGLES_RAD = np.deg2rad(_GUIDE_ANGLES_DEG)
_GUIDE_RS = np.arange(10, 39, dtype=np.float32)
_GUIDE_XS_POL = np.rint(47.5 + _GUIDE_RS[None, :] * np.sin(_GUIDE_ANGLES_RAD)[:, None]).astype(np.int32)
_GUIDE_YS_POL = np.rint(47.5 - _GUIDE_RS[None, :] * np.cos(_GUIDE_ANGLES_RAD)[:, None]).astype(np.int32)

_STEADY_YY, _STEADY_XX = np.ogrid[:96, :96]
_STEADY_RR = np.hypot(_STEADY_XX - 47.5, _STEADY_YY - 47.5)
_STEADY_RING_MASK = (_STEADY_RR >= 14.0) & (_STEADY_RR <= 38.0)


def is_minimap_steady_96(
    prev_gray_96: np.ndarray | None,
    curr_gray_96: np.ndarray | None,
    *,
    max_mad: float = 6.5,
) -> tuple[bool, float]:
    """Check whether consecutive 96x96 grayscale minimaps are visually steady (~0.008 ms).

    Designed for Evo hot-path [6.5s, 10.0s] steady-frame BGR keyframe capture so
    rotating-minimap players avoid capturing motion-blurred mid-flick BGR frames.
    """
    if prev_gray_96 is None or curr_gray_96 is None:
        return True, 0.0
    a = cv2.cvtColor(prev_gray_96, cv2.COLOR_BGR2GRAY) if prev_gray_96.ndim == 3 else prev_gray_96
    b = cv2.cvtColor(curr_gray_96, cv2.COLOR_BGR2GRAY) if curr_gray_96.ndim == 3 else curr_gray_96
    if a.shape != (96, 96) or b.shape != (96, 96):
        return True, 0.0
    mad = float(np.abs(a[_STEADY_RING_MASK].astype(np.int16) - b[_STEADY_RING_MASK].astype(np.int16)).mean())
    return bool(mad <= max_mad), round(mad, 3)


def _to_sobel_mag_f32(img: np.ndarray) -> np.ndarray:
    """Compute contrast-normalized Sobel gradient magnitude for illumination-invariant matching."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    scale = 255.0 / max(float(np.percentile(mag, 99)), 1.0)
    return np.clip(mag * scale, 0.0, 255.0).astype(np.float32)


@dataclass(frozen=True)
class RingWindow:
    round_idx: int
    t_start: float
    t_close: float | None
    t_end: float


@dataclass(frozen=True)
class ReconstructedSafeZone:
    round_idx: int
    t_start: float
    t_end: float
    cx: float
    cy: float
    r: float
    source: str
    conf: float
    arc_frames: int = 0
    ray_inliers: int = 0

    def to_safe_zone_dict(self) -> dict[str, Any]:
        return {
            "cx": round(float(self.cx), 4),
            "cy": round(float(self.cy), 4),
            "r": round(float(self.r), 4),
            "round": int(self.round_idx),
            "source": str(self.source),
            "conf": round(float(self.conf), 4),
        }


@dataclass(frozen=True)
class FullMapAnchor:
    t: float
    segment_id: int
    player_xy: tuple[float, float] | None
    teammates_xy: list[tuple[float, float]]
    safe_zone: dict[str, float] | None
    zoomed: bool
    conf: float
    viewport_norm: tuple[float, float, float, float]

    def to_replay_dict(self) -> dict[str, Any]:
        return {
            "t": round(float(self.t), 3),
            "segment_id": int(self.segment_id),
            "player_xy": [round(float(self.player_xy[0]), 4), round(float(self.player_xy[1]), 4)]
            if self.player_xy is not None
            else None,
            "teammates_xy": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in self.teammates_xy],
            "safe_zone": {
                "cx": round(float(self.safe_zone["cx"]), 4),
                "cy": round(float(self.safe_zone["cy"]), 4),
                "r": round(float(self.safe_zone["r"]), 4),
            }
            if self.safe_zone is not None
            else None,
            "zoomed": bool(self.zoomed),
        }


@dataclass(frozen=True)
class MapAnchor:
    t: float
    segment_id: int
    xy: tuple[float, float]
    conf: float
    source: str
    frame_idx: int | None = None
    sz4k: float | None = None
    safe_zone: dict[str, float] | None = None


@dataclass(frozen=True)
class MapTrackPoint:
    t: float
    segment_id: int
    minimap_xy: tuple[float, float] | None
    minimap_conf: float
    minimap_state: str
    safe_zone: dict[str, float] | None = None


def _static_geom_mask(sz: int, *, circular_outer: bool, center_frac: float = 0.14, border_frac: float = 0.05) -> np.ndarray:
    """Build static geometric terrain mask shared across all frames of one scale tier."""
    mask = np.ones((sz, sz), dtype=np.uint8)
    yy, xx = np.mgrid[0:sz, 0:sz]
    c = (sz - 1) / 2.0
    rr = np.hypot(xx - c, yy - c)
    if center_frac > 0.0:
        mask[rr < sz * center_frac] = 0
    if circular_outer:
        mask[rr > sz * 0.45] = 0
    pad = max(2, int(round(sz * border_frac)))
    if sz > 2 * pad:
        mask[:pad, :] = 0
        mask[-pad:, :] = 0
        mask[:, :pad] = 0
        mask[:, -pad:] = 0
    return mask


class MapAtlasPyramid:
    """Reusable multi-resolution atlas cache with precomputed 256 local-energy maps."""

    def __init__(
        self,
        bgr_256: np.ndarray,
        bgr_512: np.ndarray,
        bgr_1024: np.ndarray,
        gray_256: np.ndarray,
        gray_512: np.ndarray,
        gray_1024: np.ndarray,
    ) -> None:
        self.bgr_256 = bgr_256
        self.bgr_512 = bgr_512
        self.bgr_1024 = bgr_1024
        self.gray_256 = gray_256
        self.gray_512 = gray_512
        self.gray_1024 = gray_1024
        self._bgr_256_f32 = tuple(bgr_256[:, :, ch].astype(np.float32) for ch in range(3))
        self._grad_256: np.ndarray | None = None
        self._grad_512: np.ndarray | None = None
        self._var256_cache: dict[tuple[str, int, bool], tuple[tuple[np.ndarray, ...], float]] = {}

    @property
    def grad_256(self) -> np.ndarray:
        if self._grad_256 is None:
            self._grad_256 = _to_sobel_mag_f32(self.gray_256)
        return self._grad_256

    @property
    def grad_512(self) -> np.ndarray:
        if self._grad_512 is None:
            self._grad_512 = _to_sobel_mag_f32(self.gray_512)
        return self._grad_512

    def get_inv_std_256(self, is_bgr: bool | str, sz: int, circular_outer: bool) -> tuple[tuple[np.ndarray, ...], float]:
        """Lazily precompute 1 / std(atlas_256) under static geometric mask for 0.33 ms coarse NCC."""
        if isinstance(is_bgr, str):
            mode = is_bgr
        else:
            mode = "bgr" if is_bgr else "gray"
        key = (mode, int(sz), bool(circular_outer))
        hit = self._var256_cache.get(key)
        if hit is not None:
            return hit
        m_u8 = _static_geom_mask(sz, circular_outer=circular_outer)
        m = m_u8.astype(np.float32)
        m_area = max(float(m.sum()), 1.0)
        if mode == "bgr":
            channels = self._bgr_256_f32
        elif mode == "grad":
            channels = (self.grad_256,)
        else:
            channels = (self.gray_256,)
        inv_stds: list[np.ndarray] = []
        for im in channels:
            i_sum = cv2.matchTemplate(im, m, cv2.TM_CCORR)
            i2_sum = cv2.matchTemplate(im * im, m, cv2.TM_CCORR)
            var = np.maximum(i2_sum - (i_sum * i_sum) / m_area, 1.0)
            inv_stds.append((1.0 / np.sqrt(var)).astype(np.float32))
        val = (tuple(inv_stds), m_area)
        self._var256_cache[key] = val
        return val

    @classmethod
    def from_image(cls, atlas_input: np.ndarray | str | Path | "MapAtlasPyramid") -> "MapAtlasPyramid":
        if isinstance(atlas_input, MapAtlasPyramid):
            return atlas_input
        cache_key: tuple[str, int] | None = None
        if isinstance(atlas_input, (str, Path)):
            fp = Path(atlas_input)
            try:
                st = fp.stat()
                cache_key = (str(fp.resolve()), int(st.st_mtime_ns))
            except OSError:
                cache_key = None
            if cache_key is not None and cache_key in _ATLAS_PYR_CACHE:
                _ATLAS_PYR_CACHE.move_to_end(cache_key)
                return _ATLAS_PYR_CACHE[cache_key]
            img = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
            if img is None or img.size == 0:
                raise FileNotFoundError(f"Failed to read map atlas image: {atlas_input}")
        else:
            img = np.asarray(atlas_input)

        if img.ndim == 2:
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            # 清理原图首行首列透明打包边 防止降采样边缘黑线干扰配准
            bgr = img[:, :, :3].copy()
            alpha = img[:, :, 3]
            if bgr.shape[0] > 1 and int((alpha[0, :] == 0).sum()) > bgr.shape[1] // 2:
                bgr[0, :] = bgr[1, :]
            if bgr.shape[1] > 1 and int((alpha[:, 0] == 0).sum()) > bgr.shape[0] // 2:
                bgr[:, 0] = bgr[:, 1]
        elif img.ndim == 3 and img.shape[2] == 3:
            bgr = img
        else:
            raise ValueError(f"Unsupported map atlas shape: {img.shape}")

        if bgr.dtype != np.uint8:
            bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        bgr_1024 = cv2.resize(bgr, (1024, 1024), interpolation=cv2.INTER_AREA) if bgr.shape[:2] != (1024, 1024) else bgr
        bgr_512 = cv2.resize(bgr_1024, (512, 512), interpolation=cv2.INTER_AREA)
        bgr_256 = cv2.resize(bgr_512, (256, 256), interpolation=cv2.INTER_AREA)
        gray_1024 = cv2.cvtColor(bgr_1024, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_512 = cv2.cvtColor(bgr_512, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_256 = cv2.cvtColor(bgr_256, cv2.COLOR_BGR2GRAY).astype(np.float32)
        pyr = cls(
            bgr_256=bgr_256,
            bgr_512=bgr_512,
            bgr_1024=bgr_1024,
            gray_256=gray_256,
            gray_512=gray_512,
            gray_1024=gray_1024,
        )
        if cache_key is not None:
            _ATLAS_PYR_CACHE[cache_key] = pyr
            while len(_ATLAS_PYR_CACHE) > _ATLAS_PYR_CACHE_MAX:
                _ATLAS_PYR_CACHE.popitem(last=False)
        return pyr


def load_map_calibration(path: str | Path | None = None) -> dict[str, Any]:
    """Load unified map_calibration.json containing per-map scale and world bounds."""
    fp = Path(path) if path is not None else DEFAULT_CALIB_PATH
    return json.loads(fp.read_text(encoding="utf-8"))


def resolve_map_calib(calib_or_entry: dict[str, Any] | None, map_key: str | None = None) -> dict[str, Any]:
    """Resolve either a full calibration document or a single per-map entry dict."""
    if not calib_or_entry:
        return {}
    if "maps" in calib_or_entry and isinstance(calib_or_entry["maps"], dict):
        maps = calib_or_entry["maps"]
        if map_key:
            mk = str(map_key).strip().lower()
            if mk in maps:
                return maps[mk]
            for entry in maps.values():
                if (
                    str(entry.get("map_code") or "").lower() == mk
                    or str(entry.get("map_name") or "").lower() == mk
                    or str(entry.get("map_name_zh") or "").lower() == mk
                ):
                    return entry
                for var in entry.get("variants") or ():
                    if isinstance(var, dict) and (
                        str(var.get("slug") or "").lower() == mk
                        or str(var.get("map_code") or "").lower() == mk
                    ):
                        return entry
        return {}
    return calib_or_entry


def get_known_ring_radii_norm(map_calib: dict[str, Any] | None, map_key: str | None = None) -> dict[int, float]:
    """Return verified positive normalized ring radii keyed by 1-based round index."""
    entry = resolve_map_calib(map_calib, map_key)
    raw = entry.get("ring_radii_norm")
    out: dict[int, float] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            if v is None:
                continue
            try:
                rnd = int(k)
                rv = float(v)
            except (TypeError, ValueError):
                continue
            if rnd >= 1 and rv > 0.0:
                out[rnd] = rv
    if out:
        return out
    raw_u = entry.get("ring_radii_units")
    span_u = float(entry.get("span_units") or 0.0)
    if isinstance(raw_u, dict) and span_u > 1.0:
        for k, v in raw_u.items():
            if v is None:
                continue
            try:
                rnd = int(k)
                rv = float(v) / span_u
            except (TypeError, ValueError):
                continue
            if rnd >= 1 and rv > 0.0:
                out[rnd] = rv
    return out


def get_ring_radius_norm(
    map_calib: dict[str, Any] | None,
    ring_phase: int | None,
    map_key: str | None = None,
) -> float | None:
    if ring_phase is None:
        return None
    known = get_known_ring_radii_norm(map_calib, map_key)
    return known.get(int(ring_phase))


def _is_color_frame_fast(frame: np.ndarray | bytes | bytearray | memoryview | None) -> bool:
    if frame is None:
        return False
    if isinstance(frame, np.ndarray):
        return frame.ndim == 3 and frame.shape[2] == 3
    return isinstance(frame, (bytes, bytearray, memoryview))


def _rect_from_bars(h: int, w: int, resolved: tuple[float, float, float, float] | None) -> tuple[int, int, int, int]:
    """Convert unified (left, top, right, bottom) bar fractions into active pixel rect (x0, y0, gw, gh)."""
    if resolved is None:
        return 0, 0, w, h
    # 严格遵守统一四元组顺序 左 上 右 下 与 screen_cropper 和底座保持一致
    bl, bt, br, bb = resolved
    x0 = max(0, min(w - 1, int(round(bl * w))))
    x1 = max(x0 + 1, min(w, int(round((1.0 - br) * w))))
    y0 = max(0, min(h - 1, int(round(bt * h))))
    y1 = max(y0 + 1, min(h, int(round((1.0 - bb) * h))))
    return x0, y0, x1 - x0, y1 - y0


def _active_game_rect(frame_bgr: np.ndarray, *, aspect: str | float | None = None, bars: Any = "auto") -> tuple[int, int, int, int]:
    h, w = frame_bgr.shape[:2]
    _, resolved = resolve_bars(frame_bgr, aspect=aspect, bars=bars)
    return _rect_from_bars(h, w, resolved)


def _to_gray_slice(patch: np.ndarray) -> np.ndarray:
    if patch.ndim == 2:
        return patch
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)


def is_fullmap_open(
    frame_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: Any = "auto",
) -> bool:
    """Detect whether the player currently has the M full-screen tactical map open (<0.15 ms).

    Uses an inverted short-circuit pipeline: probes a tiny decimated slice of the
    bottom hotkey footer bar first so 99% of gameplay frames exit in ~0.03 ms
    without full-frame color conversion or redundant black-bar scans.
    """
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return False
    h, w = frame_bgr.shape[:2]
    if w < 160 or h < 120:
        return False

    # 第一步极速预筛 若自动黑边模式且画面最底边本来就很亮 则既无黑边也无全屏地图黑底栏 直接短路返回
    if bars == "auto":
        r_by0 = int(round(h * 0.945))
        r_by1 = max(r_by0 + 2, int(round(h * 0.992)))
        r_bx0 = int(round(w * 0.12))
        r_bx1 = max(r_bx0 + 4, int(round(w * 0.88)))
        raw_bot = _to_gray_slice(frame_bgr[r_by0:r_by1:2, r_bx0:r_bx1:4])
        if raw_bot.size == 0 or float(np.median(raw_bot)) > 12.0:
            return False
        asp, resolved = resolve_bars(frame_bgr, aspect=aspect, bars="auto")
    else:
        asp, resolved = resolve_bars(frame_bgr, aspect=aspect, bars=bars)

    x0, y0, gw, gh = _rect_from_bars(h, w, resolved)
    if gw < 160 or gh < 120:
        return False

    # 第二步仅对有效画面底部按键黑条小切片转灰度 校验纯黑背景与白色按键字比例
    by0 = y0 + int(round(gh * 0.945))
    by1 = y0 + max(int(round(gh * 0.945)) + 2, int(round(gh * 0.992)))
    bx0 = x0 + int(round(gw * 0.12))
    bx1 = x0 + max(int(round(gw * 0.12)) + 4, int(round(gw * 0.88)))
    bot = _to_gray_slice(frame_bgr[by0:by1:2, bx0:bx1:4])
    if bot.size == 0:
        return False
    bot_p50 = float(np.median(bot))
    bot_p75 = float(np.percentile(bot, 75))
    bot_mean = float(bot.mean())
    bot_white = float((bot > 160).mean())
    if bot_p50 > 8.0 or bot_p75 > 12.0 or bot_mean < 6.0 or bot_mean > 68.0:
        return False
    if not (0.015 <= bot_white <= 0.28):
        return False

    # 第三步仅对中央地图方框稀疏抽样切片转灰度 排除纯黑过场与含大面积高亮卡片的背包页
    sq = int(round(gh * FULLMAP_FOOTER_Y))
    cx = x0 + gw // 2
    mx0 = max(x0, cx - sq // 2)
    mx1 = min(x0 + gw, cx + sq // 2)
    my0 = y0 + int(round(sq * 0.08))
    my1 = y0 + int(round(sq * 0.92))
    mid = _to_gray_slice(frame_bgr[my0:my1:6, mx0:mx1:6])
    if mid.size == 0:
        return False
    mid_mean = float(mid.mean())
    mid_std = float(mid.std())
    mid_hi230 = float((mid > 230).mean())
    if not (16.0 <= mid_mean <= 135.0):
        return False
    if not (12.0 <= mid_std <= 43.0):
        return False
    if mid_hi230 > 0.008:
        return False

    # 第四步复用已解析黑边确认左上角局内小地图边框确已消失 零重复扫描黑边
    mm_ok, _ = has_minimap_frame(frame_bgr, aspect=asp, bars=resolved)
    return not mm_ok


def crop_fullmap_512(
    frame_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: Any = "auto",
    out_size: int = FULLMAP_CROP_SIZE,
) -> np.ndarray:
    """Crop the centered square M-map viewport above the bottom hotkey bar and resize to 512x512 BGR."""
    x0, y0, gw, gh = _active_game_rect(frame_bgr, aspect=aspect, bars=bars)
    active = frame_bgr[y0 : y0 + gh, x0 : x0 + gw]
    sq_h = max(16, int(round(gh * FULLMAP_FOOTER_Y)))
    sq_w = min(gw, sq_h)
    cx = gw // 2
    sx0 = max(0, min(gw - sq_w, cx - sq_w // 2))
    crop = active[:sq_h, sx0 : sx0 + sq_w]
    if crop.shape[0] != out_size or crop.shape[1] != out_size:
        interp = cv2.INTER_AREA if crop.shape[0] >= out_size else cv2.INTER_LINEAR
        crop = cv2.resize(crop, (out_size, out_size), interpolation=interp)
    return crop


def _decode_bgr_input(img_in: np.ndarray | bytes | bytearray | memoryview | None) -> np.ndarray | None:
    if img_in is None:
        return None
    if isinstance(img_in, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(img_in, dtype=np.uint8)
        if buf.size == 0:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img if (img is not None and img.size > 0) else None
    arr = np.asarray(img_in)
    if arr.size == 0:
        return None
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _trim_footer_bar(img_bgr: np.ndarray) -> np.ndarray:
    """Trim bottom black hotkey bar if caller passed a full-height square M screenshot."""
    h, w = img_bgr.shape[:2]
    if h < 64:
        return img_bgr
    tail_start = int(round(h * 0.90))
    gray_tail = cv2.cvtColor(img_bgr[tail_start:, :], cv2.COLOR_BGR2GRAY)
    row_p50 = np.median(gray_tail, axis=1)
    dark_rows = np.where(row_p50 <= 8.0)[0]
    if len(dark_rows) >= max(4, int(h * 0.035)):
        cut_y = tail_start + int(dark_rows[0])
        if cut_y >= int(h * 0.85):
            return img_bgr[:cut_y, :]
    return img_bgr


def _build_terrain_mask(
    img: np.ndarray,
    *,
    mask_center_frac: float = 0.0,
    border_frac: float = 0.04,
    circular_outer: bool = False,
) -> np.ndarray:
    """Build uint8 mask keeping map terrain while suppressing bright UI icons, text, arrows, and rotated corners."""
    h, w = img.shape[:2]
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # 屏蔽高于 165 的高亮界面文字水印及高饱和霓虹图标 避免降采样混叠污染地形相关
        overlay = (gray > 165) | ((hsv[:, :, 1] > 135) & (hsv[:, :, 2] > 95))
    else:
        gray = img
        overlay = gray > 165
    k_sz = 5 if min(h, w) >= 64 else 3
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    overlay = cv2.dilate(overlay.astype(np.uint8), k) > 0
    mask = (~overlay).astype(np.uint8)
    # 仅在旋转模式下屏蔽旋正黑边零像素与外接圆四角 固定北保留完整方形四角地形
    if circular_outer:
        mask[gray <= 2] = 0
    if mask_center_frac > 0.0 or circular_outer:
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        rr = np.hypot(xx - cx, yy - cy)
        if mask_center_frac > 0.0:
            mask[rr < min(h, w) * mask_center_frac] = 0
        if circular_outer:
            mask[rr > min(h, w) * 0.45] = 0
    pad = max(2, int(round(min(h, w) * border_frac)))
    if h > 2 * pad and w > 2 * pad:
        mask[:pad, :] = 0
        mask[-pad:, :] = 0
        mask[:, :pad] = 0
        mask[:, -pad:] = 0
    return mask


def _resize_with_native_mask(
    img_native: np.ndarray,
    mask_native: np.ndarray,
    dst_w: int,
    dst_h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize image and native overlay mask together so bright overlays never bleed into downsampled terrain."""
    src_h, src_w = img_native.shape[:2]
    if src_w == dst_w and src_h == dst_h:
        return img_native, mask_native
    interp = cv2.INTER_AREA if (dst_w <= src_w and dst_h <= src_h) else cv2.INTER_LINEAR
    img_r = cv2.resize(img_native, (dst_w, dst_h), interpolation=interp)
    if dst_w <= src_w and dst_h <= src_h:
        # 严格剔除包含高亮图标混叠像素的降采样单元 若剩余面积不足则温和回退
        m_area = cv2.resize(mask_native * 255, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        m_r = (m_area >= 242).astype(np.uint8)
        if int(m_r.sum()) < max(36, int(dst_w * dst_h * 0.16)):
            m_r = (m_area >= 180).astype(np.uint8)
    else:
        m_r = (cv2.resize(mask_native * 255, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST) >= 128).astype(np.uint8)
    return img_r, m_r


def _masked_ncc_map(
    atlas_arr: np.ndarray,
    tpl_arr: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray | None:
    """Compute exact masked zero-mean NCC response map across 1 (gray) or 3 (BGR) channels."""
    if atlas_arr.shape[0] < tpl_arr.shape[0] or atlas_arr.shape[1] < tpl_arr.shape[1]:
        return None
    m = mask_u8.astype(np.float32)
    msum = float(m.sum())
    if msum < 24.0:
        return None

    if atlas_arr.ndim == 3 and tpl_arr.ndim == 3:
        acc = None
        used = 0
        for ch in range(3):
            im = atlas_arr[:, :, ch].astype(np.float32)
            tp = tpl_arr[:, :, ch].astype(np.float32)
            t_mean = float((tp * m).sum() / msum)
            t_zm = (tp - t_mean) * m
            t_norm = float(np.sqrt((t_zm * t_zm).sum()))
            if t_norm < 1e-4:
                continue
            num = cv2.matchTemplate(im, t_zm, cv2.TM_CCORR)
            i_sum = cv2.matchTemplate(im, m, cv2.TM_CCORR)
            i2_sum = cv2.matchTemplate(im * im, m, cv2.TM_CCORR)
            var = np.maximum(i2_sum - (i_sum * i_sum) / msum, 1.0)
            ncc = num / (np.sqrt(var) * t_norm)
            acc = ncc if acc is None else (acc + ncc)
            used += 1
        if acc is None or used == 0:
            return None
        return acc / float(used)

    im = atlas_arr.astype(np.float32) if atlas_arr.dtype != np.float32 else atlas_arr
    tp = tpl_arr.astype(np.float32) if tpl_arr.dtype != np.float32 else tpl_arr
    t_mean = float((tp * m).sum() / msum)
    t_zm = (tp - t_mean) * m
    t_norm = float(np.sqrt((t_zm * t_zm).sum()))
    if t_norm < 1e-4:
        return None
    num = cv2.matchTemplate(im, t_zm, cv2.TM_CCORR)
    i_sum = cv2.matchTemplate(im, m, cv2.TM_CCORR)
    i2_sum = cv2.matchTemplate(im * im, m, cv2.TM_CCORR)
    var = np.maximum(i2_sum - (i_sum * i_sum) / msum, 1.0)
    return num / (np.sqrt(var) * t_norm)


def _fast_cached_ncc_256(
    pyr: MapAtlasPyramid,
    tpl_arr: np.ndarray,
    mask_u8: np.ndarray,
    *,
    is_bgr: bool,
    circular_outer: bool,
    use_grad: bool = False,
) -> np.ndarray | None:
    """Single-CCORR per channel coarse NCC on 256x256 atlas using cached local energy (~0.33 ms)."""
    sz = int(tpl_arr.shape[0])
    if sz >= 254 or sz < 16:
        return None
    m = mask_u8.astype(np.float32)
    msum = float(m.sum())
    if msum < 24.0:
        return None
    mode = "grad" if use_grad else ("bgr" if is_bgr else "gray")
    inv_stds, geom_area = pyr.get_inv_std_256(mode, sz, circular_outer)
    area_ratio = float(np.clip(msum / max(geom_area, 1.0), 0.25, 1.0))
    scale_corr = 1.0 / math.sqrt(area_ratio)

    if mode == "bgr":
        channels_im = pyr._bgr_256_f32
    elif mode == "grad":
        channels_im = (pyr.grad_256,)
    else:
        channels_im = (pyr.gray_256,)
    acc = None
    used = 0
    for ch, im in enumerate(channels_im):
        tp = tpl_arr[:, :, ch].astype(np.float32) if mode == "bgr" else tpl_arr.astype(np.float32)
        t_mean = float((tp * m).sum() / msum)
        t_zm = (tp - t_mean) * m
        t_norm = float(np.sqrt((t_zm * t_zm).sum()))
        if t_norm < 1e-4:
            continue
        num = cv2.matchTemplate(im, t_zm, cv2.TM_CCORR)
        ncc = (num * inv_stds[ch]) * (scale_corr / t_norm)
        acc = ncc if acc is None else (acc + ncc)
        used += 1
    if acc is None or used == 0:
        return None
    return acc / float(used)


def _subpixel_peak(ncc_map: np.ndarray, mx: int, my: int, tw: int, th: int) -> tuple[float, float]:
    h_n, w_n = ncc_map.shape
    dx = 0.0
    dy = 0.0
    if 0 < mx < w_n - 1:
        l_v, c_v, r_v = float(ncc_map[my, mx - 1]), float(ncc_map[my, mx]), float(ncc_map[my, mx + 1])
        denom = l_v - 2.0 * c_v + r_v
        if abs(denom) > 1e-9:
            dx = float(np.clip(0.5 * (l_v - r_v) / denom, -0.5, 0.5))
    if 0 < my < h_n - 1:
        u_v, c_v, d_v = float(ncc_map[my - 1, mx]), float(ncc_map[my, mx]), float(ncc_map[my + 1, mx])
        denom = u_v - 2.0 * c_v + d_v
        if abs(denom) > 1e-9:
            dy = float(np.clip(0.5 * (u_v - d_v) / denom, -0.5, 0.5))
    return mx + dx + (tw - 1) / 2.0, my + dy + (th - 1) / 2.0


def _top_k_peaks(ncc_map: np.ndarray, tw: int, th: int, *, k: int = 3, min_sep: int = 12) -> list[tuple[float, float, float]]:
    work = ncc_map.copy()
    peaks: list[tuple[float, float, float]] = []
    h_n, w_n = work.shape
    for _ in range(k):
        _, max_val, _, max_loc = cv2.minMaxLoc(work)
        if not math.isfinite(max_val) or max_val <= 0.0:
            break
        mx, my = int(max_loc[0]), int(max_loc[1])
        cx, cy = _subpixel_peak(ncc_map, mx, my, tw, th)
        peaks.append((float(max_val), cx, cy))
        y0 = max(0, my - min_sep)
        y1 = min(h_n, my + min_sep + 1)
        x0 = max(0, mx - min_sep)
        x1 = min(w_n, mx + min_sep + 1)
        work[y0:y1, x0:x1] = -1.0
    return peaks


def _score_view_cone(
    delta_gray: np.ndarray,
    px: float,
    py: float,
    *,
    heading_deg: float | None = None,
) -> float:
    """Score the player-only semi-transparent white forward view cone around an M-map arrow."""
    h, w = delta_gray.shape
    rad_steps = np.linspace(10.0, 26.0, 6)
    # 沿 12 个方向扇区采样差分亮度 玩家本人箭头的朝向前方存在显著白雾视锥
    if heading_deg is not None:
        # 指南针 0 度朝北即图像负 Y 轴 顺时针增加
        ang_c = math.radians(float(heading_deg) - 90.0)
        angles_test = [ang_c]
    else:
        angles_test = [k * (2.0 * math.pi / 12.0) for k in range(12)]

    sector_means: list[float] = []
    all_angles = [k * (2.0 * math.pi / 12.0) for k in range(12)]
    for base_a in all_angles:
        vals: list[float] = []
        for da in (-0.30, -0.15, 0.0, 0.15, 0.30):
            ca = math.cos(base_a + da)
            sa = math.sin(base_a + da)
            for rr in rad_steps:
                ix = int(round(px + rr * ca))
                iy = int(round(py + rr * sa))
                if 0 <= ix < w and 0 <= iy < h:
                    vals.append(float(delta_gray[iy, ix]))
        sector_means.append(float(np.mean(vals)) if vals else 0.0)

    med_bg = float(np.median(sector_means))
    if heading_deg is not None:
        ang_c = math.radians(float(heading_deg) - 90.0)
        vals_h: list[float] = []
        for da in (-0.35, -0.18, 0.0, 0.18, 0.35):
            ca = math.cos(ang_c + da)
            sa = math.sin(ang_c + da)
            for rr in rad_steps:
                ix = int(round(px + rr * ca))
                iy = int(round(py + rr * sa))
                if 0 <= ix < w and 0 <= iy < h:
                    vals_h.append(float(delta_gray[iy, ix]))
        return (float(np.mean(vals_h)) if vals_h else med_bg) - med_bg
    return float(max(sector_means) - med_bg)


def _detect_fullmap_arrows(
    map_bgr: np.ndarray,
    viewport_norm: tuple[float, float, float, float],
    pyr: MapAtlasPyramid,
    *,
    prior_xy: tuple[float, float] | None = None,
    nearby_minimap_96: np.ndarray | bytes | bytearray | memoryview | None = None,
    nearby_heading_deg: float | None = None,
    minimap_rotate: bool = False,
    map_calib: dict[str, Any] | None = None,
) -> tuple[tuple[float, float] | None, list[tuple[float, float]]]:
    """Extract local player and teammate [0, 1] coordinates via colorblind-proof atlas diff + disambiguation."""
    h, w = map_bgr.shape[:2]
    ax0, ay0, ax1, ay1 = viewport_norm
    view_span_x = ax1 - ax0
    view_span_y = ay1 - ay0
    if view_span_x <= 0.05 or view_span_y <= 0.05:
        return None, []

    # 用参考底图对应视口做三维 BGR 色差 兼容原色全部三色队标及所有色盲模式
    cx0 = int(round(np.clip(ax0, 0.0, 1.0) * 512.0))
    cy0 = int(round(np.clip(ay0, 0.0, 1.0) * 512.0))
    cx1 = max(cx0 + 4, int(round(np.clip(ax1, 0.0, 1.0) * 512.0)))
    cy1 = max(cy0 + 4, int(round(np.clip(ay1, 0.0, 1.0) * 512.0)))
    atlas_view = cv2.resize(pyr.bgr_512[cy0:cy1, cx0:cx1], (w, h), interpolation=cv2.INTER_LINEAR)
    diff_bgr = np.linalg.norm(map_bgr.astype(np.float32) - atlas_view.astype(np.float32), axis=2)
    delta_gray = (
        cv2.cvtColor(map_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        - cv2.cvtColor(atlas_view, cv2.COLOR_BGR2GRAY).astype(np.float32)
    )

    hsv = cv2.cvtColor(map_bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 高色差加高饱和高亮度筛选紧凑队标 排除深暗毒雾与红蓝大块图标
    fg_mask = (diff_bgr >= 68.0) & (ss >= 120) & (vv >= 135)
    # 屏蔽外边框四像素
    fg_mask[:4, :] = False
    fg_mask[-4:, :] = False
    fg_mask[:, :4] = False
    fg_mask[:, -4:] = False

    scale_area = (h * w) / (512.0 * 512.0)
    min_area = max(8.0, 11.0 * scale_area)
    max_area = max(120.0, 260.0 * scale_area)

    u8 = fg_mask.astype(np.uint8) * 255
    n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(u8, connectivity=8)
    cands: list[dict[str, Any]] = []
    for idx in range(1, n_lbl):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        bw = float(stats[idx, cv2.CC_STAT_WIDTH])
        bh = float(stats[idx, cv2.CC_STAT_HEIGHT])
        if not (min_area <= area <= max_area):
            continue
        aspect_r = max(bw, bh) / max(min(bw, bh), 1.0)
        fill_r = area / max(bw * bh, 1.0)
        if aspect_r > 2.8 or fill_r < 0.22 or max(bw, bh) > 36.0 * math.sqrt(scale_area):
            continue
        cx_px, cy_px = float(cents[idx, 0]), float(cents[idx, 1])
        nx = ax0 + (cx_px / float(w)) * view_span_x
        ny = ay0 + (cy_px / float(h)) * view_span_y
        if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
            continue
        xb = int(stats[idx, cv2.CC_STAT_LEFT])
        yb = int(stats[idx, cv2.CC_STAT_TOP])
        sub_h = hh[yb : yb + int(bh), xb : xb + int(bw)]
        sub_s = ss[yb : yb + int(bh), xb : xb + int(bw)]
        sub_v = vv[yb : yb + int(bh), xb : xb + int(bw)]
        sub_m = fg_mask[yb : yb + int(bh), xb : xb + int(bw)]
        med_h = float(np.median(sub_h[sub_m])) if sub_m.any() else 0.0
        peak_v = float(sub_v[sub_m].max()) if sub_m.any() else 0.0
        med_s = float(np.median(sub_s[sub_m])) if sub_m.any() else 0.0
        # 区分常见原色与色盲队标色相 排除深红毒区标志与紫红死亡箱干扰
        is_squad_hue = (10.0 <= med_h <= 115.0) or (med_s >= 140.0 and peak_v >= 185.0)
        if not is_squad_hue:
            continue
        cone_sc = _score_view_cone(delta_gray, cx_px, cy_px, heading_deg=nearby_heading_deg)
        cands.append(
            {
                "xy": (nx, ny),
                "px": (cx_px, cy_px),
                "area": area,
                "peak_v": peak_v,
                "med_h": med_h,
                "cone_sc": cone_sc,
                "mm_ncc": 0.0,
            }
        )

    # 优先使用紧邻局内 96x96 小地图做自中心交叉核验 小地图中心永远物理锁定玩家本人
    player_xy: tuple[float, float] | None = None
    if nearby_minimap_96 is not None:
        mm, is_bgr = _decode_minimap_keep_mode(nearby_minimap_96)
        if mm is not None and (not minimap_rotate or nearby_heading_deg is not None):
            if minimap_rotate and nearby_heading_deg is not None:
                mm = _derotate_any_96(mm, float(nearby_heading_deg))
            entry = resolve_map_calib(map_calib)
            tiers = list(entry.get("minimap_sz4k_tiers") or [664, 830])
            late_tiers = list(entry.get("minimap_late_ring_sz4k_tiers") or [384, 512])
            s2_cands = sorted({max(20, int(round(s / 16.0))) for s in (tiers[:2] + late_tiers[:1])})
            # 先在 256 视口范围内直接搜索小地图精确中心 即使本人箭头被信标或队友遮挡也能命中
            m96_nat = _build_terrain_mask(mm, mask_center_frac=0.14, border_frac=0.05, circular_outer=minimap_rotate)
            best_vp = (0.0, 0.0, 0.0, 52)
            vx0_2 = max(0, int(math.floor(ax0 * 256.0)) - 12)
            vy0_2 = max(0, int(math.floor(ay0 * 256.0)) - 12)
            vx1_2 = min(256, int(math.ceil(ax1 * 256.0)) + 12)
            vy1_2 = min(256, int(math.ceil(ay1 * 256.0)) + 12)
            for sz2 in s2_cands:
                mm_r, mr = _resize_with_native_mask(mm, m96_nat, sz2, sz2)
                ncc2 = _fast_cached_ncc_256(pyr, mm_r, mr, is_bgr=is_bgr, circular_outer=minimap_rotate)
                if ncc2 is None:
                    continue
                # 仅在当前 M 图视口对应中心坐标范围内取峰值
                half_s = (sz2 - 1) / 2.0
                rx0 = max(0, int(round(vx0_2 - half_s)))
                ry0 = max(0, int(round(vy0_2 - half_s)))
                rx1 = min(ncc2.shape[1], int(round(vx1_2 - half_s)) + 1)
                ry1 = min(ncc2.shape[0], int(round(vy1_2 - half_s)) + 1)
                if rx1 <= rx0 or ry1 <= ry0:
                    continue
                sub = ncc2[ry0:ry1, rx0:rx1]
                _, mv, _, ml = cv2.minMaxLoc(sub)
                if float(mv) > best_vp[0]:
                    lcx, lcy = _subpixel_peak(ncc2, rx0 + int(ml[0]), ry0 + int(ml[1]), sz2, sz2)
                    best_vp = (float(mv), lcx * 2.0, lcy * 2.0, sz2 * 2)
            if best_vp[0] >= 0.44:
                ncc_r, rnx, rny, _ = _refine_minimap_1024(
                    mm,
                    is_bgr,
                    pyr,
                    best_vp[1],
                    best_vp[2],
                    best_vp[3],
                    pad_1k=26,
                    sweep_scale=False,
                    circular_outer=minimap_rotate,
                )
                if ncc_r >= 0.45:
                    player_xy = (rnx, rny)

    if player_xy is None and cands:
        if prior_xy is not None:
            cands.sort(key=lambda c: math.hypot(c["xy"][0] - prior_xy[0], c["xy"][1] - prior_xy[1]))
            player_xy = cands[0]["xy"]
        else:
            # 无先验也无邻近小地图时 综合玩家专属白色视锥得分与亮度紧凑度选出本人
            cands.sort(key=lambda c: (c["cone_sc"] >= 3.5, round(c["cone_sc"], 1), c["peak_v"], c["area"]), reverse=True)
            player_xy = cands[0]["xy"]

    if player_xy is None:
        return None, []

    teammates: list[tuple[float, float]] = []
    for c in cands:
        if math.hypot(c["xy"][0] - player_xy[0], c["xy"][1] - player_xy[1]) < 0.004:
            continue
        teammates.append(c["xy"])
        if len(teammates) >= 2:
            break
    return player_xy, teammates


def _refine_circle_center_fixed_r(
    xs: np.ndarray,
    ys: np.ndarray,
    u_x: float,
    u_y: float,
    r_px: float,
    *,
    iters: int = 5,
    inlier_tol: float = 3.5,
) -> tuple[float, float, int]:
    """Refine circle center under fixed radius via Gauss-Newton on inlier edge pixels."""
    n_inl = 0
    for _ in range(iters):
        dists = np.hypot(xs - u_x, ys - u_y)
        inl = np.abs(dists - r_px) <= inlier_tol
        n_inl = int(inl.sum())
        if n_inl < 14:
            break
        dx = xs[inl] - u_x
        dy = ys[inl] - u_y
        di = np.maximum(dists[inl], 1e-6)
        J = np.column_stack([-dx / di, -dy / di])
        sol, _, _, _ = np.linalg.lstsq(J, -(di - r_px), rcond=None)
        step_x = float(np.clip(sol[0], -3.0, 3.0))
        step_y = float(np.clip(sol[1], -3.0, 3.0))
        u_x += step_x
        u_y += step_y
        if abs(step_x) < 0.05 and abs(step_y) < 0.05:
            break
    return u_x, u_y, n_inl


def _extract_fullmap_safe_zone(
    map_bgr: np.ndarray,
    viewport_norm: tuple[float, float, float, float],
    pyr: MapAtlasPyramid,
    *,
    map_calib: dict[str, Any] | None = None,
    ring_phase: int | None = None,
) -> dict[str, float] | None:
    """Detect the safe-zone circle on an M-map viewport with optional fixed-radius 2-DoF fit."""
    h, w = map_bgr.shape[:2]
    ax0, ay0, ax1, ay1 = viewport_norm
    view_span_x = ax1 - ax0
    view_span_y = ay1 - ay0
    if view_span_x <= 0.05 or view_span_y <= 0.05:
        return None

    work_sz = 256
    sc_w = work_sz / float(max(h, w))
    ww = max(64, int(round(w * sc_w)))
    wh = max(64, int(round(h * sc_w)))
    wbgr = cv2.resize(map_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
    wgray = cv2.cvtColor(wbgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    whsv = cv2.cvtColor(wbgr, cv2.COLOR_BGR2HSV)

    cx0 = int(round(np.clip(ax0, 0.0, 1.0) * 512.0))
    cy0 = int(round(np.clip(ay0, 0.0, 1.0) * 512.0))
    cx1 = max(cx0 + 4, int(round(np.clip(ax1, 0.0, 1.0) * 512.0)))
    cy1 = max(cy0 + 4, int(round(np.clip(ay1, 0.0, 1.0) * 512.0)))
    atlas_crop = cv2.resize(pyr.gray_512[cy0:cy1, cx0:cx1], (ww, wh), interpolation=cv2.INTER_AREA)

    delta = wgray - atlas_crop
    white_line = ((wgray >= 155) & (whsv[:, :, 1] <= 42)).astype(np.uint8)
    valid_px = np.ones((wh, ww), dtype=np.uint8)
    for ry in np.where(white_line.mean(axis=1) > 0.35)[0]:
        valid_px[max(0, ry - 3) : min(wh, ry + 4), :] = 0
    for cx in np.where(white_line.mean(axis=0) > 0.35)[0]:
        valid_px[:, max(0, cx - 3) : min(ww, cx + 4)] = 0

    delta_med = cv2.medianBlur(np.clip(delta + 128.0, 0, 255).astype(np.uint8), 7).astype(np.float32) - 128.0
    delta_smooth = cv2.GaussianBlur(delta_med, (5, 5), 1.2)

    gx = cv2.Sobel(delta_smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(delta_smooth, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    gmag[:6, :] = 0
    gmag[-6:, :] = 0
    gmag[:, :6] = 0
    gmag[:, -6:] = 0
    gmag[valid_px == 0] = 0

    # 同时保留低饱和明亮白圈细脊像素 兼顾等待期内外无亮暗阶跃的新白圈
    white_ridge = ((delta >= 26.0) & (wgray >= 145.0) & (whsv[:, :, 1] <= 55) & (valid_px > 0)).astype(np.uint8)
    white_ridge[:6, :] = 0
    white_ridge[-6:, :] = 0
    white_ridge[:, :6] = 0
    white_ridge[:, -6:] = 0

    pos_g = gmag[gmag > 0]
    thr = max(14.0, float(np.percentile(pos_g, 88)) if pos_g.size > 100 else 18.0)
    edge_mask = ((gmag >= thr) | (white_ridge > 0)).astype(np.uint8)
    ys_all, xs_all = np.nonzero(edge_mask)
    if len(xs_all) < 35:
        return None
    edge_lut = cv2.dilate(edge_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    ridge_lut = cv2.dilate(white_ridge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

    angles_sample = np.linspace(0.0, 2.0 * math.pi, 144, endpoint=False)
    cos_1d = np.cos(angles_sample)
    sin_1d = np.sin(angles_sample)

    def _verify_candidate(u_x: float, u_y: float, r_v: float) -> tuple[bool, float]:
        sx = np.rint(u_x + r_v * cos_1d).astype(np.int32)
        sy = np.rint(u_y + r_v * sin_1d).astype(np.int32)
        ib = (sx >= 6) & (sx < ww - 6) & (sy >= 6) & (sy < wh - 6)
        v_n = int(ib.sum())
        if v_n < 28:
            return False, 0.0
        c_v = float(edge_lut[sy[ib], sx[ib]].mean())
        if c_v < 0.42:
            return False, 0.0
        in_x = np.clip(np.rint(u_x + max(r_v - 7.0, 2.0) * cos_1d[ib]).astype(np.int32), 0, ww - 1)
        in_y = np.clip(np.rint(u_y + max(r_v - 7.0, 2.0) * sin_1d[ib]).astype(np.int32), 0, wh - 1)
        out_x = np.clip(np.rint(u_x + (r_v + 7.0) * cos_1d[ib]).astype(np.int32), 0, ww - 1)
        out_y = np.clip(np.rint(u_y + (r_v + 7.0) * sin_1d[ib]).astype(np.int32), 0, wh - 1)
        step_io = float(np.median(delta_smooth[in_y, in_x] - delta_smooth[out_y, out_x]))
        ridge_cov = float(ridge_lut[sy[ib], sx[ib]].mean())
        rad_gx = gx[sy[ib], sx[ib]]
        rad_gy = gy[sy[ib], sx[ib]]
        radial_ok = float(np.mean(-(rad_gx * cos_1d[ib] + rad_gy * sin_1d[ib]) > 6.0))
        is_disk = step_io >= 10.0 and radial_ok >= 0.42
        is_white_ring = ridge_cov >= 0.54 and step_io >= -3.0
        if not (is_disk or is_white_ring):
            return False, 0.0
        strength = min(max(step_io, 14.0 if is_white_ring else 0.0), 45.0)
        sc = c_v * (v_n ** 0.55) * strength * (1.15 if is_white_ring and is_disk else 1.0)
        return True, sc

    # 若外部明确给出当前圈次且标定表含精确半径 直接执行固定半径二维霍夫投票与高斯牛顿精修
    xs_f = xs_all.astype(np.float64)
    ys_f = ys_all.astype(np.float64)
    fixed_r_n = get_ring_radius_norm(map_calib, ring_phase) if map_calib is not None else None
    if fixed_r_n is not None and fixed_r_n > 0.0:
        r_px = (fixed_r_n / view_span_x) * ww
        if 12.0 <= r_px <= float(max(wh, ww)) * 1.25:
            pad = int(round(max(wh, ww) * 0.45))
            acc = np.zeros((wh + 2 * pad, ww + 2 * pad), dtype=np.float32)
            g_at = gmag[ys_all, xs_all]
            has_g = g_at >= thr
            if np.any(has_g):
                ux_g = gx[ys_all[has_g], xs_all[has_g]] / np.maximum(g_at[has_g], 1e-6)
                uy_g = gy[ys_all[has_g], xs_all[has_g]] / np.maximum(g_at[has_g], 1e-6)
                cx_v = np.rint(xs_all[has_g] + r_px * ux_g).astype(np.int32) + pad
                cy_v = np.rint(ys_all[has_g] + r_px * uy_g).astype(np.int32) + pad
                ok_v = (cx_v >= 0) & (cx_v < acc.shape[1]) & (cy_v >= 0) & (cy_v < acc.shape[0])
                np.add.at(acc, (cy_v[ok_v], cx_v[ok_v]), 1.0)
            wr_ys, wr_xs = np.nonzero(white_ridge)
            if len(wr_xs) >= 18:
                st_wr = max(1, len(wr_xs) // 240)
                wx_s, wy_s = wr_xs[::st_wr], wr_ys[::st_wr]
                vx_r = np.rint(wx_s[:, None] + r_px * cos_1d[None, ::3]).astype(np.int32) + pad
                vy_r = np.rint(wy_s[:, None] + r_px * sin_1d[None, ::3]).astype(np.int32) + pad
                ok_r = (vx_r >= 0) & (vx_r < acc.shape[1]) & (vy_r >= 0) & (vy_r < acc.shape[0])
                np.add.at(acc, (vy_r[ok_r], vx_r[ok_r]), 0.18)
            acc = cv2.GaussianBlur(acc, (7, 7), 1.5)
            _, _, _, ml = cv2.minMaxLoc(acc)
            ux_2, uy_2, _ = _refine_circle_center_fixed_r(xs_f, ys_f, float(ml[0] - pad), float(ml[1] - pad), r_px)
            ok_2, _ = _verify_candidate(ux_2, uy_2, r_px)
            if ok_2:
                cx_n = ax0 + (ux_2 / float(ww)) * view_span_x
                cy_n = ay0 + (uy_2 / float(wh)) * view_span_y
                if 0.0 <= cx_n <= 1.0 and 0.0 <= cy_n <= 1.0:
                    return {"cx": round(cx_n, 4), "cy": round(cy_n, 4), "r": round(fixed_r_n, 4)}

    xs, ys = xs_all, ys_all
    if len(xs) > 900:
        step = max(1, len(xs) // 900)
        xs = xs[::step]
        ys = ys[::step]
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)

    r_min_px = max(16.0, 0.018 / view_span_x * ww)
    r_max_px = min(float(max(wh, ww)) * 1.15, 0.38 / view_span_x * ww)
    if r_min_px >= r_max_px:
        return None

    # 向量化批量生成 1400 组三点外接圆候选 避免 Python 内循环开销
    rng = np.random.default_rng(2026)
    n_pts = len(pts)
    n_trials = 1400
    tri = rng.integers(0, n_pts, size=(n_trials, 3))
    p1 = pts[tri[:, 0]]
    p2 = pts[tri[:, 1]]
    p3 = pts[tri[:, 2]]
    d12 = np.hypot(p2[:, 0] - p1[:, 0], p2[:, 1] - p1[:, 1])
    d23 = np.hypot(p3[:, 0] - p2[:, 0], p3[:, 1] - p2[:, 1])
    denom = 2.0 * (p1[:, 0] * (p2[:, 1] - p3[:, 1]) + p2[:, 0] * (p3[:, 1] - p1[:, 1]) + p3[:, 0] * (p1[:, 1] - p2[:, 1]))
    ok_tri = (d12 >= r_min_px * 0.40) & (d23 >= r_min_px * 0.40) & (np.abs(denom) >= 1e-3)
    if not np.any(ok_tri):
        return None

    p1, p2, p3, denom = p1[ok_tri], p2[ok_tri], p3[ok_tri], denom[ok_tri]
    n1 = p1[:, 0] ** 2 + p1[:, 1] ** 2
    n2 = p2[:, 0] ** 2 + p2[:, 1] ** 2
    n3 = p3[:, 0] ** 2 + p3[:, 1] ** 2
    ux = (n1 * (p2[:, 1] - p3[:, 1]) + n2 * (p3[:, 1] - p1[:, 1]) + n3 * (p1[:, 1] - p2[:, 1])) / denom
    uy = (n1 * (p3[:, 0] - p2[:, 0]) + n2 * (p1[:, 0] - p3[:, 0]) + n3 * (p2[:, 0] - p1[:, 0])) / denom
    rad = np.hypot(p1[:, 0] - ux, p1[:, 1] - uy)
    ok_c = (
        (rad >= r_min_px)
        & (rad <= r_max_px)
        & (ux >= -ww * 0.45)
        & (ux <= ww * 1.45)
        & (uy >= -wh * 0.45)
        & (uy <= wh * 1.45)
    )
    if not np.any(ok_c):
        return None

    ux, uy, rad = ux[ok_c], uy[ok_c], rad[ok_c]
    cos_a = cos_1d[None, :]
    sin_a = sin_1d[None, :]
    sx = np.rint(ux[:, None] + rad[:, None] * cos_a).astype(np.int32)
    sy = np.rint(uy[:, None] + rad[:, None] * sin_a).astype(np.int32)
    inb = (sx >= 6) & (sx < ww - 6) & (sy >= 6) & (sy < wh - 6)
    vis_n = inb.sum(axis=1)
    sx_c = np.clip(sx, 0, ww - 1)
    sy_c = np.clip(sy, 0, wh - 1)
    hits = (edge_lut[sy_c, sx_c] & inb).sum(axis=1)
    cov = hits / np.maximum(vis_n, 1).astype(np.float64)
    cand_ids = np.where((vis_n >= 32) & (cov >= 0.42))[0]
    if cand_ids.size == 0:
        return None

    best_score = 0.0
    best_circle: tuple[float, float, float] | None = None
    for ci in cand_ids:
        u_x, u_y, r_v = float(ux[ci]), float(uy[ci]), float(rad[ci])
        ok_v, sc_v = _verify_candidate(u_x, u_y, r_v)
        if ok_v and sc_v > best_score:
            best_score = sc_v
            best_circle = (u_x, u_y, r_v)

    if best_circle is None:
        return None

    u_x, u_y, r_v = best_circle
    dists = np.hypot(pts[:, 0] - u_x, pts[:, 1] - u_y)
    inl = np.abs(dists - r_v) <= 3.0
    if int(inl.sum()) >= 20:
        ip = pts[inl]
        A = np.column_stack([2.0 * ip[:, 0], 2.0 * ip[:, 1], np.ones(len(ip))])
        b_vec = ip[:, 0] ** 2 + ip[:, 1] ** 2
        sol, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
        rx = float(sol[0])
        ry = float(sol[1])
        rr = float(math.sqrt(max(sol[2] + rx * rx + ry * ry, 1.0)))
        if r_min_px <= rr <= r_max_px and math.hypot(rx - u_x, ry - u_y) <= 8.0:
            u_x, u_y, r_v = rx, ry, rr

    cx_n = ax0 + (u_x / float(ww)) * view_span_x
    cy_n = ay0 + (u_y / float(wh)) * view_span_y
    r_n = (r_v / float(ww)) * view_span_x

    # 若检出半径落在标定表某已知精确圈半径误差百分之十内 自动吸附固定半径再跑二维圆心精修
    if map_calib is not None:
        known_r = get_known_ring_radii_norm(map_calib)
        if known_r:
            _, snap_r = min(known_r.items(), key=lambda kv: abs(kv[1] - r_n) / max(kv[1], 1e-6))
            if abs(snap_r - r_n) / max(snap_r, 1e-6) <= 0.10:
                r_px_snap = (snap_r / view_span_x) * ww
                sx_2, sy_2, _ = _refine_circle_center_fixed_r(xs_f, ys_f, u_x, u_y, r_px_snap)
                ok_s, _ = _verify_candidate(sx_2, sy_2, r_px_snap)
                if ok_s and math.hypot(sx_2 - u_x, sy_2 - u_y) <= 10.0:
                    cx_n = ax0 + (sx_2 / float(ww)) * view_span_x
                    cy_n = ay0 + (sy_2 / float(wh)) * view_span_y
                    r_n = snap_r

    if not (0.0 <= cx_n <= 1.0 and 0.0 <= cy_n <= 1.0 and 0.018 <= r_n <= 0.40):
        return None
    return {"cx": round(cx_n, 4), "cy": round(cy_n, 4), "r": round(r_n, 4)}


def extract_fullmap_anchor(
    fullmap_512: np.ndarray | bytes | bytearray | memoryview,
    t_sec: float,
    segment_id: int,
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid,
    map_calib: dict[str, Any] | None = None,
    *,
    prior_xy: tuple[float, float] | None = None,
    nearby_minimap_96: np.ndarray | bytes | bytearray | memoryview | None = None,
    nearby_heading_deg: float | None = None,
    minimap_rotate: bool = False,
    ring_phase: int | None = None,
    min_reg_ncc: float = 0.42,
) -> FullMapAnchor | None:
    """Register a 512x512 M-map snapshot onto the reference atlas and extract anchors."""
    img = _decode_bgr_input(fullmap_512)
    if img is None or img.shape[0] < 64 or img.shape[1] < 64:
        return None
    map_sq = _trim_footer_bar(img)
    mh, mw = map_sq.shape[:2]
    if mh < 64 or mw < 64:
        return None

    pyr = MapAtlasPyramid.from_image(map_atlas_bgr)
    aspect_hw = mh / float(mw)
    # 先在原始分辨率构建干净地形掩码 再随图降采样 杜绝白圈与十字准星混叠进缩略图
    native_m_mask = _build_terrain_mask(map_sq, mask_center_frac=0.0, border_frac=0.03)

    # 第一步未缩放 1 倍快路 超过九成玩家按 M 未滚轮放大 仅需不到 1 毫秒跳过全尺度扫图
    best_c = (0.0, 0, 0.0, 0.0)
    fast_unzoom = False
    for w2 in (256, 248):
        h2 = int(round(w2 * aspect_hw))
        if h2 < 32 or h2 > 256 or w2 > 256:
            continue
        r_sq, m_sq = _resize_with_native_mask(map_sq, native_m_mask, w2, h2)
        ncc_map = _masked_ncc_map(pyr.bgr_256, r_sq, m_sq)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best_c[0]:
            cx, cy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), w2, h2)
            best_c = (float(mv), w2, cx, cy)
    if best_c[0] >= 0.62:
        fast_unzoom = True
    else:
        # 玩家滚轮放大时 在 256 灰度底图极速扫全尺度 仅保留最优缩放档进入 512 彩色精化
        map_gray = cv2.cvtColor(map_sq, cv2.COLOR_BGR2GRAY)
        for w2 in range(64, 245, 12):
            h2 = int(round(w2 * aspect_hw))
            if h2 < 32 or h2 > 256:
                continue
            r_g, m_g = _resize_with_native_mask(map_gray, native_m_mask, w2, h2)
            ncc_map = _masked_ncc_map(pyr.gray_256, r_g, m_g)
            if ncc_map is None:
                continue
            _, mv, _, ml = cv2.minMaxLoc(ncc_map)
            if float(mv) > best_c[0]:
                cx, cy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), w2, h2)
                best_c = (float(mv), w2, cx, cy)

    if best_c[0] < min_reg_ncc * 0.78 or best_c[1] <= 0:
        return None

    # 第二步在 512 彩色底图局部窗口精化视口尺寸与中心位置
    w5_c = best_c[1] * 2
    cx5_est = best_c[2] * 2.0
    cy5_est = best_c[3] * 2.0
    best_5 = (0.0, w5_c, int(round(w5_c * aspect_hw)), cx5_est, cy5_est)
    pad_5 = 16 if fast_unzoom else 26
    w5_sweep = [min(512, w5_c - 8), min(512, w5_c)] if fast_unzoom else list(range(max(112, w5_c - 24), min(512, w5_c + 25), 8))
    if fast_unzoom and 512 not in w5_sweep:
        w5_sweep.append(512)

    for w5 in sorted(set(w5_sweep)):
        h5 = int(round(w5 * aspect_hw))
        if h5 < 60 or h5 > 512 or w5 < 60:
            continue
        x0 = max(0, int(round(cx5_est - w5 / 2.0 - pad_5)))
        y0 = max(0, int(round(cy5_est - h5 / 2.0 - pad_5)))
        x1 = min(512, int(round(cx5_est + w5 / 2.0 + pad_5)))
        y1 = min(512, int(round(cy5_est + h5 / 2.0 + pad_5)))
        roi = pyr.bgr_512[y0:y1, x0:x1]
        if roi.shape[0] < h5 or roi.shape[1] < w5:
            continue
        r_sq, m_sq = _resize_with_native_mask(map_sq, native_m_mask, w5, h5)
        ncc_map = _masked_ncc_map(roi, r_sq, m_sq)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best_5[0]:
            lcx, lcy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), w5, h5)
            best_5 = (float(mv), w5, h5, x0 + lcx, y0 + lcy)

    conf, w5_opt, h5_opt, cx5, cy5 = best_5
    if conf < min_reg_ncc:
        return None

    ax0 = (cx5 - w5_opt / 2.0) / 512.0
    ay0 = (cy5 - h5_opt / 2.0) / 512.0
    ax1 = (cx5 + w5_opt / 2.0) / 512.0
    ay1 = (cy5 + h5_opt / 2.0) / 512.0
    viewport = (ax0, ay0, ax1, ay1)
    zoomed = bool((ax1 - ax0) < 0.82)
    # 缩放视口匹配要求更高置信门槛 拦截开闭地图过渡帧假峰
    if zoomed and conf < max(min_reg_ncc, 0.52):
        return None

    player_xy, teammates_xy = _detect_fullmap_arrows(
        map_sq,
        viewport,
        pyr,
        prior_xy=prior_xy,
        nearby_minimap_96=nearby_minimap_96,
        nearby_heading_deg=nearby_heading_deg,
        minimap_rotate=minimap_rotate,
        map_calib=map_calib,
    )
    safe_zone = _extract_fullmap_safe_zone(
        map_sq,
        viewport,
        pyr,
        map_calib=map_calib,
        ring_phase=ring_phase,
    )

    return FullMapAnchor(
        t=float(t_sec),
        segment_id=int(segment_id),
        player_xy=player_xy,
        teammates_xy=teammates_xy,
        safe_zone=safe_zone,
        zoomed=zoomed,
        conf=round(float(conf), 4),
        viewport_norm=(round(ax0, 5), round(ay0, 5), round(ax1, 5), round(ay1, 5)),
    )


def _decode_minimap_keep_mode(
    frame: np.ndarray | bytes | bytearray | memoryview | None,
) -> tuple[np.ndarray | None, bool]:
    """Decode minimap frame preserving BGR when color is available or grayscale otherwise."""
    if frame is None:
        return None, False
    if isinstance(frame, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(frame, dtype=np.uint8)
        if buf.size == 0:
            return None, False
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            return None, False
    else:
        img = np.asarray(frame)
        if img.size == 0:
            return None, False
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    is_bgr = bool(img.ndim == 3 and img.shape[2] == 3)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.shape[0] != 96 or img.shape[1] != 96:
        img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
    return img, is_bgr


def _derotate_any_96(img_96: np.ndarray, heading_deg: float) -> np.ndarray:
    if img_96.ndim == 2:
        return derotate_minimap_96(img_96, heading_deg)
    c = (img_96.shape[1] - 1) / 2.0
    rot_mat = cv2.getRotationMatrix2D((c, c), -float(heading_deg), 1.0)
    return cv2.warpAffine(
        img_96,
        rot_mat,
        (img_96.shape[1], img_96.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _match_minimap_global_256(
    mm_96: np.ndarray,
    is_bgr: bool,
    pyr: MapAtlasPyramid,
    sz256_cands: Sequence[int],
    *,
    circular_outer: bool = False,
    top_k: int = 3,
    heading_deg: float | None = None,
    angle_offsets: Sequence[float] = (0.0,),
    use_grad: bool = False,
) -> list[tuple[float, float, float, int, float]]:
    """Fast 256x256 cached-energy global search returning top-k (ncc, cx512, cy512, sz512, best_hdg)."""
    all_cands: list[tuple[float, float, float, int, float]] = []
    for d_ang in angle_offsets:
        if heading_deg is not None:
            hdg_use = float((float(heading_deg) + float(d_ang)) % 360.0)
            work_mm = _derotate_any_96(mm_96, hdg_use)
        else:
            hdg_use = 0.0
            work_mm = mm_96

        # 梯度回退模式面对雪地反白不屏蔽高亮灰度 仅使用几何中心与边框掩码
        if use_grad:
            m_nat = _static_geom_mask(work_mm.shape[0], circular_outer=circular_outer)
        else:
            m_nat = _build_terrain_mask(work_mm, mask_center_frac=0.14, border_frac=0.05, circular_outer=circular_outer)
        src_mm = _to_sobel_mag_f32(work_mm) if use_grad else work_mm
        for sz2 in sz256_cands:
            if sz2 < 20 or sz2 > 110:
                continue
            mm_r, mask = _resize_with_native_mask(src_mm, m_nat, sz2, sz2)
            ncc_map = _fast_cached_ncc_256(
                pyr,
                mm_r,
                mask,
                is_bgr=is_bgr,
                circular_outer=circular_outer,
                use_grad=use_grad,
            )
            if ncc_map is None:
                continue
            for val, cx2, cy2 in _top_k_peaks(ncc_map, sz2, sz2, k=top_k, min_sep=11):
                all_cands.append((val, cx2 * 2.0, cy2 * 2.0, int(sz2 * 2), hdg_use))

    all_cands.sort(key=lambda r: -r[0])
    kept: list[tuple[float, float, float, int, float]] = []
    for cand in all_cands:
        if all(math.hypot(cand[1] - p[1], cand[2] - p[2]) >= 18.0 for p in kept):
            kept.append(cand)
            if len(kept) >= top_k:
                break
    return kept


def _refine_minimap_512(
    mm_96: np.ndarray,
    is_bgr: bool,
    pyr: MapAtlasPyramid,
    cx512: float,
    cy512: float,
    sz512_est: int,
    *,
    pad_512: int = 18,
    sweep_scale: bool = False,
    circular_outer: bool = False,
    use_grad: bool = False,
) -> tuple[float, float, float, float]:
    """Fast sub-pixel minimap refinement on 512x512 atlas (~0.52 ms gray / 1.57 ms BGR)."""
    atlas_ref = pyr.grad_512 if use_grad else (pyr.bgr_512 if is_bgr else pyr.gray_512)
    sz5_c = int(round(sz512_est))
    sz_list = [max(32, sz5_c - 4), sz5_c, min(160, sz5_c + 4)] if sweep_scale else [sz5_c]
    best = (0.0, cx512 / 512.0, cy512 / 512.0, float(sz5_c * 8))

    if use_grad:
        m_nat = _static_geom_mask(mm_96.shape[0], circular_outer=circular_outer)
    else:
        m_nat = _build_terrain_mask(mm_96, mask_center_frac=0.14, border_frac=0.05, circular_outer=circular_outer)
    src_mm = _to_sobel_mag_f32(mm_96) if use_grad else mm_96
    for sz5 in sz_list:
        x0 = max(0, int(round(cx512 - sz5 / 2.0 - pad_512)))
        y0 = max(0, int(round(cy512 - sz5 / 2.0 - pad_512)))
        x1 = min(512, int(round(cx512 + sz5 / 2.0 + pad_512)))
        y1 = min(512, int(round(cy512 + sz5 / 2.0 + pad_512)))
        roi = atlas_ref[y0:y1, x0:x1]
        if roi.shape[0] <= sz5 + 2 or roi.shape[1] <= sz5 + 2:
            continue
        mm_r, mask = _resize_with_native_mask(src_mm, m_nat, sz5, sz5)
        ncc_map = _masked_ncc_map(roi, mm_r, mask)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best[0]:
            lcx, lcy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), sz5, sz5)
            best = (float(mv), (x0 + lcx) / 512.0, (y0 + lcy) / 512.0, float(sz5 * 8))
    return best


def _refine_minimap_1024(
    mm_96: np.ndarray,
    is_bgr: bool,
    pyr: MapAtlasPyramid,
    cx512: float,
    cy512: float,
    sz512_est: int,
    *,
    pad_1k: int = 28,
    sweep_scale: bool = False,
    circular_outer: bool = False,
) -> tuple[float, float, float, float]:
    """Refine minimap match on 1024x1024 atlas returning (ncc, nx, ny, sz4k)."""
    atlas_ref = pyr.bgr_1024 if is_bgr else pyr.gray_1024
    sz1k_c = int(round(sz512_est * 2))
    cx1k_est = cx512 * 2.0
    cy1k_est = cy512 * 2.0
    sz_list = [max(56, sz1k_c - 6), sz1k_c, min(320, sz1k_c + 6)] if sweep_scale else [sz1k_c]
    best = (0.0, cx1k_est / 1024.0, cy1k_est / 1024.0, float(sz1k_c * 4))

    m_nat = _build_terrain_mask(mm_96, mask_center_frac=0.14, border_frac=0.05, circular_outer=circular_outer)
    for sz1k in sz_list:
        x0 = max(0, int(round(cx1k_est - sz1k / 2.0 - pad_1k)))
        y0 = max(0, int(round(cy1k_est - sz1k / 2.0 - pad_1k)))
        x1 = min(1024, int(round(cx1k_est + sz1k / 2.0 + pad_1k)))
        y1 = min(1024, int(round(cy1k_est + sz1k / 2.0 + pad_1k)))
        roi = atlas_ref[y0:y1, x0:x1]
        if roi.shape[0] <= sz1k + 2 or roi.shape[1] <= sz1k + 2:
            continue
        mm_r, mask = _resize_with_native_mask(mm_96, m_nat, sz1k, sz1k)
        ncc_map = _masked_ncc_map(roi, mm_r, mask)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best[0]:
            lcx, lcy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), sz1k, sz1k)
            best = (float(mv), (x0 + lcx) / 1024.0, (y0 + lcy) / 1024.0, float(sz1k * 4))
    return best


def _build_lost_time_prefix(vo_steps: Sequence[VoStep]) -> np.ndarray:
    """Compute prefix sum of non-locked VO time so anchor chaining tolerates lost-VO gaps accurately."""
    n = len(vo_steps)
    pref = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        st = vo_steps[i]
        dt = max(0.0, float(st.dt)) if st.segment_id == vo_steps[i - 1].segment_id else 0.0
        if st.state == "lost":
            pref[i] = pref[i - 1] + dt
        elif st.state == "estimated":
            pref[i] = pref[i - 1] + 0.45 * dt
        else:
            pref[i] = pref[i - 1]
    return pref


def _prune_outlier_anchors(
    anchors: Sequence[MapAnchor],
    vo_steps: Sequence[VoStep],
    fallback_norm_per_px96: float,
    lost_time_pref: np.ndarray | None = None,
) -> list[MapAnchor]:
    """Keep the highest-weight temporally consistent anchor chain supporting late-ring scale and lost-VO gaps."""
    if len(anchors) <= 2:
        return list(anchors)
    ordered = sorted(anchors, key=lambda a: a.t)
    m = len(ordered)
    pref = lost_time_pref if lost_time_pref is not None else _build_lost_time_prefix(vo_steps)
    # 仅高置信大地图锚点享有优先权重 低置信大地图帧按普通锚点参与一致度裁剪
    dp = [a.conf + (0.45 if (a.source == "fullmap_m" and a.conf >= 0.65) else 0.0) for a in ordered]
    parent = [-1] * m

    for j in range(m):
        aj = ordered[j]
        sj = (aj.sz4k / 96.0 / 4096.0) if (aj.sz4k is not None and aj.sz4k > 200.0) else fallback_norm_per_px96
        w_j = aj.conf + (0.45 if (aj.source == "fullmap_m" and aj.conf >= 0.65) else 0.0)
        for i in range(j):
            ai = ordered[i]
            dt = max(aj.t - ai.t, 0.5)
            d_map = math.hypot(aj.xy[0] - ai.xy[0], aj.xy[1] - ai.xy[1])
            # 最高允许归一化速度约每秒 41 米 拦截跨区瞬移假峰
            if d_map > 0.018 * dt + 0.018:
                continue
            if ai.frame_idx is not None and aj.frame_idx is not None:
                si = (ai.sz4k / 96.0 / 4096.0) if (ai.sz4k is not None and ai.sz4k > 200.0) else fallback_norm_per_px96
                va = vo_steps[ai.frame_idx]
                vb = vo_steps[aj.frame_idx]
                dvx = vb.cum_x_px - va.cum_x_px
                dvy = vb.cum_y_px - va.cum_y_px
                s_mid = 0.5 * (si + sj)
                s_half_span = 0.5 * abs(si - sj)
                dvo_x = dvx * s_mid
                dvo_y = dvy * s_mid
                dvo_mag = math.hypot(dvx, dvy) * s_mid
                scale_unc = math.hypot(dvx, dvy) * s_half_span
                dt_lost = max(0.0, float(pref[aj.frame_idx] - pref[ai.frame_idx]))
                err = math.hypot((aj.xy[0] - ai.xy[0]) - dvo_x, (aj.xy[1] - ai.xy[1]) - dvo_y)
                # 失锁时间放宽不确定度并封顶防止跨区弱峰混入 长失锁桥接要求更高置信度
                tol = min(0.14, max(0.028, 0.36 * dvo_mag + scale_unc + 0.0038 * dt_lost + 0.00014 * dt))
                if err > tol:
                    continue
                if err > 0.055 and min(ai.conf, aj.conf) < 0.50:
                    continue
            cand = dp[i] + w_j
            if cand > dp[j]:
                dp[j] = cand
                parent[j] = i

    end_idx = int(np.argmax(dp))
    chain: list[MapAnchor] = []
    cur = end_idx
    while cur >= 0:
        chain.append(ordered[cur])
        cur = parent[cur]
    chain.reverse()
    return chain


def _smooth_anchor_scales(anchors: Sequence[MapAnchor]) -> list[MapAnchor]:
    """Apply 3-point median and monotonic non-increasing clamp to per-segment sz4k estimates."""
    if len(anchors) < 3:
        return list(anchors)
    ordered = sorted(anchors, key=lambda a: a.t)
    sz_raw = [a.sz4k for a in ordered]
    valid_vals = [float(s) for s in sz_raw if s is not None and s > 200.0]
    if len(valid_vals) < 3:
        return ordered
    filled = [float(s) if (s is not None and s > 200.0) else float(np.median(valid_vals)) for s in sz_raw]
    # 三点中值滤波加单调非增约束 贴合游戏前期固定视野后期缩圈放大的真实规律
    med = [
        float(np.median(filled[max(0, k - 1) : min(len(filled), k + 2)]))
        for k in range(len(filled))
    ]
    mono = list(med)
    for k in range(1, len(mono)):
        if mono[k] > mono[k - 1] + 24.0:
            mono[k] = mono[k - 1]
    out: list[MapAnchor] = []
    for a, sv in zip(ordered, mono):
        out.append(
            MapAnchor(
                t=a.t,
                segment_id=a.segment_id,
                xy=a.xy,
                conf=a.conf,
                source=a.source,
                frame_idx=a.frame_idx,
                sz4k=round(sv, 1) if a.sz4k is not None else round(sv, 1),
                safe_zone=a.safe_zone,
            )
        )
    return out


def register_vo_mosaic_to_map(
    frames_96: Sequence[np.ndarray | bytes | bytearray | memoryview | None],
    vo_steps: Sequence[VoStep],
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid,
    map_calib: dict[str, Any] | None = None,
    *,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    seed_anchors: Sequence[MapAnchor | FullMapAnchor] | None = None,
    max_anchors: int = 16,
    local_refine_interval_sec: float = 35.0,
) -> list[MapAnchor]:
    """Cold-start global map localization from 96x96 minimap keyframes + VO displacement consensus.

    Works with zero M-map presses or seeded by partial M-map anchors on both
    96x96 grayscale and BGR frame buffers, handling fixed-north or heading-up
    rotating minimaps and late-ring auto-zoom in ~0.2-0.8s per match.
    """
    n = min(len(frames_96), len(vo_steps))
    if n == 0:
        return []
    pyr = MapAtlasPyramid.from_image(map_atlas_bgr)
    entry = resolve_map_calib(map_calib)

    # 未显式传入旋转标记时 自动继承 minimap_vo 已判别的真实旋转状态
    if minimap_rotate is None:
        inferred_rot = next((s.minimap_rotate for s in vo_steps[:n] if s.minimap_rotate is not None), False)
        use_rot = bool(inferred_rot)
    else:
        use_rot = bool(minimap_rotate)

    # 融合外部传入朝向与 VO 内部刚体光流连续递推朝向 消除亮天空漏读断档
    eff_headings: list[float | None] = []
    for i in range(n):
        h_ext = headings_deg[i] if (headings_deg is not None and i < len(headings_deg)) else None
        h_vo = vo_steps[i].heading_deg
        eff_headings.append(float(h_ext) if h_ext is not None else (float(h_vo) if h_vo is not None else None))

    tiers_4k = list(entry.get("minimap_sz4k_tiers") or [664, 830])
    late_tiers_4k = list(entry.get("minimap_late_ring_sz4k_tiers") or [384, 512])
    primary_sz256 = sorted({max(20, int(round(s / 16.0))) for s in tiers_4k[:2]})
    all_sz256 = sorted({max(20, int(round(s / 16.0))) for s in (tiers_4k + late_tiers_4k)})
    default_sz4k = float(tiers_4k[1] if len(tiers_4k) >= 2 else tiers_4k[0])

    # 规范化外部传入的 M 图硬种子锚点
    seeds_by_seg: dict[int, list[MapAnchor]] = {}
    if seed_anchors:
        for sa in _normalize_anchor_list(seed_anchors, vo_steps):
            if sa.frame_idx is not None:
                seeds_by_seg.setdefault(sa.segment_id, []).append(sa)

    by_seg: dict[int, list[int]] = {}
    for i in range(n):
        by_seg.setdefault(int(vo_steps[i].segment_id), []).append(i)

    lost_pref = _build_lost_time_prefix(vo_steps[:n])
    final_anchors: list[MapAnchor] = []
    rot_angles_global = (-5.0, 0.0, 5.0) if use_rot else (0.0,)

    for seg_id, idxs in by_seg.items():
        if not idxs:
            continue
        valid_idxs = [
            i
            for i in idxs
            if frames_96[i] is not None
            and vo_steps[i].state in ("locked", "init")
            and (not use_rot or eff_headings[i] is not None)
        ]
        if not valid_idxs:
            valid_idxs = [i for i in idxs if frames_96[i] is not None and (not use_rot or eff_headings[i] is not None)]
        if not valid_idxs:
            continue

        # 旋转模式提高全局关键帧采样密度并优选低角速度平稳帧 混合帧流中优先挑选彩色关键帧
        target_k = max(int(max_anchors), 24) if use_rot else int(max_anchors)
        bgr_valid = [i for i in valid_idxs if _is_color_frame_fast(frames_96[i])]
        has_mixed_bgr = 0 < len(bgr_valid) < len(valid_idxs)
        base_pool = bgr_valid if (has_mixed_bgr and len(bgr_valid) >= max(4, target_k // 2)) else valid_idxs
        if use_rot and len(base_pool) > target_k:
            steady_idxs = [
                i
                for i in base_pool
                if i > idxs[0]
                and eff_headings[i] is not None
                and eff_headings[i - 1] is not None
                and abs(circular_diff_deg(eff_headings[i], eff_headings[i - 1])) <= 6.0
            ]
            kf_pool = steady_idxs if len(steady_idxs) >= max(4, target_k // 2) else base_pool
        else:
            kf_pool = base_pool

        k_global = min(max(4, target_k), len(kf_pool))
        pick_pos = np.linspace(0, len(kf_pool) - 1, k_global, dtype=int)
        kf_idxs = sorted({kf_pool[int(p)] for p in pick_pos})

        # 第一阶段在 256 缓存能量金字塔上极速全局粗搜 仅在后半段允许切入后期小视野档并施加小模板惩罚
        kf_cands: list[tuple[int, np.ndarray, bool, list[tuple[float, float, float, int, float]]]] = []
        seg_t0 = float(vo_steps[idxs[0]].t)
        seg_t1 = float(vo_steps[idxs[-1]].t)
        seg_span_t = max(seg_t1 - seg_t0, 1.0)
        for idx in kf_idxs:
            mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
            if mm is None:
                continue
            hdg_i = eff_headings[idx] if use_rot else None
            if use_rot and hdg_i is None:
                continue
            cands = _match_minimap_global_256(
                mm,
                is_bgr,
                pyr,
                primary_sz256,
                circular_outer=use_rot,
                top_k=3,
                heading_deg=hdg_i,
                angle_offsets=rot_angles_global,
            )
            t_rel = (float(vo_steps[idx].t) - seg_t0) / seg_span_t
            allow_late = t_rel >= 0.48 or seg_span_t < 180.0
            if allow_late and (not cands or cands[0][0] < 0.46):
                late_cands = _match_minimap_global_256(
                    mm,
                    is_bgr,
                    pyr,
                    all_sz256,
                    circular_outer=use_rot,
                    top_k=3,
                    heading_deg=hdg_i,
                    angle_offsets=rot_angles_global,
                )
                if late_cands and late_cands[0][0] >= 0.56 and (not cands or late_cands[0][0] > cands[0][0] + 0.11):
                    cands = late_cands
            if cands and cands[0][0] >= 0.34:
                kf_cands.append((idx, mm, is_bgr, cands))

        accepted_global: dict[int, MapAnchor] = {}
        # 先注入本段外部 M 键硬锚点作为初始种子
        for sa in seeds_by_seg.get(seg_id, []):
            if sa.frame_idx is not None:
                accepted_global[int(sa.frame_idx)] = sa

        if kf_cands:
            # 用网格维特比动态规划串接全局关键帧链 允许长局里程计缓慢累积漂移并剔除跨区单点假峰
            nodes: list[tuple[int, tuple[float, float, float, int, float], np.ndarray, bool]] = []
            for idx, mm, is_bgr, clist in kf_cands:
                for cand in clist:
                    if cand[0] >= 0.38:
                        nodes.append((idx, cand, mm, is_bgr))

            best_chain: list[tuple[int, tuple[float, float, float, int, float], np.ndarray, bool]] = []
            if nodes:
                m_nodes = len(nodes)
                dp_sc = [nd[1][0] for nd in nodes]
                dp_par = [-1] * m_nodes
                for j in range(m_nodes):
                    ij, cb, _, _ = nodes[j]
                    vb = vo_steps[ij]
                    for i in range(j):
                        ii, ca, _, _ = nodes[i]
                        if ii >= ij:
                            continue
                        va = vo_steps[ii]
                        dt_ij = vb.t - va.t
                        # 仅允许合理跨度相邻关键帧直连 避免跨数百秒单边强连进远区假峰
                        if dt_ij <= 0.5 or dt_ij > 260.0:
                            continue
                        # 允许同档或后期缩圈放大即视野缩小 不允许中途视野突然变大
                        if cb[3] > ca[3] + 12:
                            continue
                        d_map512 = math.hypot(cb[1] - ca[1], cb[2] - ca[2])
                        if d_map512 > 9.5 * dt_ij + 14.0:
                            continue
                        s_mid = 0.5 * (ca[3] + cb[3]) / 96.0
                        s_half = 0.5 * abs(ca[3] - cb[3]) / 96.0
                        dvx = vb.cum_x_px - va.cum_x_px
                        dvy = vb.cum_y_px - va.cum_y_px
                        dvo_mag = math.hypot(dvx, dvy) * s_mid
                        scale_unc = math.hypot(dvx, dvy) * s_half
                        dt_lost = max(0.0, float(lost_pref[ij] - lost_pref[ii]))
                        err = math.hypot((cb[1] - ca[1]) - dvx * s_mid, (cb[2] - ca[2]) - dvy * s_mid)
                        tol = min(72.0, max(16.0, 0.34 * dvo_mag + scale_unc + 1.8 * dt_lost + 0.04 * dt_ij))
                        if err > tol:
                            continue
                        if err > 28.0 and min(ca[0], cb[0]) < 0.50:
                            continue
                        edge_gain = cb[0] * (1.0 - 0.30 * (err / tol))
                        cand_sc = dp_sc[i] + edge_gain
                        if cand_sc > dp_sc[j]:
                            dp_sc[j] = cand_sc
                            dp_par[j] = i

                end_n = int(np.argmax(dp_sc))
                cur_n = end_n
                while cur_n >= 0:
                    best_chain.append(nodes[cur_n])
                    cur_n = dp_par[cur_n]
                best_chain.reverse()

            if len(best_chain) >= 2:
                for idx, cand, mm, is_bgr in sorted(best_chain, key=lambda r: r[0]):
                    if idx in accepted_global and accepted_global[idx].source == "fullmap_m":
                        continue
                    mm_ref = _derotate_any_96(mm, cand[4]) if use_rot else mm
                    conf, nx, ny, sz4k = _refine_minimap_512(
                        mm_ref,
                        is_bgr,
                        pyr,
                        cand[1],
                        cand[2],
                        cand[3],
                        pad_512=18,
                        sweep_scale=True,
                        circular_outer=use_rot,
                    )
                    if conf >= 0.40:
                        accepted_global[idx] = MapAnchor(
                            t=float(vo_steps[idx].t),
                            segment_id=seg_id,
                            xy=(round(nx, 5), round(ny, 5)),
                            conf=round(conf, 4),
                            source="minimap_global",
                            frame_idx=idx,
                            sz4k=round(sz4k, 1),
                        )
            elif not accepted_global:
                best_single = max(kf_cands, key=lambda r: r[3][0][0])
                idx, mm, is_bgr, clist = best_single
                margin = clist[0][0] - (clist[1][0] if len(clist) > 1 else 0.0)
                if clist[0][0] >= 0.66 and margin >= 0.08:
                    mm_ref = _derotate_any_96(mm, clist[0][4]) if use_rot else mm
                    conf, nx, ny, sz4k = _refine_minimap_512(
                        mm_ref,
                        is_bgr,
                        pyr,
                        clist[0][1],
                        clist[0][2],
                        clist[0][3],
                        pad_512=18,
                        sweep_scale=True,
                        circular_outer=use_rot,
                    )
                    if conf >= 0.62:
                        accepted_global[idx] = MapAnchor(
                            t=float(vo_steps[idx].t),
                            segment_id=seg_id,
                            xy=(round(nx, 5), round(ny, 5)),
                            conf=round(conf, 4),
                            source="minimap_global",
                            frame_idx=idx,
                            sz4k=round(sz4k, 1),
                        )

        if not accepted_global or (
            len(accepted_global) < 3
            and float(np.mean([a.conf for a in accepted_global.values()])) < 0.44
        ):
            # 遇冬季雪地或夜间变体底图缺失导致原始亮度链失锁时 自动回退至梯度幅值几何匹配
            grad_cands: list[tuple[int, np.ndarray, bool, list[tuple[float, float, float, int, float]]]] = []
            for idx in kf_idxs:
                mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
                if mm is None:
                    continue
                hdg_i = eff_headings[idx] if use_rot else None
                if use_rot and hdg_i is None:
                    continue
                gc = _match_minimap_global_256(
                    mm,
                    False,
                    pyr,
                    primary_sz256,
                    circular_outer=use_rot,
                    top_k=3,
                    heading_deg=hdg_i,
                    angle_offsets=rot_angles_global,
                    use_grad=True,
                )
                if gc and gc[0][0] >= 0.30:
                    grad_cands.append((idx, mm, False, gc))
            if grad_cands:
                g_nodes: list[tuple[int, tuple[float, float, float, int, float], np.ndarray]] = []
                for idx, mm, _, clist in grad_cands:
                    for cand in clist:
                        if cand[0] >= 0.30:
                            g_nodes.append((idx, cand, mm))
                if g_nodes:
                    gm = len(g_nodes)
                    g_dp = [nd[1][0] for nd in g_nodes]
                    g_par = [-1] * gm
                    for j in range(gm):
                        ij, cb, _ = g_nodes[j]
                        vb = vo_steps[ij]
                        for i in range(j):
                            ii, ca, _ = g_nodes[i]
                            if ii >= ij:
                                continue
                            va = vo_steps[ii]
                            dt_ij = vb.t - va.t
                            if dt_ij <= 0.5 or dt_ij > 260.0 or cb[3] > ca[3] + 12:
                                continue
                            s_mid = 0.5 * (ca[3] + cb[3]) / 96.0
                            dvx = vb.cum_x_px - va.cum_x_px
                            dvy = vb.cum_y_px - va.cum_y_px
                            dvo_mag = math.hypot(dvx, dvy) * s_mid
                            dt_lost = max(0.0, float(lost_pref[ij] - lost_pref[ii]))
                            err = math.hypot((cb[1] - ca[1]) - dvx * s_mid, (cb[2] - ca[2]) - dvy * s_mid)
                            tol = min(72.0, max(16.0, 0.34 * dvo_mag + 1.8 * dt_lost + 0.04 * dt_ij))
                            if err > tol:
                                continue
                            cand_sc = g_dp[i] + cb[0] * (1.0 - 0.30 * (err / tol))
                            if cand_sc > g_dp[j]:
                                g_dp[j] = cand_sc
                                g_par[j] = i
                    g_chain: list[tuple[int, tuple[float, float, float, int, float], np.ndarray]] = []
                    cur_g = int(np.argmax(g_dp))
                    while cur_g >= 0:
                        g_chain.append(g_nodes[cur_g])
                        cur_g = g_par[cur_g]
                    g_chain.reverse()
                    if len(g_chain) >= max(2, len(accepted_global) + 1):
                        for idx, cand, mm in sorted(g_chain, key=lambda r: r[0]):
                            if idx in accepted_global and accepted_global[idx].source == "fullmap_m":
                                continue
                            mm_ref = _derotate_any_96(mm, cand[4]) if use_rot else mm
                            conf, nx, ny, sz4k = _refine_minimap_512(
                                mm_ref,
                                False,
                                pyr,
                                cand[1],
                                cand[2],
                                cand[3],
                                pad_512=18,
                                sweep_scale=True,
                                circular_outer=use_rot,
                                use_grad=True,
                            )
                            if conf >= 0.34:
                                accepted_global[idx] = MapAnchor(
                                    t=float(vo_steps[idx].t),
                                    segment_id=seg_id,
                                    xy=(round(nx, 5), round(ny, 5)),
                                    conf=round(conf, 4),
                                    source="minimap_grad",
                                    frame_idx=idx,
                                    sz4k=round(sz4k, 1),
                                )

        if not accepted_global:
            continue

        sz_list = [a.sz4k for a in accepted_global.values() if a.sz4k is not None and a.sz4k > 200.0]
        med_sz4k = float(np.median(sz_list)) if sz_list else default_sz4k
        norm_per_px96 = (med_sz4k / 96.0) / 4096.0
        pruned_glob = _prune_outlier_anchors(list(accepted_global.values()), vo_steps, norm_per_px96, lost_time_pref=lost_pref)
        accepted_global = {int(a.frame_idx): a for a in pruned_glob if a.frame_idx is not None}
        if not accepted_global or (
            len(accepted_global) < 3
            and float(np.mean([a.conf for a in accepted_global.values()])) < 0.44
        ):
            # 遇冬季雪地或夜间变体底图缺失导致原始亮度链失锁时 自动回退至梯度幅值几何匹配
            grad_cands: list[tuple[int, np.ndarray, bool, list[tuple[float, float, float, int, float]]]] = []
            for idx in kf_idxs:
                mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
                if mm is None:
                    continue
                hdg_i = eff_headings[idx] if use_rot else None
                if use_rot and hdg_i is None:
                    continue
                gc = _match_minimap_global_256(
                    mm,
                    False,
                    pyr,
                    primary_sz256,
                    circular_outer=use_rot,
                    top_k=3,
                    heading_deg=hdg_i,
                    angle_offsets=rot_angles_global,
                    use_grad=True,
                )
                if gc and gc[0][0] >= 0.30:
                    grad_cands.append((idx, mm, False, gc))
            if grad_cands:
                g_nodes: list[tuple[int, tuple[float, float, float, int, float], np.ndarray]] = []
                for idx, mm, _, clist in grad_cands:
                    for cand in clist:
                        if cand[0] >= 0.30:
                            g_nodes.append((idx, cand, mm))
                if g_nodes:
                    gm = len(g_nodes)
                    g_dp = [nd[1][0] for nd in g_nodes]
                    g_par = [-1] * gm
                    for j in range(gm):
                        ij, cb, _ = g_nodes[j]
                        vb = vo_steps[ij]
                        for i in range(j):
                            ii, ca, _ = g_nodes[i]
                            if ii >= ij:
                                continue
                            va = vo_steps[ii]
                            dt_ij = vb.t - va.t
                            if dt_ij <= 0.5 or dt_ij > 260.0 or cb[3] > ca[3] + 12:
                                continue
                            s_mid = 0.5 * (ca[3] + cb[3]) / 96.0
                            dvx = vb.cum_x_px - va.cum_x_px
                            dvy = vb.cum_y_px - va.cum_y_px
                            dvo_mag = math.hypot(dvx, dvy) * s_mid
                            dt_lost = max(0.0, float(lost_pref[ij] - lost_pref[ii]))
                            err = math.hypot((cb[1] - ca[1]) - dvx * s_mid, (cb[2] - ca[2]) - dvy * s_mid)
                            tol = min(72.0, max(16.0, 0.34 * dvo_mag + 1.8 * dt_lost + 0.04 * dt_ij))
                            if err > tol:
                                continue
                            cand_sc = g_dp[i] + cb[0] * (1.0 - 0.30 * (err / tol))
                            if cand_sc > g_dp[j]:
                                g_dp[j] = cand_sc
                                g_par[j] = i
                    g_chain: list[tuple[int, tuple[float, float, float, int, float], np.ndarray]] = []
                    cur_g = int(np.argmax(g_dp))
                    while cur_g >= 0:
                        g_chain.append(g_nodes[cur_g])
                        cur_g = g_par[cur_g]
                    g_chain.reverse()
                    if len(g_chain) >= max(2, len(accepted_global) + 1):
                        for idx, cand, mm in sorted(g_chain, key=lambda r: r[0]):
                            if idx in accepted_global and accepted_global[idx].source == "fullmap_m":
                                continue
                            mm_ref = _derotate_any_96(mm, cand[4]) if use_rot else mm
                            conf, nx, ny, sz4k = _refine_minimap_512(
                                mm_ref,
                                False,
                                pyr,
                                cand[1],
                                cand[2],
                                cand[3],
                                pad_512=18,
                                sweep_scale=True,
                                circular_outer=use_rot,
                                use_grad=True,
                            )
                            if conf >= 0.34:
                                accepted_global[idx] = MapAnchor(
                                    t=float(vo_steps[idx].t),
                                    segment_id=seg_id,
                                    xy=(round(nx, 5), round(ny, 5)),
                                    conf=round(conf, 4),
                                    source="minimap_grad",
                                    frame_idx=idx,
                                    sz4k=round(sz4k, 1),
                                )

        if not accepted_global:
            continue

        # 第二阶段 512 亚像素双向递推局部加密 含失败冷却节流 旋转模式加密步长抑制漂移
        seg_anchors = dict(accepted_global)
        eff_interval = min(local_refine_interval_sec, 20.0) if use_rot else local_refine_interval_sec
        if eff_interval > 0 and len(idxs) >= 10:
            sz_list = [a.sz4k for a in accepted_global.values() if a.sz4k is not None and a.sz4k > 200.0]
            med_sz4k = float(np.median(sz_list)) if sz_list else default_sz4k
            base_s5 = max(32, int(round(med_sz4k / 8.0)))
            late_s5_list = sorted({max(32, int(round(s / 8.0))) for s in late_tiers_4k})

            def _try_local_anchor(idx_c: int, ref_a: MapAnchor) -> MapAnchor | None:
                t_c = float(vo_steps[idx_c].t)
                ref_idx = ref_a.frame_idx if ref_a.frame_idx is not None else idx_c
                ref_sz = ref_a.sz4k if (ref_a.sz4k is not None and ref_a.sz4k > 200.0) else med_sz4k
                px4k_per_px96 = ref_sz / 96.0
                d_nx = (vo_steps[idx_c].cum_x_px - vo_steps[ref_idx].cum_x_px) * (px4k_per_px96 / 4096.0)
                d_ny = (vo_steps[idx_c].cum_y_px - vo_steps[ref_idx].cum_y_px) * (px4k_per_px96 / 4096.0)
                pred_nx = float(np.clip(ref_a.xy[0] + d_nx, 0.04, 0.96))
                pred_ny = float(np.clip(ref_a.xy[1] + d_ny, 0.04, 0.96))

                mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx_c])
                if mm is None:
                    return None
                hdg_c = eff_headings[idx_c] if use_rot else None
                if use_rot and hdg_c is None:
                    return None

                ref_s5 = max(32, int(round(ref_sz / 8.0)))
                ang_offsets = (0.0, -5.0, 5.0) if use_rot else (0.0,)
                best_loc = (0.0, pred_nx, pred_ny, ref_sz)
                pad_loc = 20 if use_rot else 16
                for d_ang in ang_offsets:
                    mm_use = _derotate_any_96(mm, float((hdg_c + d_ang) % 360.0)) if (use_rot and hdg_c is not None) else mm
                    cand = _refine_minimap_512(
                        mm_use,
                        is_bgr,
                        pyr,
                        pred_nx * 512.0,
                        pred_ny * 512.0,
                        ref_s5,
                        pad_512=pad_loc,
                        sweep_scale=False,
                        circular_outer=use_rot,
                    )
                    if cand[0] > best_loc[0]:
                        best_loc = cand
                    if best_loc[0] >= 0.58:
                        break

                if best_loc[0] < 0.52:
                    mm_0 = _derotate_any_96(mm, float(hdg_c)) if (use_rot and hdg_c is not None) else mm
                    t_rel_c = (t_c - seg_t0) / seg_span_t
                    cand_s5_list = [base_s5]
                    if t_rel_c >= 0.48 or ref_sz < 560.0 or seg_span_t < 180.0:
                        cand_s5_list.extend(late_s5_list)
                    for s5 in sorted(set(cand_s5_list)):
                        if s5 == ref_s5:
                            continue
                        cand_l = _refine_minimap_512(
                            mm_0,
                            is_bgr,
                            pyr,
                            pred_nx * 512.0,
                            pred_ny * 512.0,
                            s5,
                            pad_512=pad_loc,
                            sweep_scale=False,
                            circular_outer=use_rot,
                        )
                        is_small_jump = s5 < int(round(min(tiers_4k) / 8.0)) - 4 and ref_sz >= 560.0
                        need_gain = 0.09 if is_small_jump else 0.02
                        min_abs = 0.58 if is_small_jump else 0.46
                        if cand_l[0] >= min_abs and cand_l[0] > best_loc[0] + need_gain:
                            best_loc = cand_l

                jump_norm = math.hypot(best_loc[1] - pred_nx, best_loc[2] - pred_ny)
                dt_lost_loc = abs(float(lost_pref[idx_c] - lost_pref[ref_idx]))
                min_loc_ncc = 0.44 if use_rot else 0.50
                if best_loc[0] >= min_loc_ncc and jump_norm <= (0.048 + 0.0045 * dt_lost_loc):
                    return MapAnchor(
                        t=t_c,
                        segment_id=seg_id,
                        xy=(round(best_loc[1], 5), round(best_loc[2], 5)),
                        conf=round(best_loc[0], 4),
                        source="minimap_local",
                        frame_idx=idx_c,
                        sz4k=round(best_loc[3], 1),
                    )
                return None

            fail_cooldown = 5.0
            # 混合帧流先在彩色关键帧上做一轮主局部加密 再对超距空洞段回退灰度补锚
            refine_passes: list[tuple[list[int], float]] = []
            if has_mixed_bgr and len(bgr_valid) >= 4:
                refine_passes.append((bgr_valid, eff_interval * 0.45))
                refine_passes.append((valid_idxs, eff_interval * 1.15))
            else:
                refine_passes.append((valid_idxs, eff_interval * 0.45))

            for pass_idxs, near_gap in refine_passes:
                for direction in (pass_idxs, list(reversed(pass_idxs))):
                    last_ok_t = -1e9 if direction is pass_idxs else 1e9
                    last_try_t = -1e9 if direction is pass_idxs else 1e9
                    for idx in direction:
                        t_cur = float(vo_steps[idx].t)
                        if idx in seg_anchors:
                            continue
                        if abs(t_cur - last_ok_t) < eff_interval or abs(t_cur - last_try_t) < fail_cooldown:
                            continue
                        known = list(seg_anchors.values())
                        if any(abs(t_cur - ka.t) < near_gap for ka in known):
                            continue
                        ref_a = min(known, key=lambda a: abs(a.t - t_cur))
                        if abs(t_cur - ref_a.t) > 150.0:
                            continue
                        last_try_t = t_cur
                        loc_a = _try_local_anchor(idx, ref_a)
                        if loc_a is not None:
                            seg_anchors[idx] = loc_a
                            last_ok_t = t_cur

        clean_seg = _prune_outlier_anchors(list(seg_anchors.values()), vo_steps, norm_per_px96, lost_time_pref=lost_pref)
        clean_seg = _smooth_anchor_scales(clean_seg)
        final_anchors.extend(clean_seg)

    final_anchors.sort(key=lambda a: (a.segment_id, a.t))
    return final_anchors


def _normalize_anchor_list(
    anchors: Sequence[MapAnchor | FullMapAnchor],
    vo_steps: Sequence[VoStep],
) -> list[MapAnchor]:
    out: list[MapAnchor] = []
    by_seg: dict[int, list[tuple[float, int]]] = {}
    for i, s in enumerate(vo_steps):
        by_seg.setdefault(int(s.segment_id), []).append((float(s.t), i))

    def nearest_idx(seg_id: int, t_val: float) -> int | None:
        arr = by_seg.get(seg_id)
        if not arr:
            return None
        best = min(arr, key=lambda r: abs(r[0] - t_val))
        return best[1] if abs(best[0] - t_val) <= 15.0 else None

    for a in anchors:
        if isinstance(a, FullMapAnchor):
            if a.player_xy is None:
                continue
            out.append(
                MapAnchor(
                    t=float(a.t),
                    segment_id=int(a.segment_id),
                    xy=(float(a.player_xy[0]), float(a.player_xy[1])),
                    conf=float(a.conf),
                    source="fullmap_m",
                    frame_idx=nearest_idx(int(a.segment_id), float(a.t)),
                    safe_zone=a.safe_zone,
                )
            )
        else:
            fidx = a.frame_idx if a.frame_idx is not None else nearest_idx(int(a.segment_id), float(a.t))
            out.append(
                MapAnchor(
                    t=float(a.t),
                    segment_id=int(a.segment_id),
                    xy=(float(a.xy[0]), float(a.xy[1])),
                    conf=float(a.conf),
                    source=str(a.source),
                    frame_idx=fidx,
                    sz4k=a.sz4k,
                    safe_zone=a.safe_zone,
                )
            )
    out.sort(key=lambda r: (r.segment_id, r.t))
    return out


def fuse_vo_and_anchors(
    vo_steps: Sequence[VoStep],
    anchors: Sequence[MapAnchor | FullMapAnchor],
    map_calib: dict[str, Any] | None = None,
    *,
    skydive_mask: Sequence[bool] | None = None,
) -> list[MapTrackPoint]:
    """Fuse relative VoStep odometry with absolute [0, 1] anchors via uncertainty-weighted smoothing.

    Guarantees:
    - Never connects trajectories across different segment_id boundaries.
    - Emits explicit four-state minimap_state: skydive / locked / estimated / lost.
    - Sets minimap_xy = None whenever state == 'lost' and safe_zone = None unless observed.
    """
    n = len(vo_steps)
    if n == 0:
        return []
    entry = resolve_map_calib(map_calib)
    prior_px4k_per_px96 = float(entry.get("atlas_px4k_per_minimap_px96") or 8.64583)
    prior_norm_per_px96 = prior_px4k_per_px96 / 4096.0

    norm_anchors = _normalize_anchor_list(anchors, vo_steps)
    anchors_by_seg: dict[int, list[MapAnchor]] = {}
    for a in norm_anchors:
        anchors_by_seg.setdefault(a.segment_id, []).append(a)

    sz_by_seg: dict[int, list[tuple[float, dict[str, float]]]] = {}
    for raw_a in anchors:
        sz = raw_a.safe_zone
        if sz is not None:
            sz_by_seg.setdefault(int(raw_a.segment_id), []).append((float(raw_a.t), sz))

    def lookup_observed_safe_zone(seg_id: int, t_val: float) -> dict[str, float] | None:
        obs = sz_by_seg.get(seg_id)
        if not obs:
            return None
        best_t, best_sz = min(obs, key=lambda r: abs(r[0] - t_val))
        return best_sz if abs(best_t - t_val) <= 180.0 else None

    out: list[MapTrackPoint | None] = [None] * n
    by_seg: dict[int, list[int]] = {}
    for i, st in enumerate(vo_steps):
        by_seg.setdefault(int(st.segment_id), []).append(i)

    for seg_id, idxs in by_seg.items():
        seg_a = [a for a in anchors_by_seg.get(seg_id, []) if a.frame_idx is not None]
        dedup_a: dict[int, MapAnchor] = {}
        for a in seg_a:
            fi = int(a.frame_idx)
            prev = dedup_a.get(fi)
            if prev is None or (
                a.source == "fullmap_m" and prev.source != "fullmap_m" and a.conf >= 0.65
            ) or (
                not (prev.source == "fullmap_m" and a.source != "fullmap_m" and prev.conf >= 0.65)
                and a.conf > prev.conf
            ):
                dedup_a[fi] = a
        ordered_a = sorted(dedup_a.values(), key=lambda a: int(a.frame_idx))
        # 融合前执行单段一致度裁剪 拦截混入的离群低置信大地图锚点拉偏轨迹
        if len(ordered_a) >= 3:
            ordered_a = _prune_outlier_anchors(ordered_a, vo_steps, prior_norm_per_px96)
            ordered_a.sort(key=lambda a: int(a.frame_idx))

        if not ordered_a:
            for i in idxs:
                is_sky = bool(skydive_mask is not None and i < len(skydive_mask) and skydive_mask[i])
                out[i] = MapTrackPoint(
                    t=float(vo_steps[i].t),
                    segment_id=seg_id,
                    minimap_xy=None,
                    minimap_conf=0.0,
                    minimap_state="skydive" if is_sky else "lost",
                    safe_zone=lookup_observed_safe_zone(seg_id, float(vo_steps[i].t)),
                )
            continue

        sz_vals = [a.sz4k for a in ordered_a if a.sz4k is not None and a.sz4k > 200.0]
        seg_scale = (float(np.median(sz_vals)) / 96.0 / 4096.0) if sz_vals else prior_norm_per_px96
        pair_scales: list[float] = []
        for a0, a1 in zip(ordered_a[:-1], ordered_a[1:]):
            i0, i1 = int(a0.frame_idx), int(a1.frame_idx)
            if i1 <= i0:
                continue
            d_vo = math.hypot(vo_steps[i1].cum_x_px - vo_steps[i0].cum_x_px, vo_steps[i1].cum_y_px - vo_steps[i0].cum_y_px)
            d_map = math.hypot(a1.xy[0] - a0.xy[0], a1.xy[1] - a0.xy[1])
            if d_vo >= 10.0 and d_map >= 0.008:
                sc = d_map / d_vo
                if 0.40 * prior_norm_per_px96 <= sc <= 1.80 * prior_norm_per_px96:
                    pair_scales.append(sc)
        if pair_scales:
            seg_scale = float(np.median(pair_scales))

        pos_in_seg = {fi: k for k, fi in enumerate(idxs)}
        m = len(idxs)
        step_unc = np.ones(m, dtype=np.float64)
        for k in range(1, m):
            st = vo_steps[idxs[k]]
            # 同时识别固定北 lk_ransac 与旋转刚体光流 lk_rigid 保证旋转帧享有高权重
            if st.state == "locked" and st.method in ("lk_ransac", "lk_rigid"):
                step_unc[k] = 1.0
            elif st.state == "locked":
                step_unc[k] = 2.8
            elif st.state == "lost":
                step_unc[k] = 10.0
            else:
                step_unc[k] = 4.0

        est_xy: list[tuple[float, float] | None] = [None] * m
        est_conf = np.zeros(m, dtype=np.float64)
        est_state: list[str] = ["lost"] * m

        a_k_list = [pos_in_seg[int(a.frame_idx)] for a in ordered_a if int(a.frame_idx) in pos_in_seg]
        a_objs = [a for a in ordered_a if int(a.frame_idx) in pos_in_seg]

        for a_idx in range(len(a_objs) - 1):
            k0, k1 = a_k_list[a_idx], a_k_list[a_idx + 1]
            a0, a1 = a_objs[a_idx], a_objs[a_idx + 1]
            i0, i1 = idxs[k0], idxs[k1]
            d_vo = math.hypot(vo_steps[i1].cum_x_px - vo_steps[i0].cum_x_px, vo_steps[i1].cum_y_px - vo_steps[i0].cum_y_px)
            d_map = math.hypot(a1.xy[0] - a0.xy[0], a1.xy[1] - a0.xy[1])
            loc_scale = seg_scale
            if a0.sz4k and a1.sz4k:
                loc_scale = (0.5 * (a0.sz4k + a1.sz4k)) / 96.0 / 4096.0
            elif d_vo >= 12.0 and d_map >= 0.010:
                sc_c = d_map / d_vo
                if 0.35 * prior_norm_per_px96 <= sc_c <= 1.85 * prior_norm_per_px96:
                    loc_scale = sc_c

            cum_u = np.zeros(k1 - k0 + 1, dtype=np.float64)
            for dk in range(1, k1 - k0 + 1):
                cum_u[dk] = cum_u[dk - 1] + step_unc[k0 + dk]
            tot_u = max(float(cum_u[-1]), 1.0)

            fwd_x1 = a0.xy[0] + (vo_steps[i1].cum_x_px - vo_steps[i0].cum_x_px) * loc_scale
            fwd_y1 = a0.xy[1] + (vo_steps[i1].cum_y_px - vo_steps[i0].cum_y_px) * loc_scale
            err_x = a1.xy[0] - fwd_x1
            err_y = a1.xy[1] - fwd_y1
            closure_err = math.hypot(err_x, err_y)

            # 对无失锁连续跨度施加有界二维相似微调 削平旋转模式两锚点间的系统性角偏弧形漂移
            ca_s, sa_s, sc_s = 1.0, 0.0, loc_scale
            dt_span = float(a1.t - a0.t)
            has_lost_inside = any(vo_steps[idxs[k0 + dk]].state == "lost" for dk in range(1, k1 - k0 + 1))
            if (not has_lost_inside) and dt_span >= 8.0 and d_vo >= 12.0 and d_map >= 0.012:
                dvx_s = vo_steps[i1].cum_x_px - vo_steps[i0].cum_x_px
                dvy_s = vo_steps[i1].cum_y_px - vo_steps[i0].cum_y_px
                dmx_s = a1.xy[0] - a0.xy[0]
                dmy_s = a1.xy[1] - a0.xy[1]
                d_ang = math.atan2(
                    math.sin(math.atan2(dmy_s, dmx_s) - math.atan2(dvy_s, dvx_s)),
                    math.cos(math.atan2(dmy_s, dmx_s) - math.atan2(dvy_s, dvx_s)),
                )
                max_rad = math.radians(4.5)
                d_ang_c = max(-max_rad, min(max_rad, d_ang))
                sc_ratio = float(np.clip(d_map / max(d_vo * loc_scale, 1e-6), 0.85, 1.15))
                cand_sc = loc_scale * sc_ratio
                cand_ca, cand_sa = math.cos(d_ang_c), math.sin(d_ang_c)
                sim_end_x = a0.xy[0] + (cand_ca * dvx_s - cand_sa * dvy_s) * cand_sc
                sim_end_y = a0.xy[1] + (cand_sa * dvx_s + cand_ca * dvy_s) * cand_sc
                sim_err_x = a1.xy[0] - sim_end_x
                sim_err_y = a1.xy[1] - sim_end_y
                if math.hypot(sim_err_x, sim_err_y) < closure_err * 0.92:
                    ca_s, sa_s, sc_s = cand_ca, cand_sa, cand_sc
                    err_x, err_y = sim_err_x, sim_err_y

            for dk in range(0, k1 - k0 + 1):
                k = k0 + dk
                gi = idxs[k]
                w_frac = float(cum_u[dk] / tot_u)
                vx_k = vo_steps[gi].cum_x_px - vo_steps[i0].cum_x_px
                vy_k = vo_steps[gi].cum_y_px - vo_steps[i0].cum_y_px
                px = a0.xy[0] + (ca_s * vx_k - sa_s * vy_k) * sc_s + w_frac * err_x
                py = a0.xy[1] + (sa_s * vx_k + ca_s * vy_k) * sc_s + w_frac * err_y
                est_xy[k] = (float(np.clip(px, 0.0, 1.0)), float(np.clip(py, 0.0, 1.0)))

                dt_near = min(abs(vo_steps[gi].t - a0.t), abs(vo_steps[gi].t - a1.t))
                base_c = min(a0.conf, a1.conf) * math.exp(-dt_near / 160.0) * math.exp(-closure_err / 0.08)
                est_conf[k] = float(np.clip(base_c, 0.15, 0.99))
                if vo_steps[gi].state in ("locked", "init") and dt_near <= 95.0 and closure_err <= 0.065:
                    est_state[k] = "locked"
                else:
                    est_state[k] = "estimated"

        first_k, first_a = a_k_list[0], a_objs[0]
        first_i = idxs[first_k]
        first_scale = (first_a.sz4k / 96.0 / 4096.0) if first_a.sz4k else seg_scale
        if est_xy[first_k] is None:
            est_xy[first_k] = (float(np.clip(first_a.xy[0], 0.0, 1.0)), float(np.clip(first_a.xy[1], 0.0, 1.0)))
            est_conf[first_k] = float(np.clip(first_a.conf, 0.2, 0.99))
            est_state[first_k] = "locked"

        lost_run = 0
        for k in range(first_k - 1, -1, -1):
            gi = idxs[k]
            dt_edge = abs(first_a.t - vo_steps[gi].t)
            lost_run = 0 if vo_steps[gi].state in ("locked", "init") else (lost_run + 1)
            if dt_edge > 120.0 or lost_run > 25:
                est_xy[k] = None
                est_conf[k] = 0.0
                est_state[k] = "lost"
                continue
            px = first_a.xy[0] + (vo_steps[gi].cum_x_px - vo_steps[first_i].cum_x_px) * first_scale
            py = first_a.xy[1] + (vo_steps[gi].cum_y_px - vo_steps[first_i].cum_y_px) * first_scale
            est_xy[k] = (float(np.clip(px, 0.0, 1.0)), float(np.clip(py, 0.0, 1.0)))
            est_conf[k] = float(np.clip(first_a.conf * math.exp(-dt_edge / 90.0), 0.15, 0.95))
            est_state[k] = "locked" if (dt_edge <= 30.0 and vo_steps[gi].state in ("locked", "init")) else "estimated"

        last_k, last_a = a_k_list[-1], a_objs[-1]
        last_i = idxs[last_k]
        last_scale = (last_a.sz4k / 96.0 / 4096.0) if last_a.sz4k else seg_scale
        lost_run = 0
        for k in range(last_k + 1, m):
            gi = idxs[k]
            dt_edge = abs(vo_steps[gi].t - last_a.t)
            lost_run = 0 if vo_steps[gi].state in ("locked", "init") else (lost_run + 1)
            if dt_edge > 120.0 or lost_run > 25:
                est_xy[k] = None
                est_conf[k] = 0.0
                est_state[k] = "lost"
                continue
            px = last_a.xy[0] + (vo_steps[gi].cum_x_px - vo_steps[last_i].cum_x_px) * last_scale
            py = last_a.xy[1] + (vo_steps[gi].cum_y_px - vo_steps[last_i].cum_y_px) * last_scale
            est_xy[k] = (float(np.clip(px, 0.0, 1.0)), float(np.clip(py, 0.0, 1.0)))
            est_conf[k] = float(np.clip(last_a.conf * math.exp(-dt_edge / 90.0), 0.15, 0.95))
            est_state[k] = "locked" if (dt_edge <= 30.0 and vo_steps[gi].state in ("locked", "init")) else "estimated"

        for k, gi in enumerate(idxs):
            is_sky = bool(skydive_mask is not None and gi < len(skydive_mask) and skydive_mask[gi])
            st_lbl = "skydive" if is_sky else est_state[k]
            xy_out = est_xy[k] if st_lbl != "lost" else None
            conf_out = round(float(est_conf[k]), 4) if xy_out is not None else 0.0
            if xy_out is not None:
                xy_out = (round(xy_out[0], 5), round(xy_out[1], 5))
            out[gi] = MapTrackPoint(
                t=float(vo_steps[gi].t),
                segment_id=seg_id,
                minimap_xy=xy_out,
                minimap_conf=conf_out,
                minimap_state=st_lbl,
                safe_zone=lookup_observed_safe_zone(seg_id, float(vo_steps[gi].t)),
            )

    return [p for p in out if p is not None]


def identify_map_from_minimap(
    frames_96: Sequence[np.ndarray | bytes | bytearray | memoryview | None],
    vo_steps: Sequence[VoStep],
    atlas_candidates: dict[str, np.ndarray | str | Path | MapAtlasPyramid],
    map_calib: dict[str, Any] | None = None,
    *,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    max_keyframes: int = 8,
    min_chain_score: float = 0.26,
    min_margin: float = 0.055,
    is_variant_check: bool = False,
) -> tuple[str | None, float]:
    """Identify unknown match map or seasonal/night variant via fast VO-consistent 256 chain scoring.

    Uses 6-8 well-spaced steady keyframes on cached 256 energy pyramids (~40-75 ms across 6 maps,
    ~15 ms across 2 variants) and requires both chain coherence and runner-up margin so wrong maps
    are never guessed under missing evidence.
    """
    n = min(len(frames_96), len(vo_steps))
    if n < 3 or not atlas_candidates:
        return None, 0.0

    if minimap_rotate is None:
        inferred_rot = next((s.minimap_rotate for s in vo_steps[:n] if s.minimap_rotate is not None), False)
        use_rot = bool(inferred_rot)
    else:
        use_rot = bool(minimap_rotate)

    eff_headings: list[float | None] = []
    for i in range(n):
        h_ext = headings_deg[i] if (headings_deg is not None and i < len(headings_deg)) else None
        h_vo = vo_steps[i].heading_deg
        eff_headings.append(float(h_ext) if h_ext is not None else (float(h_vo) if h_vo is not None else None))

    # 仅选最长活跃段前五百秒内的平稳高质帧 避开后期缩圈小视野档干扰
    by_seg: dict[int, list[int]] = {}
    for i in range(n):
        by_seg.setdefault(int(vo_steps[i].segment_id), []).append(i)
    main_seg_idxs = max(by_seg.values(), key=len)
    t0 = float(vo_steps[main_seg_idxs[0]].t)

    valid_all = [
        i
        for i in main_seg_idxs
        if frames_96[i] is not None
        and vo_steps[i].state in ("locked", "init")
        and (not use_rot or eff_headings[i] is not None)
    ]
    if len(valid_all) < 3:
        valid_all = [i for i in main_seg_idxs if frames_96[i] is not None and (not use_rot or eff_headings[i] is not None)]
    if len(valid_all) < 2:
        return None, 0.0

    early_pool = [i for i in valid_all if float(vo_steps[i].t) - t0 <= 520.0]
    pool = early_pool if len(early_pool) >= max(4, max_keyframes) else valid_all
    bgr_pool = [i for i in pool if _is_color_frame_fast(frames_96[i])]
    if len(bgr_pool) >= max(4, max_keyframes // 2):
        pool = bgr_pool
    if use_rot and len(pool) > max_keyframes:
        steady = [
            i
            for i in pool
            if i > main_seg_idxs[0]
            and eff_headings[i] is not None
            and eff_headings[i - 1] is not None
            and abs(circular_diff_deg(eff_headings[i], eff_headings[i - 1])) <= 5.5
        ]
        if len(steady) >= max(4, max_keyframes // 2):
            pool = steady

    k_pick = min(max(3, int(max_keyframes)), len(pool))
    picks = sorted({pool[int(p)] for p in np.linspace(0, len(pool) - 1, k_pick, dtype=int)})
    decoded_picks: list[tuple[int, np.ndarray, bool, float | None]] = []
    for idx in picks:
        mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
        if mm is not None:
            decoded_picks.append((idx, mm, is_bgr, eff_headings[idx] if use_rot else None))
    if len(decoded_picks) < 2:
        return None, 0.0

    lost_pref = _build_lost_time_prefix(vo_steps[:n])
    ang_offs = (-5.0, 0.0, 5.0) if use_rot else (0.0,)
    scores: list[tuple[float, int, str]] = []

    for slug, atlas_in in atlas_candidates.items():
        pyr = MapAtlasPyramid.from_image(atlas_in)
        entry = resolve_map_calib(map_calib, slug)
        tiers = list(entry.get("minimap_sz4k_tiers") or [664, 830])
        sz256 = [max(20, int(round((tiers[1] if len(tiers) >= 2 else tiers[0]) / 16.0)))]

        nodes: list[tuple[int, tuple[float, float, float, int, float]]] = []
        for idx, mm, is_bgr, hdg in decoded_picks:
            cands = _match_minimap_global_256(
                mm,
                is_bgr,
                pyr,
                sz256,
                circular_outer=use_rot,
                top_k=3,
                heading_deg=hdg,
                angle_offsets=ang_offs,
            )
            for c in cands:
                if c[0] >= 0.34:
                    nodes.append((idx, c))

        if not nodes:
            scores.append((0.0, 0, slug))
            continue

        m_n = len(nodes)
        dp = [nd[1][0] for nd in nodes]
        ln = [1] * m_n
        for j in range(m_n):
            ij, cb = nodes[j]
            vb = vo_steps[ij]
            for i in range(j):
                ii, ca = nodes[i]
                if ii >= ij:
                    continue
                va = vo_steps[ii]
                dt_ij = vb.t - va.t
                if dt_ij <= 0.5 or dt_ij > 300.0:
                    continue
                s_mid = 0.5 * (ca[3] + cb[3]) / 96.0
                dvx = vb.cum_x_px - va.cum_x_px
                dvy = vb.cum_y_px - va.cum_y_px
                dvo_mag = math.hypot(dvx, dvy) * s_mid
                dt_lost = max(0.0, float(lost_pref[ij] - lost_pref[ii]))
                err = math.hypot((cb[1] - ca[1]) - dvx * s_mid, (cb[2] - ca[2]) - dvy * s_mid)
                tol = min(80.0, max(18.0, 0.36 * dvo_mag + 1.8 * dt_lost + 0.05 * dt_ij))
                if err > tol:
                    continue
                cand_sc = dp[i] + cb[0] * (1.0 - 0.28 * (err / tol))
                if cand_sc > dp[j]:
                    dp[j] = cand_sc
                    ln[j] = ln[i] + 1

        bj = int(np.argmax(dp))
        norm_sc = float(dp[bj]) / float(len(decoded_picks))
        scores.append((norm_sc, int(ln[bj]), slug))

    scores.sort(key=lambda r: (-r[0], -r[1]))
    best_sc, best_len, best_slug = scores[0]
    second_sc = scores[1][0] if len(scores) > 1 else 0.0
    eff_margin = min(min_margin, 0.035) if is_variant_check else min_margin
    if best_len >= 2 and best_sc >= min_chain_score and (len(scores) == 1 or (best_sc - second_sc) >= eff_margin):
        return best_slug, round(float(best_sc), 4)
    return None, round(float(best_sc), 4)


def infer_ring_windows_from_clock(
    t_secs: Sequence[float],
    ring_clock_secs: Sequence[int | None],
    ring_closings: Sequence[bool | None],
    *,
    ring_phases: Sequence[int | None] | None = None,
    min_round_duration_sec: float = 20.0,
) -> list[RingWindow]:
    """Segment match ring rounds from solved ring_clock timeline and optional ring_phase reads."""
    n = min(len(t_secs), len(ring_clock_secs), len(ring_closings))
    if n < 2:
        return []

    raw_segs: list[dict[str, Any]] = []
    cur_start = float(t_secs[0])
    cur_close: float | None = None
    cur_phases: list[int] = []
    cur_max_wait = 0
    cur_max_close = 0
    in_closing = False
    last_valid_t = cur_start
    last_clk: int | None = None
    close_streak = 0
    wait_streak = 0

    def _flush_seg(t_end: float) -> None:
        if t_end - cur_start >= min_round_duration_sec:
            raw_segs.append(
                {
                    "t_start": cur_start,
                    "t_close": cur_close,
                    "t_end": t_end,
                    "phases": list(cur_phases),
                    "max_wait": cur_max_wait,
                    "max_close": cur_max_close,
                }
            )

    for i in range(n):
        t = float(t_secs[i])
        clk = ring_clock_secs[i]
        raw_cl = ring_closings[i]
        ph = ring_phases[i] if (ring_phases is not None and i < len(ring_phases)) else None

        # 空值帧跳过连续计数 缩圈中段时钟持续递减时的短暂掉检不误拆轮次
        if raw_cl is None:
            if ph is not None and 1 <= int(ph) <= 6:
                cur_phases.append(int(ph))
            if clk is not None:
                if in_closing:
                    cur_max_close = max(cur_max_close, int(clk))
                else:
                    cur_max_wait = max(cur_max_wait, int(clk))
                last_clk = int(clk)
            last_valid_t = t
            continue

        closing = bool(raw_cl)
        if closing:
            close_streak += 1
            wait_streak = 0
        else:
            wait_streak += 1
            close_streak = 0

        mid_shrink_flicker = (
            in_closing
            and (not closing)
            and wait_streak < 6
            and clk is not None
            and last_clk is not None
            and last_clk > 15
            and int(clk) <= int(last_clk) + 2
        )
        # 检测到缩圈态稳定切回等待态 或时钟大幅向上回跳时 开启新一轮安全区窗口
        switched_after_close = in_closing and (not closing) and wait_streak >= 2 and (not mid_shrink_flicker)
        jumped_up_wait = (
            (not closing)
            and (not in_closing)
            and clk is not None
            and last_clk is not None
            and (clk - last_clk) >= 35
            and (t - cur_start) >= 60.0
        )
        if switched_after_close or jumped_up_wait:
            _flush_seg(last_valid_t)
            cur_start = t
            cur_close = None
            cur_phases = []
            cur_max_wait = 0
            cur_max_close = 0
            in_closing = False

        if closing and close_streak >= 2:
            if not in_closing:
                in_closing = True
                cur_close = t

        if ph is not None and 1 <= int(ph) <= 6:
            cur_phases.append(int(ph))
        if clk is not None:
            if in_closing or closing:
                cur_max_close = max(cur_max_close, int(clk))
            else:
                cur_max_wait = max(cur_max_wait, int(clk))
            last_clk = int(clk)
        last_valid_t = t

    _flush_seg(float(t_secs[n - 1]))
    if not raw_segs:
        return []

    # 优先采纳各段实测圈号众数 缺失时按首轮缩圈时长先验或顺次递增锚定
    anchored_idx: list[int | None] = []
    for seg in raw_segs:
        phs = seg["phases"]
        if phs:
            vals, counts = np.unique(phs, return_counts=True)
            anchored_idx.append(int(vals[int(np.argmax(counts))]))
        else:
            anchored_idx.append(None)

    if all(v is None for v in anchored_idx):
        # 仅当首段具备清晰 R1 指纹或紧接开局时才从第 1 轮顺排 否则诚实跳过不猜测
        s0 = raw_segs[0]
        is_r1_like = s0["max_close"] >= 165 or s0["t_start"] <= 150.0 or (s0["max_wait"] >= 110 and len(raw_segs) >= 2)
        if not is_r1_like:
            return []
        base_r = 1
        out_w: list[RingWindow] = []
        for idx_s, seg in enumerate(raw_segs):
            rnd = base_r + idx_s
            if rnd <= 6:
                out_w.append(RingWindow(rnd, seg["t_start"], seg["t_close"], seg["t_end"]))
        return out_w

    # 以最高置信的已锚定段为基准向前后单调顺推补齐相邻轮次
    first_k = next(k for k, v in enumerate(anchored_idx) if v is not None)
    base_offset = int(anchored_idx[first_k]) - first_k
    out_w = []
    prev_rnd = 0
    for k, seg in enumerate(raw_segs):
        rnd = int(anchored_idx[k]) if anchored_idx[k] is not None else (base_offset + k)
        if rnd <= prev_rnd:
            rnd = prev_rnd + 1
        if 1 <= rnd <= 6:
            out_w.append(RingWindow(rnd, seg["t_start"], seg["t_close"], seg["t_end"]))
            prev_rnd = rnd
    return out_w


def _sample_atlas_patch_96(
    pyr: MapAtlasPyramid,
    cx_n: float,
    cy_n: float,
    sz4k: float,
    *,
    need_bgr: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Warp aligned 96x96 atlas patch centered at normalized map position (cx_n, cy_n)."""
    half_1024 = (sz4k / 4096.0) * 1024.0 * 0.5
    scale = (2.0 * half_1024) / 96.0
    mat = np.array(
        [[scale, 0.0, cx_n * 1024.0 - 47.5 * scale], [0.0, scale, cy_n * 1024.0 - 47.5 * scale]],
        dtype=np.float32,
    )
    ag = cv2.warpAffine(
        pyr.gray_1024,
        mat,
        (96, 96),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    ab = (
        cv2.warpAffine(
            pyr.bgr_1024,
            mat,
            (96, 96),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if need_bgr
        else None
    )
    return ag, ab


def detect_minimap_guide_ray(
    mm_img: np.ndarray,
    atlas_gray: np.ndarray,
    atlas_bgr: np.ndarray | None = None,
    *,
    is_rot: bool = False,
    heading_deg: float | None = None,
) -> tuple[float, float, float, np.ndarray]:
    """Detect radial ring guide-line bearing on an atlas-subtracted 96x96 minimap.

    Returns (bearing_deg_cw_north, peak_score, peak_to_second_ratio, normalized_delta_gray).
    Uses a two-sided narrow ridge filter that suppresses broad bright disks, step edges,
    stream watermarks, and rotating-mode view-cone edges while staying colorblind-invariant.
    """
    is_bgr = mm_img.ndim == 3 and atlas_bgr is not None
    mg = cv2.cvtColor(mm_img, cv2.COLOR_BGR2GRAY).astype(np.float32) if mm_img.ndim == 3 else mm_img.astype(np.float32)
    dg = mg - atlas_gray.astype(np.float32)
    base = float(np.percentile(dg[10:86, 10:86], 25))
    dg = dg - base
    if is_bgr:
        diff_bgr = mm_img.astype(np.float32) - atlas_bgr.astype(np.float32)
        pos_max = np.maximum(np.max(diff_bgr, axis=2) - base, 0.0)
        sig = 0.45 * np.maximum(dg, 0.0) + 0.55 * pos_max
    else:
        sig = np.maximum(dg, 0.0)

    pol = sig[_GUIDE_YS_POL, _GUIDE_XS_POL]
    # 双侧细脊响应要求中心同时显著高于左右六度邻域 彻底滤除圆盘阶跃边与水印色块
    ridge2 = np.minimum(pol - np.roll(pol, 3, axis=0), pol - np.roll(pol, -3, axis=0))
    r_long = ridge2[:, :25]
    r_short = ridge2[:, :13]
    sc_l = (
        np.maximum(np.median(r_long, axis=1), 0.0)
        * np.maximum(np.percentile(r_long, 25, axis=1), 0.0)
        * ((r_long >= 9.0).mean(axis=1) ** 1.5)
    )
    sc_s = (
        0.65
        * np.maximum(np.median(r_short, axis=1), 0.0)
        * np.maximum(np.percentile(r_short, 25, axis=1), 0.0)
        * ((r_short >= 11.0).mean(axis=1) ** 1.5)
    )
    sc = np.maximum(sc_l, sc_s)

    if is_rot and heading_deg is not None:
        for vc in ((heading_deg - 40.0) % 360.0, (heading_deg + 40.0) % 360.0):
            d_vc = np.abs(((_GUIDE_ANGLES_DEG - vc + 180.0) % 360.0) - 180.0)
            sc[d_vc <= 6.0] = 0.0

    idx = int(np.argmax(sc))
    best_s = float(sc[idx])
    s_m = float(sc[(idx - 1) % 180])
    s_p = float(sc[(idx + 1) % 180])
    denom = s_m - 2.0 * best_s + s_p
    delta_i = 0.5 * (s_m - s_p) / denom if abs(denom) > 1e-6 else 0.0
    ang_ref = ((idx + float(np.clip(delta_i, -0.5, 0.5))) * 2.0) % 360.0

    d_self = np.abs(((_GUIDE_ANGLES_DEG - _GUIDE_ANGLES_DEG[idx] + 180.0) % 360.0) - 180.0)
    sc_other = sc.copy()
    sc_other[d_self <= 16.0] = 0.0
    ratio = best_s / max(float(np.max(sc_other)), 1.0)
    return float(ang_ref), best_s, float(ratio), dg


def _extract_minimap_arc_votes(
    mm_img: np.ndarray,
    dg: np.ndarray,
    px_n: float,
    py_n: float,
    sz4k: float,
    r_norm: float,
    is_rot: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Cast 2-DoF fixed-radius center votes from bright-disk safe-zone edges on 96x96 delta gray."""
    npp = (sz4k / 4096.0) / 96.0
    r_px96 = r_norm / max(npp, 1e-6)
    if r_px96 < 22.0:
        dg_med = cv2.medianBlur(np.clip(dg + 128.0, 0, 255).astype(np.uint8), 3).astype(np.float32) - 128.0
        dg_sm = cv2.GaussianBlur(dg_med, (3, 3), 0.8)
        off_px = 3.0
    else:
        dg_med = cv2.medianBlur(np.clip(dg + 128.0, 0, 255).astype(np.uint8), 5).astype(np.float32) - 128.0
        dg_sm = cv2.GaussianBlur(dg_med, (5, 5), 1.1)
        off_px = 4.0

    gx = cv2.Sobel(dg_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dg_sm, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    yy, xx = np.ogrid[:96, :96]
    dc = np.hypot(xx - 47.5, yy - 47.5)
    valid = (xx >= 7) & (xx < 89) & (yy >= 7) & (yy < 89) & (dc >= 9.0)
    if is_rot:
        valid &= dc <= 41.0
    ys, xs = np.nonzero(valid & (gmag >= 22.0))
    if len(xs) < 10:
        return np.empty((0, 4), dtype=np.float32), dg_sm

    nx_u = gx[ys, xs] / (gmag[ys, xs] + 1e-6)
    ny_u = gy[ys, xs] / (gmag[ys, xs] + 1e-6)
    ix = np.clip(np.rint(xs + off_px * nx_u).astype(np.int32), 0, 95)
    iy = np.clip(np.rint(ys + off_px * ny_u).astype(np.int32), 0, 95)
    ox = np.clip(np.rint(xs - off_px * nx_u).astype(np.int32), 0, 95)
    oy = np.clip(np.rint(ys - off_px * ny_u).astype(np.int32), 0, 95)
    v_in = dg_sm[iy, ix]
    v_out = dg_sm[oy, ox]
    ok = (v_in - v_out >= 16.0) & (v_in >= 14.0) & (v_in <= 90.0) & (v_out <= 32.0)
    if mm_img.ndim == 3 and np.any(ok):
        # 彩色帧剔除高饱和橙红毒雾边界与彩色图标内缘 仅保留低饱和亮灰安全区圆弧
        is_storm_wall = (mm_img[oy, ox, 2].astype(np.float32) - mm_img[oy, ox, 0].astype(np.float32)) >= 42.0
        in_chroma = np.max(mm_img[iy, ix], axis=1).astype(np.float32) - np.min(mm_img[iy, ix], axis=1).astype(np.float32)
        ok &= (~is_storm_wall) & (in_chroma <= 45.0)
    if int(ok.sum()) < 8:
        return np.empty((0, 4), dtype=np.float32), dg_sm

    xs_k = xs[ok].astype(np.float32)
    ys_k = ys[ok].astype(np.float32)
    nx_k = nx_u[ok].astype(np.float32)
    ny_k = ny_u[ok].astype(np.float32)
    qx = px_n + (xs_k - 47.5) * npp
    qy = py_n + (ys_k - 47.5) * npp
    vx = qx + r_norm * nx_k
    vy = qy + r_norm * ny_k
    in_map = (vx >= 0.0) & (vx <= 1.0) & (vy >= 0.0) & (vy <= 1.0)
    if not np.any(in_map):
        return np.empty((0, 4), dtype=np.float32), dg_sm
    return np.stack([qx[in_map], qy[in_map], vx[in_map], vy[in_map]], axis=1).astype(np.float32), dg_sm


def reconstruct_safe_zones_from_minimap(
    frames_96: Sequence[np.ndarray | bytes | bytearray | memoryview | None],
    track_points: Sequence[MapTrackPoint],
    vo_steps: Sequence[VoStep],
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid,
    map_calib: dict[str, Any] | None,
    *,
    ring_windows: Sequence[RingWindow],
    anchors: Sequence[MapAnchor] | None = None,
    fullmap_anchors: Sequence[FullMapAnchor] | None = None,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    max_samples_per_round: int = 48,
) -> list[ReconstructedSafeZone]:
    """Deterministically reconstruct per-round safe zones under fixed known radii with zero guessing.

    Combines atlas-subtracted minimap bright-disk arc voting, two-sided radial guide-line
    triangulation, straight-run ring-entry disappearance points, optional M-map anchors,
    nested containment clamping, and strict forward visual verification. Rounds lacking
    verified visual evidence are honestly omitted.
    """
    n = min(len(frames_96), len(track_points), len(vo_steps))
    if n == 0 or not ring_windows:
        return []

    pyr = MapAtlasPyramid.from_image(map_atlas_bgr)
    entry = resolve_map_calib(map_calib)
    known_r = get_known_ring_radii_norm(entry)
    if not known_r:
        return []

    if minimap_rotate is None:
        inferred_rot = next((s.minimap_rotate for s in vo_steps[:n] if s.minimap_rotate is not None), False)
        use_rot = bool(inferred_rot)
    else:
        use_rot = bool(minimap_rotate)

    eff_headings: list[float | None] = []
    for i in range(n):
        h_ext = headings_deg[i] if (headings_deg is not None and i < len(headings_deg)) else None
        h_vo = vo_steps[i].heading_deg
        eff_headings.append(float(h_ext) if h_ext is not None else (float(h_vo) if h_vo is not None else None))

    tiers_4k = list(entry.get("minimap_sz4k_tiers") or [664, 830])
    default_sz4k = float(tiers_4k[1] if len(tiers_4k) >= 2 else tiers_4k[0])
    anc_t = np.array([a.t for a in (anchors or []) if a.sz4k is not None and a.sz4k > 200.0], dtype=np.float64)
    anc_sz = np.array([a.sz4k for a in (anchors or []) if a.sz4k is not None and a.sz4k > 200.0], dtype=np.float64)
    if len(anc_t) > 1:
        order = np.argsort(anc_t)
        anc_t = anc_t[order]
        anc_sz = anc_sz[order]

    ang_s = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    cos_a = np.cos(ang_s)
    sin_a = np.sin(ang_s)
    grid_sz = 256
    tmp_line = np.zeros((grid_sz, grid_sz), dtype=np.uint8)
    grid_yy, grid_xx = np.mgrid[0:grid_sz, 0:grid_sz].astype(np.float32) / float(grid_sz - 1)

    results: list[ReconstructedSafeZone] = []
    prev_c: tuple[float, float] | None = None
    prev_r: float | None = None

    for win in sorted(ring_windows, key=lambda w: (w.round_idx, w.t_start)):
        r_n = known_r.get(int(win.round_idx))
        if r_n is None or r_n <= 0.0:
            continue

        t_lo = float(win.t_start) + 3.0
        t_hi = float(win.t_end) - 1.5
        if t_hi <= t_lo + 4.0:
            continue

        # 先确认本轮存在真实锁定轨点 杜绝整轮纯外推漂移段或切观战段误报 再按时间均匀分桶优先挑彩色关键帧
        locked_in_win = 0
        cand_idxs: list[int] = []
        for i in range(n):
            pt = track_points[i]
            if pt.minimap_xy is None or pt.minimap_state in ("lost", "skydive"):
                continue
            if not (t_lo <= pt.t <= t_hi):
                continue
            if frames_96[i] is None:
                continue
            if use_rot and eff_headings[i] is None:
                continue
            if pt.minimap_state == "locked":
                locked_in_win += 1
                cand_idxs.append(i)
            elif pt.minimap_conf >= 0.45:
                cand_idxs.append(i)
        if locked_in_win < 3:
            cand_idxs = []
        # 若提供了真实地图锚点且本轮窗口内外十五秒均无任何真实锚点 说明处于纯外推尾部 拒绝生成假圈
        if cand_idxs and len(anc_t) > 0 and not np.any((anc_t >= float(win.t_start) - 15.0) & (anc_t <= float(win.t_end) + 15.0)):
            cand_idxs = []

        if len(cand_idxs) > max_samples_per_round:
            edges = np.linspace(0, len(cand_idxs), max_samples_per_round + 1, dtype=int)
            picked: list[int] = []
            for b in range(max_samples_per_round):
                chunk = cand_idxs[int(edges[b]) : int(edges[b + 1])]
                if not chunk:
                    continue
                bgr_in_chunk = [idx for idx in chunk if _is_color_frame_fast(frames_96[idx])]
                picked.append(bgr_in_chunk[len(bgr_in_chunk) // 2] if bgr_in_chunk else chunk[len(chunk) // 2])
            sample_idxs = picked
        else:
            sample_idxs = cand_idxs

        rays: list[tuple[float, float, float, float, float, float, float]] = []
        ray_series: list[tuple[float, float, float, bool, float]] = []
        arc_pts_list: list[np.ndarray] = []
        snaps: list[tuple[float, float, float, np.ndarray, bool]] = []

        for idx in sample_idxs:
            pt = track_points[idx]
            if pt.minimap_xy is None:
                continue
            px, py = float(pt.minimap_xy[0]), float(pt.minimap_xy[1])
            sz4k = float(np.interp(pt.t, anc_t, anc_sz)) if len(anc_t) else default_sz4k
            mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
            if mm is None:
                continue
            hdg = eff_headings[idx] if use_rot else None
            if use_rot:
                if hdg is None:
                    continue
                mm = _derotate_any_96(mm, hdg)
            ag, ab = _sample_atlas_patch_96(pyr, px, py, sz4k, need_bgr=is_bgr)
            ang, sc, ratio, dg = detect_minimap_guide_ray(mm, ag, ab, is_rot=use_rot, heading_deg=hdg)
            thr_sc = 100.0 if is_bgr else 65.0
            has_ray = sc >= thr_sc and ratio >= 2.0
            ray_series.append((float(pt.t), px, py, has_ray, ang))
            if has_ray:
                rad = math.radians(ang)
                rays.append((px, py, math.sin(rad), -math.cos(rad), min(sc / 120.0, 5.0), ang, float(pt.t)))
            pts4, dg_sm = _extract_minimap_arc_votes(mm, dg, px, py, sz4k, r_n, use_rot)
            if len(pts4):
                arc_pts_list.append(pts4)
            snaps.append((px, py, sz4k, dg_sm, use_rot))

        all_arc = np.concatenate(arc_pts_list, axis=0) if arc_pts_list else np.empty((0, 4), dtype=np.float32)
        acc_arc = np.zeros((grid_sz, grid_sz), dtype=np.float32)
        if len(all_arc):
            gx_i = np.clip(np.rint(all_arc[:, 2] * (grid_sz - 1)).astype(np.int32), 0, grid_sz - 1)
            gy_i = np.clip(np.rint(all_arc[:, 3] * (grid_sz - 1)).astype(np.int32), 0, grid_sz - 1)
            np.add.at(acc_arc, (gy_i, gx_i), 1.0)
            k_s = 3 if r_n < 0.05 else 5
            acc_arc = cv2.GaussianBlur(acc_arc, (k_s, k_s), k_s * 0.3)

        acc_ray = np.zeros((grid_sz, grid_sz), dtype=np.float32)
        ray_span = 0.0
        if len(rays) >= 4:
            angs_r = np.array([r_item[5] for r_item in rays], dtype=np.float64)
            ray_span = float(np.max(np.abs(((angs_r - angs_r[0] + 180.0) % 360.0) - 180.0)))
            for px, py, ux, uy, w, _, _ in rays:
                x1 = int(round((px + max(r_n - 0.01, 0.01) * ux) * (grid_sz - 1)))
                y1 = int(round((py + max(r_n - 0.01, 0.01) * uy) * (grid_sz - 1)))
                x2 = int(round((px + 0.85 * ux) * (grid_sz - 1)))
                y2 = int(round((py + 0.85 * uy) * (grid_sz - 1)))
                tmp_line.fill(0)
                cv2.line(tmp_line, (x1, y1), (x2, y2), 1, thickness=3)
                acc_ray += tmp_line.astype(np.float32) * float(w)
            acc_ray = cv2.GaussianBlur(acc_ray, (5, 5), 1.2)

        valid_mask = np.ones((grid_sz, grid_sz), dtype=np.float32)
        max_nest_d: float | None = None
        if prev_c is not None and prev_r is not None and prev_r > r_n:
            max_nest_d = max(0.012, prev_r - r_n + 0.018)
            valid_mask = (np.hypot(grid_xx - prev_c[0], grid_yy - prev_c[1]) <= max_nest_d).astype(np.float32)

        a_m = acc_arc * valid_mask
        r_m = acc_ray * valid_mask
        arc_max = float(np.max(a_m))
        ray_max = float(np.max(r_m))

        cands: list[tuple[str, float, float]] = []
        # 注入本轮已观测到的高置信 M 键全图安全区锚点
        if fullmap_anchors:
            fm_hits: list[tuple[float, float, float]] = []
            for fa in fullmap_anchors:
                if fa.safe_zone is None or not (win.t_start <= fa.t <= win.t_end):
                    continue
                if abs(float(fa.safe_zone["r"]) - r_n) / max(r_n, 1e-6) <= 0.12:
                    fm_hits.append((float(fa.safe_zone["cx"]), float(fa.safe_zone["cy"]), float(fa.conf)))
            if fm_hits:
                ws = np.array([h[2] for h in fm_hits], dtype=np.float64)
                cx_fm = float(np.sum([h[0] * h[2] for h in fm_hits]) / max(float(ws.sum()), 1e-6))
                cy_fm = float(np.sum([h[1] * h[2] for h in fm_hits]) / max(float(ws.sum()), 1e-6))
                cands.append(("fullmap_2dof", cx_fm, cy_fm))

        if arc_max >= 1.5:
            _, _, _, al = cv2.minMaxLoc(a_m)
            cands.append(("minimap_arc", al[0] / float(grid_sz - 1), al[1] / float(grid_sz - 1)))
        if ray_max >= 5.0 and ray_span >= 12.0:
            _, _, _, rl = cv2.minMaxLoc(r_m)
            cands.append(("minimap_ray", rl[0] / float(grid_sz - 1), rl[1] / float(grid_sz - 1)))
        if arc_max >= 1.0 and ray_max >= 3.0:
            j_acc = 1.2 * (a_m / max(arc_max, 1e-6)) + 1.4 * (r_m / max(ray_max, 1e-6))
            _, _, _, jl = cv2.minMaxLoc(j_acc)
            cands.append(("minimap_joint", jl[0] / float(grid_sz - 1), jl[1] / float(grid_sz - 1)))

        # 直线跑毒进圈消失单点反推 连续检测到引导线后突然消失即视为跨过白圈圆周
        ray_run = 0
        for k in range(len(ray_series) - 2):
            t_k, px_k, py_k, hr_k, ang_k = ray_series[k]
            if hr_k:
                ray_run += 1
                t_n1, px_n1, py_n1, hr_n1, _ = ray_series[k + 1]
                t_n2, _, _, hr_n2, _ = ray_series[k + 2]
                if ray_run >= 3 and (not hr_n1) and (not hr_n2) and (t_n1 - t_k) <= 14.0 and (t_n2 - t_n1) <= 14.0:
                    rad_e = math.radians(ang_k)
                    cx_e = 0.5 * (px_k + px_n1) + r_n * math.sin(rad_e)
                    cy_e = 0.5 * (py_k + py_n1) - r_n * math.cos(rad_e)
                    if 0.0 <= cx_e <= 1.0 and 0.0 <= cy_e <= 1.0:
                        cands.append(("minimap_enter", cx_e, cy_e))
                    ray_run = 0
            else:
                ray_run = 0

        ver_snaps = snaps[:: max(1, len(snaps) // 32)] if snaps else []
        best_ver: tuple[float, ReconstructedSafeZone] | None = None

        for cname, cx0, cy0 in cands:
            cx, cy = float(cx0), float(cy0)
            if cname != "fullmap_2dof":
                for _ in range(4):
                    j_rows: list[np.ndarray] = []
                    r_rows: list[np.ndarray] = []
                    if len(all_arc):
                        d_v = np.hypot(all_arc[:, 2] - cx, all_arc[:, 3] - cy)
                        near = d_v <= max(0.016, r_n * 0.25)
                        if int(near.sum()) >= 12:
                            qx = all_arc[near, 0]
                            qy = all_arc[near, 1]
                            di = np.hypot(qx - cx, qy - cy)
                            ok_d = np.abs(di - r_n) <= 0.016
                            if int(ok_d.sum()) >= 12:
                                qx_k = qx[ok_d]
                                qy_k = qy[ok_d]
                                di_k = np.maximum(di[ok_d], 1e-6)
                                w_a = 1.0 / math.sqrt(len(qx_k))
                                j_rows.append(np.column_stack([-(qx_k - cx) / di_k, -(qy_k - cy) / di_k]) * w_a)
                                r_rows.append((di_k - r_n) * w_a)
                    if len(rays) >= 4:
                        for px, py, ux, uy, w, _, _ in rays:
                            proj = (cx - px) * ux + (cy - py) * uy
                            perp = -(cx - px) * uy + (cy - py) * ux
                            if proj >= r_n - 0.015 and abs(perp) <= 0.025:
                                wr = 0.30 * math.sqrt(w) / math.sqrt(len(rays))
                                j_rows.append(np.array([[-uy * wr, ux * wr]], dtype=np.float64))
                                r_rows.append(np.array([perp * wr], dtype=np.float64))
                    if not j_rows:
                        break
                    sol, _, _, _ = np.linalg.lstsq(np.vstack(j_rows), -np.concatenate(r_rows), rcond=None)
                    cx += float(np.clip(sol[0], -0.015, 0.015))
                    cy += float(np.clip(sol[1], -0.015, 0.015))
                    if prev_c is not None and max_nest_d is not None:
                        dn = math.hypot(cx - prev_c[0], cy - prev_c[1])
                        if dn > max_nest_d:
                            cx = prev_c[0] + (cx - prev_c[0]) * (max_nest_d / dn)
                            cy = prev_c[1] + (cy - prev_c[1]) * (max_nest_d / dn)

            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                continue

            ray_inl = 0
            for px, py, ux, uy, _, _, _ in rays:
                proj = (cx - px) * ux + (cy - py) * uy
                perp = abs(-(cx - px) * uy + (cy - py) * ux)
                ang_d = math.degrees(math.atan2(perp, max(proj, 1e-6)))
                if proj >= r_n - 0.015 and ang_d <= 8.0:
                    ray_inl += 1
            rfrac = ray_inl / max(len(rays), 1)
            # 射线否定权 当本轮存在多条高信噪比跑毒引导线时 严禁采纳与多数射线方向矛盾的假圆心
            if cname != "fullmap_2dof" and len(rays) >= 6 and rfrac < 0.45:
                continue

            circle_x = cx + r_n * cos_a
            circle_y = cy + r_n * sin_a
            steps_v: list[float] = []
            gf = 0
            vf = 0
            vis_ang = np.zeros(180, dtype=bool)
            for px_n, py_n, sz4k, dg_sm, ir in ver_snaps:
                npp = (sz4k / 4096.0) / 96.0
                ux_p = (circle_x - px_n) / npp + 47.5
                uy_p = (circle_y - py_n) / npp + 47.5
                inb = (ux_p >= 9) & (ux_p < 87) & (uy_p >= 9) & (uy_p < 87)
                if ir:
                    inb &= np.hypot(ux_p - 47.5, uy_p - 47.5) <= 38.0
                if int(inb.sum()) < 5:
                    continue
                vf += 1
                ix = np.clip(np.rint(ux_p[inb] - 4.0 * cos_a[inb]).astype(np.int32), 0, 95)
                iy = np.clip(np.rint(uy_p[inb] - 4.0 * sin_a[inb]).astype(np.int32), 0, 95)
                ox = np.clip(np.rint(ux_p[inb] + 4.0 * cos_a[inb]).astype(np.int32), 0, 95)
                oy = np.clip(np.rint(uy_p[inb] + 4.0 * sin_a[inb]).astype(np.int32), 0, 95)
                ms = float(np.median(dg_sm[iy, ix] - dg_sm[oy, ox]))
                steps_v.append(ms)
                if ms >= 12.0:
                    gf += 1
                    vis_ang |= inb
            mst = float(np.median(steps_v)) if steps_v else 0.0
            arc_deg = float(vis_ang.mean() * 360.0)
            min_arc_deg = 120.0 if r_n < 0.032 else 30.0
            arc_ok = gf >= 3 and mst >= 12.0 and (gf / max(vf, 1)) >= 0.35 and arc_deg >= min_arc_deg
            ray_ok = ray_inl >= 6 and rfrac >= 0.60 and ray_span >= 14.0
            joint_ok = gf >= 2 and mst >= 11.0 and ray_inl >= 5 and rfrac >= 0.50
            enter_ok = cname == "minimap_enter" and gf >= 2 and mst >= 11.0 and ray_inl >= 3 and rfrac >= 0.55
            fm_ok = cname == "fullmap_2dof"
            if not (arc_ok or ray_ok or joint_ok or enter_ok or fm_ok):
                continue

            vsc = (
                (10000.0 if fm_ok else 0.0)
                + gf * max(mst, 0.0) * (1.0 + arc_deg / 180.0)
                + ray_inl * 25.0 * rfrac
            )
            conf_est = min(
                0.98,
                0.92
                if fm_ok
                else max(
                    min(0.92, 0.45 + 0.012 * gf * max(mst, 0.0) / 10.0),
                    min(0.88, 0.40 + 0.45 * rfrac * min(ray_inl / 12.0, 1.0)),
                ),
            )
            cand_obj = ReconstructedSafeZone(
                round_idx=int(win.round_idx),
                t_start=round(float(win.t_start), 3),
                t_end=round(float(win.t_end), 3),
                cx=round(cx, 5),
                cy=round(cy, 5),
                r=round(float(r_n), 5),
                source=cname,
                conf=round(float(conf_est), 4),
                arc_frames=int(gf),
                ray_inliers=int(ray_inl),
            )
            if best_ver is None or vsc > best_ver[0]:
                best_ver = (vsc, cand_obj)

        if best_ver is not None:
            chosen = best_ver[1]
            results.append(chosen)
            prev_c = (chosen.cx, chosen.cy)
            prev_r = chosen.r

    return results


def attach_safe_zones_to_track(
    track_points: Sequence[MapTrackPoint],
    safe_zones: Sequence[ReconstructedSafeZone],
    *,
    overwrite_existing: bool = False,
) -> list[MapTrackPoint]:
    """Attach reconstructed per-round safe zones onto matching MapTrackPoint timestamps."""
    if not track_points:
        return []
    if not safe_zones:
        return list(track_points)
    out: list[MapTrackPoint] = []
    for pt in track_points:
        if pt.safe_zone is not None and not overwrite_existing:
            out.append(pt)
            continue
        matched = None
        for sz in safe_zones:
            if sz.t_start <= pt.t <= sz.t_end:
                matched = sz
                break
        if matched is None:
            out.append(pt)
        else:
            out.append(
                MapTrackPoint(
                    t=pt.t,
                    segment_id=pt.segment_id,
                    minimap_xy=pt.minimap_xy,
                    minimap_conf=pt.minimap_conf,
                    minimap_state=pt.minimap_state,
                    safe_zone=matched.to_safe_zone_dict(),
                )
            )
    return out
