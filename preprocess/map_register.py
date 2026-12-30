"""Zero-PyTorch pure-CV map registration and absolute [0, 1] trajectory closure.

Implements the four post-match absolute localization primitives:
1. is_fullmap_open / crop_fullmap_512: lightweight in-match M full-screen map
   detector and 512x512 square map cropper immune to Tab inventory false positives.
2. extract_fullmap_anchor: registers unzoomed or scroll-zoomed M frames onto a
   reference map atlas (4096x4096 PNG or 2048x2048 WebP) and extracts player_xy,
   teammates_xy, and white safe_zone circle in normalized [0, 1] coordinates.
3. register_vo_mosaic_to_map: no-M cold-start and periodic re-anchoring using
   multi-scale masked NCC over 96x96 minimap keyframes with VO-displacement
   RANSAC consensus, supporting both fixed-north and heading-up rotating minimaps
   as well as automatic minimap zoom changes in late rings.
4. fuse_vo_and_anchors: uncertainty-weighted bidirectional anchor-pinned smoother
   converting relative VoStep chains into absolute [0, 1] minimap_xy trajectories
   with explicit four-state status (skydive / locked / estimated / lost).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .inmatch_cropper import has_minimap_frame, resolve_bars
from .minimap_vo import VoStep, decode_minimap_frame_96, derotate_minimap_96

DEFAULT_CALIB_PATH = Path(__file__).resolve().parent.parent / "config" / "map_calibration.json"
FULLMAP_CROP_SIZE = 512
FULLMAP_FOOTER_Y = 0.935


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


class MapAtlasPyramid:
    """Reusable multi-resolution atlas cache for fast post-match registration."""

    def __init__(
        self,
        bgr_256: np.ndarray,
        bgr_512: np.ndarray,
        bgr_1024: np.ndarray,
        gray_512: np.ndarray,
        gray_1024: np.ndarray,
    ) -> None:
        self.bgr_256 = bgr_256
        self.bgr_512 = bgr_512
        self.bgr_1024 = bgr_1024
        self.gray_512 = gray_512
        self.gray_1024 = gray_1024

    @classmethod
    def from_image(cls, atlas_input: np.ndarray | str | Path | "MapAtlasPyramid") -> "MapAtlasPyramid":
        if isinstance(atlas_input, MapAtlasPyramid):
            return atlas_input
        if isinstance(atlas_input, (str, Path)):
            img = cv2.imread(str(atlas_input), cv2.IMREAD_UNCHANGED)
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
        return cls(bgr_256=bgr_256, bgr_512=bgr_512, bgr_1024=bgr_1024, gray_512=gray_512, gray_1024=gray_1024)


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
                if str(entry.get("map_code") or "").lower() == mk or str(entry.get("map_name") or "").lower() == mk:
                    return entry
        return {}
    return calib_or_entry


def _active_game_rect(frame_bgr: np.ndarray, *, aspect: str | float | None = None, bars: Any = "auto") -> tuple[int, int, int, int]:
    h, w = frame_bgr.shape[:2]
    _, resolved = resolve_bars(frame_bgr, aspect=aspect, bars=bars)
    if resolved is None:
        return 0, 0, w, h
    bl, br, bt, bb = resolved
    x0 = max(0, min(w - 1, int(round(bl * w))))
    x1 = max(x0 + 1, min(w, int(round((1.0 - br) * w))))
    y0 = max(0, min(h - 1, int(round(bt * h))))
    y1 = max(y0 + 1, min(h, int(round((1.0 - bb) * h))))
    return x0, y0, x1 - x0, y1 - y0


def is_fullmap_open(
    frame_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: Any = "auto",
) -> bool:
    """Detect whether the player currently has the M full-screen tactical map open.

    Combines four fast visual cues (<0.3 ms on 1080p) that cleanly reject normal
    gameplay frames, Tab inventory screens, and dark loading/summary pages:
    1. Top-left HUD minimap frame is absent.
    2. Full-width pitch-black hotkey footer strip exists at y in [0.945, 0.992]
       with crisp white hotkey glyphs (2%-25% pixels > 160).
    3. Center map square has dark-to-medium map texture without bright Tab UI cards.
    4. No bright red/green top-banner or solid black loading screen.
    """
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return False
    mm_ok, _ = has_minimap_frame(frame_bgr, aspect=aspect, bars=bars)
    if mm_ok:
        return False

    x0, y0, gw, gh = _active_game_rect(frame_bgr, aspect=aspect, bars=bars)
    if gw < 160 or gh < 120:
        return False
    active = frame_bgr[y0 : y0 + gh, x0 : x0 + gw]
    gray = cv2.cvtColor(active, cv2.COLOR_BGR2GRAY) if active.ndim == 3 else active

    # 校验底部全宽纯黑按键提示栏 背景极暗且含少量明亮白色按键文字
    by0 = int(round(gh * 0.945))
    by1 = max(by0 + 2, int(round(gh * 0.992)))
    bx0 = int(round(gw * 0.12))
    bx1 = max(bx0 + 4, int(round(gw * 0.88)))
    bot = gray[by0:by1:2, bx0:bx1:2]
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

    # 校验中央地图方框纹理 排除纯黑过场与含大面积高亮卡片的背包界面
    sq = int(round(gh * FULLMAP_FOOTER_Y))
    cx = gw // 2
    mx0 = max(0, cx - sq // 2)
    mx1 = min(gw, cx + sq // 2)
    my0 = int(round(sq * 0.08))
    my1 = int(round(sq * 0.92))
    mid = gray[my0:my1:4, mx0:mx1:4]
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

    return True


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
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    tail_start = int(round(h * 0.90))
    row_p50 = np.median(gray[tail_start:, :], axis=1)
    # 若底部存在连续极暗按键条则裁到按键条上方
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
        overlay = (gray > 165) | ((hsv[:, :, 1] > 135) & (hsv[:, :, 2] > 95))
    else:
        gray = img
        overlay = gray > 165
    k_sz = 5 if min(h, w) >= 64 else 3
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    overlay = cv2.dilate(overlay.astype(np.uint8), k) > 0
    mask = (~overlay).astype(np.uint8)
    # 屏蔽旋转小地图旋正产生的黑边零像素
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


def _masked_ncc_map(
    atlas_arr: np.ndarray,
    tpl_arr: np.ndarray,
    mask_u8: np.ndarray,
) -> np.ndarray | None:
    """Compute masked zero-mean NCC response map across 1 (gray) or 3 (BGR) channels."""
    if atlas_arr.shape[0] < tpl_arr.shape[0] or atlas_arr.shape[1] < tpl_arr.shape[1]:
        return None
    m = mask_u8.astype(np.float32)
    msum = float(m.sum())
    if msum < 32.0:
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


def _top_k_peaks(ncc_map: np.ndarray, tw: int, th: int, *, k: int = 3, min_sep: int = 24) -> list[tuple[float, float, float]]:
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


def _detect_fullmap_arrows(
    map_bgr: np.ndarray,
    viewport_norm: tuple[float, float, float, float],
    *,
    prior_xy: tuple[float, float] | None = None,
) -> tuple[tuple[float, float] | None, list[tuple[float, float]]]:
    """Extract local player and teammate normalized [0, 1] positions from a registered M-map crop."""
    h, w = map_bgr.shape[:2]
    ax0, ay0, ax1, ay1 = viewport_norm
    hsv = cv2.cvtColor(map_bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 筛选高饱和高亮紧凑箭头色块 分为本地玩家黄绿色与队友青蓝绿橙色两类
    lime_mask = (hh >= 25) & (hh <= 54) & (ss >= 145) & (vv >= 150)
    cyan_mask = (hh >= 78) & (hh <= 108) & (ss >= 145) & (vv >= 145)
    scale_area = (h * w) / (512.0 * 512.0)
    min_area = max(8.0, 12.0 * scale_area)
    max_area = max(120.0, 260.0 * scale_area)

    def extract_blobs(mask_bool: np.ndarray, kind: str) -> list[dict[str, Any]]:
        u8 = mask_bool.astype(np.uint8) * 255
        n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(u8, connectivity=8)
        out = []
        for idx in range(1, n_lbl):
            area = float(stats[idx, cv2.CC_STAT_AREA])
            bw = float(stats[idx, cv2.CC_STAT_WIDTH])
            bh = float(stats[idx, cv2.CC_STAT_HEIGHT])
            if not (min_area <= area <= max_area):
                continue
            # 排除细长指引线或大块绿色下轮毒圈弧段 箭头包围盒接近紧凑三角形
            aspect_r = max(bw, bh) / max(min(bw, bh), 1.0)
            fill_r = area / max(bw * bh, 1.0)
            if aspect_r > 2.8 or fill_r < 0.22 or max(bw, bh) > 36.0 * math.sqrt(scale_area):
                continue
            cx_px, cy_px = float(cents[idx, 0]), float(cents[idx, 1])
            nx = ax0 + (cx_px / float(w)) * (ax1 - ax0)
            ny = ay0 + (cy_px / float(h)) * (ay1 - ay0)
            if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                continue
            # 采样箭头内部最大亮度用于排序
            x_b = int(stats[idx, cv2.CC_STAT_LEFT])
            y_b = int(stats[idx, cv2.CC_STAT_TOP])
            peak_v = float(vv[y_b : y_b + int(bh), x_b : x_b + int(bw)].max())
            out.append({"xy": (nx, ny), "kind": kind, "area": area, "peak_v": peak_v})
        return out

    cands = extract_blobs(lime_mask, "lime") + extract_blobs(cyan_mask, "cyan")
    if not cands:
        return None, []

    # 优先选靠近先验坐标的箭头 无先验时优先选最紧凑明亮的黄绿色箭头作为本人
    if prior_xy is not None:
        cands.sort(key=lambda c: math.hypot(c["xy"][0] - prior_xy[0], c["xy"][1] - prior_xy[1]))
        player_xy = cands[0]["xy"]
    else:
        lime_c = [c for c in cands if c["kind"] == "lime"]
        if lime_c:
            lime_c.sort(key=lambda c: (-c["peak_v"], -c["area"]))
            player_xy = lime_c[0]["xy"]
        else:
            cands.sort(key=lambda c: (-c["peak_v"], -c["area"]))
            player_xy = cands[0]["xy"]

    teammates: list[tuple[float, float]] = []
    for c in cands:
        if c["xy"] == player_xy:
            continue
        if math.hypot(c["xy"][0] - player_xy[0], c["xy"][1] - player_xy[1]) < 0.002:
            continue
        teammates.append(c["xy"])
        if len(teammates) >= 2:
            break
    return player_xy, teammates


def _extract_fullmap_safe_zone(
    map_bgr: np.ndarray,
    viewport_norm: tuple[float, float, float, float],
    pyr: MapAtlasPyramid,
) -> dict[str, float] | None:
    """Detect the safe-zone circle on an M-map viewport using reference-atlas subtraction + RANSAC."""
    h, w = map_bgr.shape[:2]
    ax0, ay0, ax1, ay1 = viewport_norm
    view_span_x = ax1 - ax0
    view_span_y = ay1 - ay0
    if view_span_x <= 0.05 or view_span_y <= 0.05:
        return None

    # 统一在 256 尺度上与纯净参考底图做差分 彻底消除地形与建筑边缘干扰 只留安全区亮盘边界
    work_sz = 256
    sc_w = work_sz / float(max(h, w))
    ww = max(64, int(round(w * sc_w)))
    wh = max(64, int(round(h * sc_w)))
    wbgr = cv2.resize(map_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
    wgray = cv2.cvtColor(wbgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    whsv = cv2.cvtColor(wbgr, cv2.COLOR_BGR2HSV)

    # 从 512 灰度底图精确裁出对应视口并对齐尺寸
    cx0 = int(round(np.clip(ax0, 0.0, 1.0) * 512.0))
    cy0 = int(round(np.clip(ay0, 0.0, 1.0) * 512.0))
    cx1 = max(cx0 + 4, int(round(np.clip(ax1, 0.0, 1.0) * 512.0)))
    cy1 = max(cy0 + 4, int(round(np.clip(ay1, 0.0, 1.0) * 512.0)))
    atlas_crop = cv2.resize(pyr.gray_512[cy0:cy1, cx0:cx1], (ww, wh), interpolation=cv2.INTER_AREA)

    # 差分图上屏蔽高亮十字准星线与高饱和图标
    delta = wgray - atlas_crop
    white_line = ((wgray >= 155) & (whsv[:, :, 1] <= 42)).astype(np.uint8)
    valid_px = np.ones((wh, ww), dtype=np.uint8)
    for ry in np.where(white_line.mean(axis=1) > 0.35)[0]:
        valid_px[max(0, ry - 3) : min(wh, ry + 4), :] = 0
    for cx in np.where(white_line.mean(axis=0) > 0.35)[0]:
        valid_px[:, max(0, cx - 3) : min(ww, cx + 4)] = 0
    # 用中值平滑压制细小图标文字 保留大尺度安全区亮暗阶跃边缘
    delta_clean = delta.copy()
    delta_med = cv2.medianBlur(np.clip(delta + 128.0, 0, 255).astype(np.uint8), 7).astype(np.float32) - 128.0
    delta_smooth = cv2.GaussianBlur(delta_med, (5, 5), 1.2)

    gx = cv2.Sobel(delta_smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(delta_smooth, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    # 屏蔽地图边缘与低梯度平坦区 提取安全区阶跃边缘候选点
    gmag[:6, :] = 0
    gmag[-6:, :] = 0
    gmag[:, :6] = 0
    gmag[:, -6:] = 0
    gmag[valid_px == 0] = 0

    thr = max(14.0, float(np.percentile(gmag[gmag > 0], 88)) if int((gmag > 0).sum()) > 100 else 18.0)
    edge_mask = (gmag >= thr).astype(np.uint8)
    ys, xs = np.nonzero(edge_mask)
    if len(xs) < 40:
        return None
    if len(xs) > 900:
        step = max(1, len(xs) // 900)
        xs = xs[::step]
        ys = ys[::step]
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)

    r_min_px = max(20.0, 0.036 / view_span_x * ww)
    r_max_px = min(float(max(wh, ww)) * 1.15, 0.38 / view_span_x * ww)
    if r_min_px >= r_max_px:
        return None

    rng = np.random.default_rng(2026)
    n_pts = len(pts)
    best_score = 0.0
    best_circle: tuple[float, float, float] | None = None

    edge_lut = cv2.dilate(edge_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    angles_sample = np.linspace(0.0, 2.0 * math.pi, 160, endpoint=False)
    cos_a = np.cos(angles_sample)
    sin_a = np.sin(angles_sample)

    for _ in range(1200):
        i, j, k = rng.choice(n_pts, 3, replace=False)
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        x3, y3 = pts[k]
        if math.hypot(x2 - x1, y2 - y1) < r_min_px * 0.40 or math.hypot(x3 - x2, y3 - y2) < r_min_px * 0.40:
            continue
        d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        if abs(d) < 1e-3:
            continue
        ux = (
            (x1 * x1 + y1 * y1) * (y2 - y3)
            + (x2 * x2 + y2 * y2) * (y3 - y1)
            + (x3 * x3 + y3 * y3) * (y1 - y2)
        ) / d
        uy = (
            (x1 * x1 + y1 * y1) * (x3 - x2)
            + (x2 * x2 + y2 * y2) * (x1 - x3)
            + (x3 * x3 + y3 * y3) * (x2 - x1)
        ) / d
        rad = math.hypot(x1 - ux, y1 - uy)
        if not (r_min_px <= rad <= r_max_px):
            continue
        if not (-ww * 0.45 <= ux <= ww * 1.45 and -wh * 0.45 <= uy <= wh * 1.45):
            continue

        sx = np.rint(ux + rad * cos_a).astype(np.int32)
        sy = np.rint(uy + rad * sin_a).astype(np.int32)
        inb = (sx >= 6) & (sx < ww - 6) & (sy >= 6) & (sy < wh - 6)
        vis_n = int(inb.sum())
        if vis_n < 36:
            continue
        hits = int(edge_lut[sy[inb], sx[inb]].sum())
        cov = hits / float(vis_n)
        if cov < 0.42:
            continue
        # 校验差分图上圆周内外亮度阶跃 安全区内部应显著亮于外部
        in_x = np.clip(np.rint(ux + max(rad - 7.0, 2.0) * cos_a[inb]).astype(np.int32), 0, ww - 1)
        in_y = np.clip(np.rint(uy + max(rad - 7.0, 2.0) * sin_a[inb]).astype(np.int32), 0, wh - 1)
        out_x = np.clip(np.rint(ux + (rad + 7.0) * cos_a[inb]).astype(np.int32), 0, ww - 1)
        out_y = np.clip(np.rint(uy + (rad + 7.0) * sin_a[inb]).astype(np.int32), 0, wh - 1)
        step_io = float(np.median(delta_smooth[in_y, in_x] - delta_smooth[out_y, out_x]))
        if step_io < 10.0:
            continue
        # 校验梯度方向指向圆心 确认是内亮外暗的圆盘边界
        rad_gx = gx[sy[inb], sx[inb]]
        rad_gy = gy[sy[inb], sx[inb]]
        radial_dot = -(rad_gx * cos_a[inb] + rad_gy * sin_a[inb])
        if float(np.mean(radial_dot > 6.0)) < 0.42:
            continue
        score = cov * (vis_n ** 0.55) * min(step_io, 45.0)
        if score > best_score:
            best_score = score
            best_circle = (ux, uy, rad)

    if best_circle is None:
        return None

    # 用内点最小二乘精化圆心与半径
    ux, uy, rad = best_circle
    dists = np.hypot(pts[:, 0] - ux, pts[:, 1] - uy)
    inl = np.abs(dists - rad) <= 3.0
    if int(inl.sum()) >= 20:
        ip = pts[inl]
        A = np.column_stack([2.0 * ip[:, 0], 2.0 * ip[:, 1], np.ones(len(ip))])
        b_vec = ip[:, 0] ** 2 + ip[:, 1] ** 2
        sol, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
        rx = float(sol[0])
        ry = float(sol[1])
        rr = float(math.sqrt(max(sol[2] + rx * rx + ry * ry, 1.0)))
        if r_min_px <= rr <= r_max_px and math.hypot(rx - ux, ry - uy) <= 8.0:
            ux, uy, rad = rx, ry, rr

    cx_n = ax0 + (ux / float(ww)) * view_span_x
    cy_n = ay0 + (uy / float(wh)) * view_span_y
    r_n = (rad / float(ww)) * view_span_x
    if not (0.0 <= cx_n <= 1.0 and 0.0 <= cy_n <= 1.0 and 0.032 <= r_n <= 0.40):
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

    # 第一步在 256 缩略底图上极速粗搜视口缩放比例 覆盖未缩放全图到 4 倍滚轮放大
    best_c = (0.0, 0, 0.0, 0.0)
    aspect_hw = mh / float(mw)
    widths_256 = list(range(64, 257, 12))
    if 256 not in widths_256:
        widths_256.append(256)
    for w2 in widths_256:
        h2 = int(round(w2 * aspect_hw))
        if h2 < 32 or h2 > 256 or w2 > 256:
            continue
        r_sq = cv2.resize(map_sq, (w2, h2), interpolation=cv2.INTER_AREA)
        m_sq = _build_terrain_mask(r_sq, mask_center_frac=0.0, border_frac=0.03)
        ncc_map = _masked_ncc_map(pyr.bgr_256, r_sq, m_sq)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best_c[0]:
            cx, cy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), w2, h2)
            best_c = (float(mv), w2, cx, cy)

    if best_c[0] < min_reg_ncc * 0.80 or best_c[1] <= 0:
        return None

    # 第二步在 512 底图局部窗口精化视口尺寸与中心位置
    w5_c = best_c[1] * 2
    cx5_est = best_c[2] * 2.0
    cy5_est = best_c[3] * 2.0
    best_5 = (0.0, w5_c, int(round(w5_c * aspect_hw)), cx5_est, cy5_est)
    pad_5 = 24
    for w5 in range(max(112, w5_c - 24), min(512, w5_c + 25), 6):
        h5 = int(round(w5 * aspect_hw))
        if h5 < 60 or h5 > 512:
            continue
        x0 = max(0, int(round(cx5_est - w5 / 2.0 - pad_5)))
        y0 = max(0, int(round(cy5_est - h5 / 2.0 - pad_5)))
        x1 = min(512, int(round(cx5_est + w5 / 2.0 + pad_5)))
        y1 = min(512, int(round(cy5_est + h5 / 2.0 + pad_5)))
        roi = pyr.bgr_512[y0:y1, x0:x1]
        if roi.shape[0] < h5 or roi.shape[1] < w5:
            continue
        r_sq = cv2.resize(map_sq, (w5, h5), interpolation=cv2.INTER_AREA)
        m_sq = _build_terrain_mask(r_sq, mask_center_frac=0.0, border_frac=0.03)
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

    player_xy, teammates_xy = _detect_fullmap_arrows(map_sq, viewport, prior_xy=prior_xy)
    safe_zone = _extract_fullmap_safe_zone(map_sq, viewport, pyr)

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


def _match_minimap_global_512(
    mm_96: np.ndarray,
    is_bgr: bool,
    pyr: MapAtlasPyramid,
    sz512_cands: Sequence[int],
    *,
    top_k: int = 3,
) -> list[tuple[float, float, float, int]]:
    """Return top-k (ncc, cx512, cy512, sz512) global peaks across scale tiers."""
    all_cands: list[tuple[float, float, float, int]] = []
    atlas_ref = pyr.bgr_512 if is_bgr else pyr.gray_512
    for sz in sz512_cands:
        if sz < 32 or sz > 200:
            continue
        interp = cv2.INTER_AREA if sz <= 96 else cv2.INTER_LINEAR
        mm_r = cv2.resize(mm_96, (sz, sz), interpolation=interp)
        mask = _build_terrain_mask(mm_r, mask_center_frac=0.14, border_frac=0.05, circular_outer=True)
        ncc_map = _masked_ncc_map(atlas_ref, mm_r, mask)
        if ncc_map is None:
            continue
        for val, cx, cy in _top_k_peaks(ncc_map, sz, sz, k=top_k, min_sep=22):
            all_cands.append((val, cx, cy, int(sz)))
    all_cands.sort(key=lambda r: -r[0])
    # 按空间距离去重 保留不重叠的前 k 个候选位置
    kept: list[tuple[float, float, float, int]] = []
    for cand in all_cands:
        if all(math.hypot(cand[1] - p[1], cand[2] - p[2]) >= 18.0 for p in kept):
            kept.append(cand)
            if len(kept) >= top_k:
                break
    return kept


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
) -> tuple[float, float, float, float]:
    """Refine minimap match on 1024x1024 atlas returning (ncc, nx, ny, sz4k)."""
    atlas_ref = pyr.bgr_1024 if is_bgr else pyr.gray_1024
    sz1k_c = int(round(sz512_est * 2))
    cx1k_est = cx512 * 2.0
    cy1k_est = cy512 * 2.0
    sz_list = [max(56, sz1k_c - 6), sz1k_c, min(320, sz1k_c + 6)] if sweep_scale else [sz1k_c]
    best = (0.0, cx1k_est / 1024.0, cy1k_est / 1024.0, float(sz1k_c * 4))

    for sz1k in sz_list:
        x0 = max(0, int(round(cx1k_est - sz1k / 2.0 - pad_1k)))
        y0 = max(0, int(round(cy1k_est - sz1k / 2.0 - pad_1k)))
        x1 = min(1024, int(round(cx1k_est + sz1k / 2.0 + pad_1k)))
        y1 = min(1024, int(round(cy1k_est + sz1k / 2.0 + pad_1k)))
        roi = atlas_ref[y0:y1, x0:x1]
        if roi.shape[0] <= sz1k + 2 or roi.shape[1] <= sz1k + 2:
            continue
        interp = cv2.INTER_AREA if sz1k <= 96 else cv2.INTER_LINEAR
        mm_r = cv2.resize(mm_96, (sz1k, sz1k), interpolation=interp)
        mask = _build_terrain_mask(mm_r, mask_center_frac=0.14, border_frac=0.05, circular_outer=True)
        ncc_map = _masked_ncc_map(roi, mm_r, mask)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best[0]:
            lcx, lcy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), sz1k, sz1k)
            best = (float(mv), (x0 + lcx) / 1024.0, (y0 + lcy) / 1024.0, float(sz1k * 4))
    return best


def _prune_outlier_anchors(
    anchors: Sequence[MapAnchor],
    vo_steps: Sequence[VoStep],
    norm_per_px96: float,
) -> list[MapAnchor]:
    """Keep the highest-weight temporally consistent anchor chain via VO displacement + speed DAG."""
    if len(anchors) <= 2:
        return list(anchors)
    ordered = sorted(anchors, key=lambda a: a.t)
    m = len(ordered)
    # 用最长加权有向无环链找出严格符合物理速度与 VO 位移一致性的锚点序列
    dp = [a.conf for a in ordered]
    parent = [-1] * m

    for j in range(m):
        aj = ordered[j]
        for i in range(j):
            ai = ordered[i]
            dt = max(aj.t - ai.t, 0.5)
            d_map = math.hypot(aj.xy[0] - ai.xy[0], aj.xy[1] - ai.xy[1])
            # 最高允许归一化速度约每秒 41 米 拦截跨区瞬移假峰
            if d_map > 0.018 * dt + 0.018:
                continue
            if ai.frame_idx is not None and aj.frame_idx is not None:
                va = vo_steps[ai.frame_idx]
                vb = vo_steps[aj.frame_idx]
                dvo_x = (vb.cum_x_px - va.cum_x_px) * norm_per_px96
                dvo_y = (vb.cum_y_px - va.cum_y_px) * norm_per_px96
                dvo_mag = math.hypot(dvo_x, dvo_y)
                err = math.hypot((aj.xy[0] - ai.xy[0]) - dvo_x, (aj.xy[1] - ai.xy[1]) - dvo_y)
                tol = max(0.028, 0.42 * dvo_mag + 0.00014 * dt)
                if err > tol:
                    continue
            cand = dp[i] + aj.conf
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


def register_vo_mosaic_to_map(
    frames_96: Sequence[np.ndarray | bytes | bytearray | memoryview | None],
    vo_steps: Sequence[VoStep],
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid,
    map_calib: dict[str, Any] | None = None,
    *,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool = False,
    max_anchors: int = 16,
    local_refine_interval_sec: float = 35.0,
) -> list[MapAnchor]:
    """Cold-start global map localization from 96x96 minimap keyframes + VO displacement consensus.

    Works with zero M-map presses on both 96x96 grayscale and BGR frame buffers,
    handling fixed-north or heading-up rotating minimaps and late-ring auto-zoom.
    """
    n = min(len(frames_96), len(vo_steps))
    if n == 0:
        return []
    pyr = MapAtlasPyramid.from_image(map_atlas_bgr)
    entry = resolve_map_calib(map_calib)

    # 读取该地图先验小地图缩放档位 同时兼容常规档与决赛圈自动放大档
    tiers_4k = list(entry.get("minimap_sz4k_tiers") or [664, 830])
    late_tiers_4k = list(entry.get("minimap_late_ring_sz4k_tiers") or [384, 512])
    primary_sz512 = sorted({max(36, int(round(s / 8.0))) for s in tiers_4k[:2]})
    all_sz512 = sorted({max(36, int(round(s / 8.0))) for s in (tiers_4k + late_tiers_4k)})

    # 按 segment_id 分段独立配准 绝不跨复活段强行连线
    by_seg: dict[int, list[int]] = {}
    for i in range(n):
        by_seg.setdefault(int(vo_steps[i].segment_id), []).append(i)

    final_anchors: list[MapAnchor] = []
    for seg_id, idxs in by_seg.items():
        if not idxs:
            continue
        # 挑选分布均匀且 VO 锁定良好的关键帧 旋转模式额外要求具备有效朝向
        valid_idxs = [
            i
            for i in idxs
            if frames_96[i] is not None
            and vo_steps[i].state in ("locked", "init")
            and (not minimap_rotate or (headings_deg is not None and i < len(headings_deg) and headings_deg[i] is not None))
        ]
        if not valid_idxs:
            valid_idxs = [i for i in idxs if frames_96[i] is not None]
        if not valid_idxs:
            continue

        k_global = min(max(4, int(max_anchors)), len(valid_idxs))
        pick_pos = np.linspace(0, len(valid_idxs) - 1, k_global, dtype=int)
        kf_idxs = sorted({valid_idxs[int(p)] for p in pick_pos})

        # 为每个关键帧计算前 3 个全局候选峰值
        kf_cands: list[tuple[int, np.ndarray, bool, list[tuple[float, float, float, int]]]] = []
        for idx in kf_idxs:
            mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
            if mm is None:
                continue
            if minimap_rotate:
                hdg = headings_deg[idx] if (headings_deg is not None and idx < len(headings_deg)) else None
                if hdg is None:
                    continue
                mm = _derotate_any_96(mm, float(hdg))
            cands = _match_minimap_global_512(mm, is_bgr, pyr, primary_sz512, top_k=3)
            # 若常规档得分偏低 则补充决赛圈小视野档位重搜
            if not cands or cands[0][0] < 0.50:
                late_cands = _match_minimap_global_512(mm, is_bgr, pyr, all_sz512, top_k=3)
                if late_cands and (not cands or late_cands[0][0] > cands[0][0] + 0.04):
                    cands = late_cands
            if cands and cands[0][0] >= 0.36:
                kf_cands.append((idx, mm, is_bgr, cands))

        if not kf_cands:
            continue

        # 用 VO 相对位移做跨帧一致性 RANSAC 投票 剔除误匹配与水印假峰
        best_chain: list[tuple[int, tuple[float, float, float, int], np.ndarray, bool]] = []
        best_score = -1.0

        for a_pos, (ia, mma, bgra, ca_list) in enumerate(kf_cands):
            va = vo_steps[ia]
            for ca in ca_list:
                if ca[0] < 0.40:
                    continue
                sz512_a = ca[3]
                px512_per_px96 = sz512_a / 96.0
                chain = [(ia, ca, mma, bgra)]
                score_sum = ca[0]
                for b_pos, (ib, mmb, bgrb, cb_list) in enumerate(kf_cands):
                    if b_pos == a_pos:
                        continue
                    vb = vo_steps[ib]
                    dvo_x = (vb.cum_x_px - va.cum_x_px) * px512_per_px96
                    dvo_y = (vb.cum_y_px - va.cum_y_px) * px512_per_px96
                    pred_x = ca[1] + dvo_x
                    pred_y = ca[2] + dvo_y
                    dt_ab = abs(vb.t - va.t)
                    dvo_mag = math.hypot(dvo_x, dvo_y)
                    # 允许里程计长期漂移及缩放微差 同时把错误跨区假峰拦在门外
                    tol = max(16.0, 0.28 * dvo_mag + 0.015 * dt_ab)
                    best_cb = None
                    best_cb_val = -1.0
                    for cb in cb_list:
                        if cb[0] < 0.38:
                            continue
                        err = math.hypot(cb[1] - pred_x, cb[2] - pred_y)
                        if err <= tol:
                            w_val = cb[0] * (1.0 - 0.35 * (err / tol))
                            if w_val > best_cb_val:
                                best_cb_val = w_val
                                best_cb = cb
                    if best_cb is not None:
                        chain.append((ib, best_cb, mmb, bgrb))
                        score_sum += best_cb_val
                if score_sum > best_score:
                    best_score = score_sum
                    best_chain = chain

        # 至少需要 2 个互相印证的关键帧 或单帧极高置信度且明显领先次峰
        accepted_global: dict[int, MapAnchor] = {}
        if len(best_chain) >= 2:
            for idx, cand, mm, is_bgr in sorted(best_chain, key=lambda r: r[0]):
                conf, nx, ny, sz4k = _refine_minimap_1024(mm, is_bgr, pyr, cand[1], cand[2], cand[3], pad_1k=28, sweep_scale=True)
                if conf >= 0.42:
                    accepted_global[idx] = MapAnchor(
                        t=float(vo_steps[idx].t),
                        segment_id=seg_id,
                        xy=(round(nx, 5), round(ny, 5)),
                        conf=round(conf, 4),
                        source="minimap_global",
                        frame_idx=idx,
                        sz4k=round(sz4k, 1),
                    )
        elif len(kf_cands) > 0:
            # 单帧高置信度兜底 需满足主峰显著高于次峰
            best_single = max(kf_cands, key=lambda r: r[3][0][0])
            idx, mm, is_bgr, clist = best_single
            margin = clist[0][0] - (clist[1][0] if len(clist) > 1 else 0.0)
            if clist[0][0] >= 0.68 and margin >= 0.08:
                conf, nx, ny, sz4k = _refine_minimap_1024(mm, is_bgr, pyr, clist[0][1], clist[0][2], clist[0][3], pad_1k=28, sweep_scale=True)
                if conf >= 0.65:
                    accepted_global[idx] = MapAnchor(
                        t=float(vo_steps[idx].t),
                        segment_id=seg_id,
                        xy=(round(nx, 5), round(ny, 5)),
                        conf=round(conf, 4),
                        source="minimap_global",
                        frame_idx=idx,
                        sz4k=round(sz4k, 1),
                    )

        if not accepted_global:
            continue

        # 先对全局关键帧跑时序一致性剪枝 剔除单点跨区离群峰
        med_sz4k = float(np.median([a.sz4k for a in accepted_global.values() if a.sz4k is not None]))
        norm_per_px96 = (med_sz4k / 96.0) / 4096.0
        pruned_glob = _prune_outlier_anchors(list(accepted_global.values()), vo_steps, norm_per_px96)
        accepted_global = {int(a.frame_idx): a for a in pruned_glob if a.frame_idx is not None}
        if not accepted_global:
            continue

        # 第二阶段基于已锁定全局锚点 双向递推加密局部窗口配准 同步跟踪开局段与决赛圈缩图
        seg_anchors = dict(accepted_global)
        if local_refine_interval_sec > 0 and len(idxs) >= 10:
            med_sz4k = float(np.median([a.sz4k for a in accepted_global.values() if a.sz4k is not None]))
            base_s5 = max(36, int(round(med_sz4k / 8.0)))
            late_s5_list = sorted({max(36, int(round(s / 8.0))) for s in late_tiers_4k})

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
                if minimap_rotate:
                    hdg = headings_deg[idx_c] if (headings_deg is not None and idx_c < len(headings_deg)) else None
                    if hdg is None:
                        return None
                    mm = _derotate_any_96(mm, float(hdg))

                ref_s5 = max(36, int(round(ref_sz / 8.0)))
                best_loc = _refine_minimap_1024(
                    mm, is_bgr, pyr, pred_nx * 512.0, pred_ny * 512.0, ref_s5, pad_1k=34, sweep_scale=False
                )
                if best_loc[0] < 0.54:
                    for s5 in sorted({base_s5} | set(late_s5_list)):
                        if s5 == ref_s5:
                            continue
                        cand_l = _refine_minimap_1024(
                            mm, is_bgr, pyr, pred_nx * 512.0, pred_ny * 512.0, s5, pad_1k=34, sweep_scale=False
                        )
                        if cand_l[0] > best_loc[0]:
                            best_loc = cand_l

                jump_norm = math.hypot(best_loc[1] - pred_nx, best_loc[2] - pred_ny)
                min_loc_ncc = 0.46 if minimap_rotate else 0.50
                if best_loc[0] >= min_loc_ncc and jump_norm <= 0.045:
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

            # 先正向递推 再逆向递推 覆盖首锚点之前与末锚点之后
            for direction in (valid_idxs, list(reversed(valid_idxs))):
                last_t = -1e9 if direction is valid_idxs else 1e9
                for idx in direction:
                    t_cur = float(vo_steps[idx].t)
                    if idx in seg_anchors or abs(t_cur - last_t) < local_refine_interval_sec:
                        continue
                    known = list(seg_anchors.values())
                    if any(abs(t_cur - ka.t) < local_refine_interval_sec * 0.45 for ka in known):
                        continue
                    ref_a = min(known, key=lambda a: abs(a.t - t_cur))
                    if abs(t_cur - ref_a.t) > 150.0:
                        continue
                    loc_a = _try_local_anchor(idx, ref_a)
                    if loc_a is not None:
                        seg_anchors[idx] = loc_a
                        last_t = t_cur

        # 对最终全部锚点再跑一次时序一致剪枝 确保零跨区飞点
        clean_seg = _prune_outlier_anchors(list(seg_anchors.values()), vo_steps, norm_per_px96)
        final_anchors.extend(clean_seg)

    final_anchors.sort(key=lambda a: (a.segment_id, a.t))
    return final_anchors


def _normalize_anchor_list(
    anchors: Sequence[MapAnchor | FullMapAnchor],
    vo_steps: Sequence[VoStep],
) -> list[MapAnchor]:
    out: list[MapAnchor] = []
    # 构建按段排序的时间索引以便将外部锚点对齐到最近的 VO 帧索引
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

    # 仅保留真实观测到的 M 图安全区记录 严禁猜测假圈
    sz_by_seg: dict[int, list[tuple[float, dict[str, float]]]] = {}
    for raw_a in anchors:
        sz = raw_a.safe_zone
        if sz is not None:
            sz_by_seg.setdefault(int(raw_a.segment_id), []).append((float(raw_a.t), sz))

    def lookup_observed_safe_zone(seg_id: int, t_val: float) -> dict[str, float] | None:
        obs = sz_by_seg.get(seg_id)
        if not obs:
            return None
        # 仅在观测到安全区的合理时间窗内复用该安全区 超过 180 秒不再外推
        best_t, best_sz = min(obs, key=lambda r: abs(r[0] - t_val))
        return best_sz if abs(best_t - t_val) <= 180.0 else None

    out: list[MapTrackPoint | None] = [None] * n
    by_seg: dict[int, list[int]] = {}
    for i, st in enumerate(vo_steps):
        by_seg.setdefault(int(st.segment_id), []).append(i)

    for seg_id, idxs in by_seg.items():
        seg_a = [a for a in anchors_by_seg.get(seg_id, []) if a.frame_idx is not None]
        # 去重同一帧索引的多个锚点 优先保留 M 键全屏锚点和高置信度锚点
        dedup_a: dict[int, MapAnchor] = {}
        for a in seg_a:
            fi = int(a.frame_idx)
            prev = dedup_a.get(fi)
            if prev is None or (a.source == "fullmap_m" and prev.source != "fullmap_m") or (
                a.source == prev.source and a.conf > prev.conf
            ):
                dedup_a[fi] = a
        ordered_a = sorted(dedup_a.values(), key=lambda a: int(a.frame_idx))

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

        # 估计本段平均 VO 像素到归一化底图的比例尺 兼容玩家不同小地图视野与决赛圈缩放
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

        # 计算每步不确定度权重 用于将闭合残差优先分配给高不确定帧
        pos_in_seg = {fi: k for k, fi in enumerate(idxs)}
        m = len(idxs)
        step_unc = np.ones(m, dtype=np.float64)
        for k in range(1, m):
            st = vo_steps[idxs[k]]
            if st.state == "locked" and st.method in ("lk_ransac", "rigid_lk"):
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

        # 内部锚点区间双向闭合平滑
        a_k_list = [pos_in_seg[int(a.frame_idx)] for a in ordered_a if int(a.frame_idx) in pos_in_seg]
        a_objs = [a for a in ordered_a if int(a.frame_idx) in pos_in_seg]

        for a_idx in range(len(a_objs) - 1):
            k0, k1 = a_k_list[a_idx], a_k_list[a_idx + 1]
            a0, a1 = a_objs[a_idx], a_objs[a_idx + 1]
            i0, i1 = idxs[k0], idxs[k1]
            # 对本区间自动估局部比例尺 吸收决赛圈自动放大带来的比例变化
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
            span_t = max(float(vo_steps[i1].t - vo_steps[i0].t), 1.0)

            for dk in range(0, k1 - k0 + 1):
                k = k0 + dk
                gi = idxs[k]
                w_frac = float(cum_u[dk] / tot_u)
                px = a0.xy[0] + (vo_steps[gi].cum_x_px - vo_steps[i0].cum_x_px) * loc_scale + w_frac * err_x
                py = a0.xy[1] + (vo_steps[gi].cum_y_px - vo_steps[i0].cum_y_px) * loc_scale + w_frac * err_y
                est_xy[k] = (float(np.clip(px, 0.0, 1.0)), float(np.clip(py, 0.0, 1.0)))

                dt_near = min(abs(vo_steps[gi].t - a0.t), abs(vo_steps[gi].t - a1.t))
                base_c = min(a0.conf, a1.conf) * math.exp(-dt_near / 160.0) * math.exp(-closure_err / 0.08)
                est_conf[k] = float(np.clip(base_c, 0.15, 0.99))
                if vo_steps[gi].state in ("locked", "init") and dt_near <= 95.0 and closure_err <= 0.065:
                    est_state[k] = "locked"
                elif span_t <= 240.0:
                    est_state[k] = "estimated"
                else:
                    est_state[k] = "estimated"

        # 首锚点之前向后外推 末锚点之后向前外推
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
