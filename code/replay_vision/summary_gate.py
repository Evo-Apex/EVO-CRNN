"""总结页轻量门控与顶栏动态锚定模块"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from crnn_runtime import _bg_color_dist_plane
from layout import Mapping, bars as layout_bars, game_aspect as layout_game_aspect

BASE_RESOLUTION: tuple[int, int] = (1920, 1080)
LETTERBOX_DARK = 12
_LETTERBOX_NARROW_ASPECTS: tuple[float, ...] = (4.0 / 3.0, 16.0 / 11.0, 5.0 / 4.0)
DEFAULT_MIN_INNER_SPAN: float = 18.0
SUMMARY_SELF_ROIS: dict[str, tuple[tuple[int, int, int, int], str]] = {
    "summary_placement": ((1428, 152, 160, 66), "top"), "summary_squad_kills": ((1716, 152, 136, 66), "top"),
    "summary_kda": ((748, 407, 136, 37), "center"), "summary_damage": ((748, 479, 138, 37), "center"),
    "summary_survival_time": ((748, 549, 136, 37), "center"),
    "summary_revives": ((748, 619, 100, 35), "center"), "summary_respawns": ((748, 689, 100, 35), "center"),
}
TEAMMATE_OFFSETS: dict[str, int] = {"left": -530, "right": 530}
TEAMMATE_BASE_FIELDS: tuple[str, ...] = (
    "summary_kda", "summary_damage", "summary_survival_time", "summary_revives", "summary_respawns",
)
XP_NUMERIC_ROIS: dict[str, tuple[tuple[int, int, int, int], str]] = {
    "xp_rp_shown": ((830, 214, 170, 50), "top"), "xp_progress": ((838, 322, 125, 26), "top"),
    "xp_combat_total": ((486, 570, 116, 40), "bottom"), "xp_bonus_total": ((1126, 570, 116, 40), "bottom"),
    "xp_placement_total": ((1766, 570, 116, 40), "bottom"), "xp_entry_fee": ((1766, 667, 116, 36), "bottom"),
    "xp_kills_count": ((420, 624, 72, 38), "bottom"), "xp_kills_pts": ((492, 624, 110, 38), "bottom"),
    "xp_assists_count": ((420, 667, 72, 36), "bottom"), "xp_assists_pts": ((492, 667, 110, 36), "bottom"),
    "xp_placement_rank": ((1665, 624, 96, 38), "bottom"), "xp_placement_pts": ((1761, 624, 120, 38), "bottom"),
}
DEFAULT_SUMMARY_TEMPLATES_DIR = (
    Path(__file__).resolve().parent.parent.parent / "config" / "crnn_hud" / "summary_templates"
)
# 顶栏名次搜索宽带与静止滑入安全边界
TOP_BANNER_SEARCH_ROI: tuple[int, int, int, int] = (1350, 110, 560, 154)
TOP_STILL_ROI: tuple[int, int, int, int] = (1360, 120, 540, 120)
STATIONARY_MAX_X: float = 1555.0
MID_SLIDE_MAX_X: float = 1765.0
RIGHT_SAFE_LIMIT_X: float = 1912.0

_SHARED_ANCHOR_LOCK = threading.Lock()
_SHARED_ANCHOR: SummaryTopAnchor | None = None


def _cut_roi(img: np.ndarray, mapper: Mapping, roi: tuple[int, int, int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = mapper.box(roi)
    x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
    y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
    return img[y0:max(y0, y1), x0:max(x0, x1)]


def _highpass_outline(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 2.0)


def _bar_run(flags: np.ndarray, limit: int, reverse: bool = False) -> int:
    seq = flags[::-1] if reverse else flags
    n = 0
    while n < limit and seq[n]:
        n += 1
    return n


def _step_segments(band: np.ndarray, bar_lvl: float, axis: int, delta: float) -> int:
    return sum(1 for s in np.array_split(band, 16, axis=axis) if float(s.mean()) >= bar_lvl + delta)


def _bar_mask(sub: np.ndarray, axis: int) -> np.ndarray:
    return (np.percentile(sub, 98, axis=axis) <= 18.0) & (
        np.percentile(np.abs(np.diff(sub.astype(np.int16), axis=axis)), 95, axis=axis) <= 4.0
    )


def _edge_is_bar(line: np.ndarray) -> bool:
    return float(np.percentile(line, 98)) <= 18.0 and float(np.percentile(np.abs(np.diff(line.astype(np.int16))), 95)) <= 4.0


def detect_bars_universal(
    frame_bgr: np.ndarray, game_aspect: float | None = None, min_bar_ratio: float = 0.025,
) -> tuple[float, float, float, float] | None:
    """检测四边对称或非对称黑边并返回比例"""
    h, w = frame_bgr.shape[:2]
    if h < 64 or w < 64:
        return None
    min_v, max_v = max(8, int(round(h * min_bar_ratio))), int(h * 0.34)
    trim_x = max(2, int(w * 0.04))
    step_x = max(1, (w - 2 * trim_x) // 160)
    # 优先检验四边首末行与列 绝大部分无黑边画面直接亚毫秒短路
    has_top = _edge_is_bar(frame_bgr[0, trim_x : w - trim_x : step_x, :].max(axis=1))
    has_bot = _edge_is_bar(frame_bgr[h - 1, trim_x : w - trim_x : step_x, :].max(axis=1))
    top_px = bot_px = 0
    if has_top or has_bot:
        sub_v = frame_bgr[:, trim_x : w - trim_x : step_x, :].max(axis=2)
        if has_top:
            top_px = _bar_run(_bar_mask(sub_v[:max_v], 1), max_v)
            # 校验顶边下方阶跃 避免把游戏内暗角误判成黑边
            top_px = top_px if top_px >= min_v and _step_segments(sub_v[min(h - 1, top_px + 1) : min(h, top_px + 8)], float(np.median(sub_v[:top_px])), 1, 7.0) >= 8 else 0
        if has_bot:
            bot_px = _bar_run(_bar_mask(sub_v[h - max_v :], 1), max_v, reverse=True)
            # 放宽底边阶跃分段 并在近似对称时对齐顶边深度
            if bot_px >= min_v:
                bot_jumped = _step_segments(sub_v[max(0, h - bot_px - 8) : max(1, h - bot_px - 1)], float(np.median(sub_v[h - bot_px :])), 1, 6.0)
                if top_px >= min_v and 0 <= (bot_px - top_px) <= int(round(h * 0.025)):
                    bot_px = top_px
                elif bot_jumped < 5:
                    bot_px = top_px if top_px >= min_v and bot_px >= top_px else 0
            else:
                bot_px = 0
    min_h, max_h = max(8, int(round(w * min_bar_ratio))), int(w * 0.30)
    trim_y = max(2, int(h * 0.06))
    step_y = max(1, (h - 2 * trim_y) // 120)
    has_left = _edge_is_bar(frame_bgr[trim_y : h - trim_y : step_y, 0, :].max(axis=1))
    has_right = _edge_is_bar(frame_bgr[trim_y : h - trim_y : step_y, w - 1, :].max(axis=1))
    left_px = right_px = 0
    if has_left or has_right:
        sub_h = frame_bgr[trim_y : h - trim_y : step_y, :, :].max(axis=2)
        if has_left:
            left_px = _bar_run(_bar_mask(sub_h[:, :max_h], 0), max_h)
            left_px = left_px if left_px >= min_h and _step_segments(sub_h[:, min(w - 1, left_px + 1) : min(w, left_px + 8)], float(np.median(sub_h[:, :left_px])), 0, 7.0) >= 8 else 0
        if has_right:
            right_px = _bar_run(_bar_mask(sub_h[:, w - max_h :], 0), max_h, reverse=True)
            right_px = right_px if right_px >= min_h and _step_segments(sub_h[:, max(0, w - right_px - 8) : max(1, w - right_px - 1)], float(np.median(sub_h[:, w - right_px :])), 0, 7.0) >= 8 else 0
    if not (top_px or bot_px or left_px or right_px):
        return None
    in_w, in_h = w - left_px - right_px, h - top_px - bot_px
    if in_w < 64 or in_h < 64 or not (1.15 <= (game_aspect or (w / h)) * (in_w / w) / (in_h / h) <= 3.65):
        return None
    inside = frame_bgr[top_px + 2 : h - bot_px - 2, left_px + 2 : w - right_px - 2]
    if inside.size == 0 or float((inside[::4, ::4, :3].max(axis=2) > LETTERBOX_DARK).mean()) < 0.08:
        return None
    return (left_px / w, top_px / h, right_px / w, bot_px / h)


def resolve_effective_bars(
    img_bgr: np.ndarray, *, aspect: float | None = None, bars: tuple[float, float, float, float] | str | None = "auto",
) -> tuple[float, float, float, float] | None:
    """按显式参数 全局设置 通用实测顺序解析黑边比例"""
    if bars != "auto":
        return bars if isinstance(bars, tuple) else None
    cur = layout_bars()
    return cur if cur is not None else detect_bars_universal(img_bgr, game_aspect=aspect)


def inner_bg_color_span(crop_bgr: np.ndarray) -> float:
    """计算内带前景背景色差跨度并忽略上下边框"""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
        return 0.0
    dist = _bg_color_dist_plane(crop_bgr)
    h = dist.shape[0]
    y0 = max(1, h // 5)
    inner = dist[y0 : max(y0 + 1, h - h // 5), :]
    return float(np.percentile(inner, 98) - np.percentile(inner, 2))


def resolve_safe_game_aspect(
    shape: tuple[int, ...],
    *,
    aspect: float | None = None,
    bars: tuple[float, float, float, float] | None = None,
) -> float | None:
    """未确认比例且纯上下黑边时钳制宽高比 防止误入假带鱼屏映射"""
    eff_aspect_in = aspect if aspect is not None else layout_game_aspect()
    if eff_aspect_in is not None:
        return eff_aspect_in
    h, w = shape[:2]
    if h <= 0 or w <= 0:
        return None
    left, top, right, bottom = bars or layout_bars() or (0.0, 0.0, 0.0, 0.0)
    raw_aspect = w / h
    if raw_aspect <= 16.0 / 9.0 + 0.02 and (top + bottom) >= 0.025 and (left + right) <= 0.005:
        v_in = max(1e-6, 1.0 - top - bottom)
        h_in = max(1e-6, 1.0 - left - right)
        scaled_narrow = 1.60 * (1.0 - top - bottom)
        if raw_aspect >= 16.0 / 9.0 - 0.04 and abs(top - bottom) <= 0.025 and any(
            abs(scaled_narrow - target) <= 0.03 for target in _LETTERBOX_NARROW_ASPECTS
        ):
            eff_aspect = 16.0 / 10.0
        else:
            unclamped = raw_aspect * (1.0 - left - right) / v_in
            eff_aspect = min(unclamped, max(raw_aspect, 16.0 / 9.0))
        return eff_aspect * v_in / h_in
    return None


def make_safe_mapping(
    shape: tuple[int, ...],
    base: tuple[int, int],
    anchor: str | float | tuple[str | float, str | float] | None,
    *,
    aspect: float | None = None,
    bars: tuple[float, float, float, float] | None = None,
) -> Mapping:
    """构建带纯上下黑边安全钳制的坐标映射器"""
    safe_aspect = resolve_safe_game_aspect(shape, aspect=aspect, bars=bars)
    return Mapping(shape, base, anchor, aspect=safe_aspect, bars=bars)


def _match_template_guarded(
    reg_out: np.ndarray,
    tpl_out: np.ndarray,
    *,
    min_var: float = 1.5 ** 2,
) -> np.ndarray:
    """带局部方差守卫的归一化模板匹配 抑制纯黑或平坦区域假高分"""
    res = cv2.matchTemplate(reg_out, tpl_out, cv2.TM_CCOEFF_NORMED)
    th, tw = tpl_out.shape[:2]
    rh, rw = res.shape[:2]
    reg_f = reg_out.astype(np.float64, copy=False)
    m1 = cv2.boxFilter(
        reg_f, cv2.CV_64F, (tw, th), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT
    )
    m2 = cv2.boxFilter(
        reg_f * reg_f,
        cv2.CV_64F,
        (tw, th),
        anchor=(0, 0),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )
    var = m2[:rh, :rw] - m1[:rh, :rw] ** 2
    res[var < float(min_var)] = -1.0
    return res


def _neutralize_banner_border_stripes(piece_bgr: np.ndarray) -> np.ndarray:
    """用紧邻内带中位数覆盖顶栏名次裁片上下亮红框线"""
    out = piece_bgr.copy()
    h = out.shape[0]
    if h < 18:
        return out
    m = max(3, h // 7)
    if m + 3 > h - m:
        return out
    top_inner = out[m : m + 3]
    if float(np.median(out[:m, :, 2])) - float(np.median(top_inner[:, :, 2])) >= 16.0:
        out[:m] = np.clip(np.rint(np.median(top_inner, axis=0)), 0, 255).astype(np.uint8)
    bot_inner = out[h - m - 3 : h - m]
    if float(np.median(out[h - m :, :, 2])) - float(np.median(bot_inner[:, :, 2])) >= 16.0:
        out[h - m :] = np.clip(np.rint(np.median(bot_inner, axis=0)), 0, 255).astype(np.uint8)
    return out


def has_banner_toast_occlusion(crop_bgr: np.ndarray) -> bool:
    """检测顶栏霓虹洋红角标或深灰平坦弹窗横带遮挡"""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 12 or crop_bgr.shape[1] < 16:
        return False
    b = crop_bgr[:, :, 0]
    g = crop_bgr[:, :, 1]
    r = crop_bgr[:, :, 2]
    # 洋红角标与暖红横幅蓝绿差值正交 先按红通道阈值快筛
    if int(r.max()) >= 190:
        b16 = b.astype(np.int16)
        g16 = g.astype(np.int16)
        r16 = r.astype(np.int16)
        magenta_frac = float(((r16 >= 190) & (b16 >= g16 + 25) & ((r16 - g16) >= 130)).mean())
        if magenta_frac >= 0.025:
            return True

    h, w = crop_bgr.shape[:2]
    if h < 20 or w < 24:
        return False
    # 深灰平坦横带 先采样列快筛再核验全宽阶跃与上方白字
    band_h = max(4, min(6, h // 10))
    y_lo = max(band_h + 4, int(h * 0.25))
    y_hi = min(h - 5, int(h * 0.65))
    if y_lo >= y_hi:
        return False
    step_x = max(1, w // 48)
    sub = crop_bgr[:y_hi, ::step_x, :]
    sub_max = sub.max(axis=2)
    sub_min = sub.min(axis=2)
    sub_flat = ((sub_min >= 24) & (sub_max <= 62) & ((sub_max - sub_min) <= 8)).mean(axis=1)
    if int((sub_flat[y_lo - band_h : y_hi] >= 0.65).sum()) < band_h:
        return False

    c_f = crop_bgr.astype(np.float32)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    for y in range(y_lo, y_hi):
        if float(sub_flat[y - band_h : y].mean()) < 0.75:
            continue
        above = c_f[y - band_h : y]
        ab_luma = above.mean(axis=2)
        ab_chroma = above.max(axis=2) - above.min(axis=2)
        flat_frac = float(((ab_luma >= 28.0) & (ab_luma <= 58.0) & (ab_chroma <= 8.0)).mean())
        if flat_frac < 0.85:
            continue
        below = c_f[y + 1 : min(h, y + 5)]
        ab_med = np.median(above, axis=0)
        bl_med = np.median(below, axis=0)
        jump_frac = float((np.abs(ab_med - bl_med).max(axis=1) >= 12.0).mean())
        if jump_frac < 0.70:
            continue
        upper = gray[: y - band_h]
        if upper.shape[0] >= 4 and float(np.max(upper.std(axis=1))) >= 20.0:
            return True
    return False


def has_card_hover_occlusion(crop_bgr: np.ndarray) -> bool:
    """检测暗底总结卡左下角灰棕悬停提示框遮挡"""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 18 or crop_bgr.shape[1] < 32:
        return False
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray[: h // 2, w // 2 :], 30))
    if bg > 28.0:
        return False
    bright = (gray >= 100).astype(np.int32)
    # 水平前缀和与垂直后缀和联合定位左缘到转角再到下缘亮灰直角框
    h_pref = np.cumsum(bright, axis=1)
    v_suff = np.cumsum(bright[::-1, :], axis=0)[::-1, :]
    x_min = max(14, w // 8)
    x_max = max(x_min + 1, int(w * 0.72))
    y_min = max(2, int(h * 0.15))
    y_max = min(h - max(10, h // 4), int(h * 0.85))
    if y_min >= y_max:
        return False
    xs = np.arange(x_min, x_max, dtype=np.float32)
    ys = np.arange(y_min, y_max, dtype=np.float32)
    h_frac = h_pref[y_min:y_max, x_min:x_max].astype(np.float32) / (xs[None, :] + 1.0)
    v_frac = v_suff[y_min:y_max, x_min:x_max].astype(np.float32) / (float(h) - ys[:, None])
    hit_ys, hit_xs = np.where((h_frac >= 0.70) & (v_frac >= 0.85))
    if hit_ys.size == 0:
        return False
    for idx in range(min(hit_ys.size, 32)):
        cy = y_min + int(hit_ys[idx])
        cx = x_min + int(hit_xs[idx])
        if cy + 2 >= h or cx < 4:
            continue
        box = gray[cy + 2 : h, : max(1, cx - 1)]
        if box.size > 0 and (float(np.median(box)) - bg) >= 24.0:
            return True
    return False


def has_foreground_signal(crop_bgr: np.ndarray, min_inner_span: float = DEFAULT_MIN_INNER_SPAN) -> bool:
    """推理前物理色差短路 过滤空白条与水印底"""
    return inner_bg_color_span(crop_bgr) >= float(min_inner_span)


def teammate_slot_present(
    img_bgr: np.ndarray, slot: str, *, aspect: float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto", min_span: float = 30.0,
) -> bool:
    """用三带色差跨度判定左右队友槽位是否存在"""
    if slot not in TEAMMATE_OFFSETS:
        return False
    rbars = resolve_effective_bars(img_bgr, aspect=aspect, bars=bars)
    m_center = make_safe_mapping(img_bgr.shape, BASE_RESOLUTION, "center", aspect=aspect, bars=rbars)
    dx = TEAMMATE_OFFSETS[slot]
    for base_name in ("summary_kda", "summary_damage", "summary_survival_time"):
        (x, y, rw, rh), _ = SUMMARY_SELF_ROIS[base_name]
        piece = _cut_roi(img_bgr, m_center, (x + dx, y, rw, rh))
        if piece.size > 0 and inner_bg_color_span(piece) >= float(min_span):
            return True
    return False


@dataclass(frozen=True)
class PlacementAnchorResult:
    """顶栏名次模板锚定结果"""
    status: str; prefix_kind: str | None; score: float; bgr_span: float
    x_base: float; y_base: float; crop_bgr: np.ndarray | None; squad_kills_allowed: bool


class SummaryTopAnchor:
    """双模板井号与第字轮廓锚定器"""

    def __init__(
        self, templates_dir: Path | None = None, *, shrink: float = 0.4,
        min_score: float = 0.56, min_bgr_span: float = 48.0,
    ) -> None:
        self.templates_dir = Path(templates_dir or DEFAULT_SUMMARY_TEMPLATES_DIR)
        self.shrink, self.min_score, self.min_bgr_span = float(shrink), float(min_score), float(min_bgr_span)
        self._templates = {}
        for kind in ("hash", "di"):
            p = self.templates_dir / f"prefix_{kind}.png"
            gray = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) if p.is_file() else None
            if gray is not None and gray.size:
                self._templates[kind] = [
                    ((sx, sy), _highpass_outline(cv2.resize(gray, None, fx=self.shrink * sx, fy=self.shrink * sy, interpolation=cv2.INTER_AREA)),
                     gray.shape[1] * sx, gray.shape[0] * sy)
                    for sx, sy in ((1.0, 1.0), (0.85, 0.85), (1.0, 0.75))
                ]

    @property
    def available(self) -> bool:
        return bool(self._templates)

    def locate_placement(
        self, img_bgr: np.ndarray, *, aspect: float | None = None,
        bars: tuple[float, float, float, float] | str | None = "auto", allow_mid_slide: bool = True,
        min_inner_span: float = DEFAULT_MIN_INNER_SPAN,
    ) -> PlacementAnchorResult:
        if not self._templates or img_bgr is None or img_bgr.size == 0:
            return PlacementAnchorResult("no_prefix", None, 0.0, 0.0, 0.0, 0.0, None, True)
        rbars = resolve_effective_bars(img_bgr, aspect=aspect, bars=bars)
        m_top = make_safe_mapping(img_bgr.shape, BASE_RESOLUTION, "top", aspect=aspect, bars=rbars)
        band_raw = _cut_roi(img_bgr, m_top, TOP_BANNER_SEARCH_ROI)
        if band_raw.size == 0 or band_raw.shape[0] < 16 or band_raw.shape[1] < 32:
            return PlacementAnchorResult("no_prefix", None, 0.0, 0.0, 0.0, 0.0, None, True)
        bw, bh = max(16, int(round(TOP_BANNER_SEARCH_ROI[2] * self.shrink))), max(16, int(round(TOP_BANNER_SEARCH_ROI[3] * self.shrink)))
        small_bgr = cv2.resize(band_raw, (bw, bh), interpolation=cv2.INTER_AREA)
        reg_out = _highpass_outline(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY))
        best_valid: dict | None = None
        best_any: dict | None = None
        # 依次扫描基准 缩小与扁尺度 仅在色差达标且命中高分时早停
        for pass_idx in (0, 1, 2):
            if pass_idx > 0 and best_valid is not None and best_valid["score"] >= 0.68:
                break
            for kind, variants in self._templates.items():
                if pass_idx >= len(variants):
                    continue
                _, tpl_out, tw_full, th_full = variants[pass_idx]
                th, tw = tpl_out.shape[:2]
                if th > reg_out.shape[0] or tw > reg_out.shape[1]:
                    continue
                res = _match_template_guarded(reg_out, tpl_out)
                _, score, _, (mx, my) = cv2.minMaxLoc(res)
                score_f = float(score)
                if score_f < 0.0:
                    continue
                patch = small_bgr[my : my + th, mx : mx + tw]
                flat = patch.reshape(-1, 3) if patch.size > 0 else None
                bgr_span = float(np.max(np.percentile(flat, 95, axis=0) - np.percentile(flat, 10, axis=0))) if flat is not None else 0.0
                cand = {"kind": kind, "score": score_f, "bgr_span": bgr_span,
                        "x": TOP_BANNER_SEARCH_ROI[0] + mx / self.shrink, "y": TOP_BANNER_SEARCH_ROI[1] + my / self.shrink,
                        "tw": tw_full, "th": th_full}
                if best_any is None or score_f > best_any["score"]:
                    best_any = cand
                if bgr_span >= self.min_bgr_span and (best_valid is None or score_f > best_valid["score"]):
                    best_valid = cand
        if best_valid is None or best_valid["score"] < self.min_score:
            ref = best_valid or best_any
            return PlacementAnchorResult("no_prefix", None, round(ref["score"] if ref else 0.0, 4),
                                         round(ref["bgr_span"] if ref else 0.0, 1), 0.0, 0.0, None, True)
        best = best_valid
        bx, by, tw, th = best["x"], best["y"], best["tw"], best["th"]
        sc_r, sp_r, kind = round(best["score"], 4), round(best["bgr_span"], 1), best["kind"]
        # 右缘截断禁区 防止两位数名次被截半误读为冠军
        if bx > MID_SLIDE_MAX_X:
            return PlacementAnchorResult("edge_clipped", kind, sc_r, sp_r, round(bx, 1), round(by, 1), None, False)
        is_mid_slide = bx > STATIONARY_MAX_X
        if is_mid_slide and not allow_mid_slide:
            return PlacementAnchorResult("sliding", kind, sc_r, sp_r, round(bx, 1), round(by, 1), None, False)
        crop_x, crop_y = max(0, int(round(bx - 4))), max(0, int(round(by - 6)))
        crop_w = int(round(tw + (88 if kind == "hash" else 96)))
        crop_h = max(64, int(round(th + 14)))
        if crop_x + crop_w > int(RIGHT_SAFE_LIMIT_X):
            crop_w = max(40, int(RIGHT_SAFE_LIMIT_X) - crop_x)
        if is_mid_slide and bx + tw + 86.0 > RIGHT_SAFE_LIMIT_X:
            return PlacementAnchorResult("edge_clipped", kind, sc_r, sp_r, round(bx, 1), round(by, 1), None, False)
        piece = _cut_roi(img_bgr, m_top, (crop_x, crop_y, crop_w, crop_h))
        if piece.size == 0:
            return PlacementAnchorResult("no_prefix", kind, sc_r, sp_r, round(bx, 1), round(by, 1), None, not is_mid_slide)
        piece = _neutralize_banner_border_stripes(piece)
        if not has_foreground_signal(piece, min_inner_span=min_inner_span):
            return PlacementAnchorResult("no_prefix", kind, sc_r, sp_r, round(bx, 1), round(by, 1), None, not is_mid_slide)
        if is_mid_slide and crop_x + crop_w >= int(RIGHT_SAFE_LIMIT_X) - 10 and piece.shape[1] >= 24:
            # 裁片贴近右缘时校验尾列跨度回落 防止第二位数字被切半
            digit_span = inner_bg_color_span(piece)
            if digit_span > 1.0 and inner_bg_color_span(piece[:, -max(4, piece.shape[1] // 14) :]) > 0.55 * digit_span:
                return PlacementAnchorResult("edge_clipped", kind, sc_r, sp_r, round(bx, 1), round(by, 1), None, False)
        return PlacementAnchorResult("ok_mid_slide" if is_mid_slide else "ok_stationary", kind,
                                     sc_r, sp_r, round(bx, 1), round(by, 1), piece, squad_kills_allowed=(not is_mid_slide))


def get_shared_summary_top_anchor() -> SummaryTopAnchor:
    """线程安全获取进程级共享顶栏锚定器单例"""
    global _SHARED_ANCHOR
    with _SHARED_ANCHOR_LOCK:
        if _SHARED_ANCHOR is None:
            _SHARED_ANCHOR = SummaryTopAnchor()
        return _SHARED_ANCHOR


def _cut_if_signal(
    img_bgr: np.ndarray, mapper: Mapping, roi: tuple[int, int, int, int], min_inner_span: float,
) -> np.ndarray | None:
    piece = _cut_roi(img_bgr, mapper, roi)
    return piece if piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span) else None


def _crop_teammate_slots(
    img_bgr: np.ndarray, m_center: Mapping, *, aspect: float | None,
    bars: tuple[float, float, float, float] | None, skip_set: set[str], min_inner_span: float,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    crops: dict[str, np.ndarray] = {}
    skipped: dict[str, str] = {}
    for slot, dx in TEAMMATE_OFFSETS.items():
        if not teammate_slot_present(img_bgr, slot, aspect=aspect, bars=bars):
            for base_name in TEAMMATE_BASE_FIELDS:
                skipped[f"summary_{slot}_{base_name.removeprefix('summary_')}"] = "empty_teammate_slot"
            continue
        for base_name in TEAMMATE_BASE_FIELDS:
            short = base_name.removeprefix("summary_")
            full_name = f"summary_{slot}_{short}"
            if full_name in skip_set or base_name in skip_set or short in skip_set:
                skipped[full_name] = "mode_skipped"
                continue
            (x, y, rw, rh), _ = SUMMARY_SELF_ROIS[base_name]
            piece = _cut_roi(img_bgr, m_center, (x + dx, y, rw, rh))
            if piece.size > 0 and has_card_hover_occlusion(piece):
                skipped[full_name] = "occluded_overlay"
            elif piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
                crops[full_name] = piece
            else:
                skipped[full_name] = "low_contrast"
    return crops, skipped


def crop_teammates_gated(
    img_bgr: np.ndarray, *, aspect: float | None = None, bars: tuple[float, float, float, float] | str | None = "auto",
    skip_fields: Iterable[str] = (), min_inner_span: float = DEFAULT_MIN_INNER_SPAN,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """仅裁剪并门控左右队友卡片数值 不匹配顶栏横幅"""
    rbars = resolve_effective_bars(img_bgr, aspect=aspect, bars=bars)
    m_center = make_safe_mapping(img_bgr.shape, BASE_RESOLUTION, "center", aspect=aspect, bars=rbars)
    return _crop_teammate_slots(img_bgr, m_center, aspect=aspect, bars=rbars,
                                skip_set=set(skip_fields), min_inner_span=min_inner_span)


def crop_summary_gated(
    img_bgr: np.ndarray, *, aspect: float | None = None, bars: tuple[float, float, float, float] | str | None = "auto",
    include_teammates: bool = True, skip_fields: Iterable[str] = (), allow_mid_slide: bool = True,
    min_inner_span: float = DEFAULT_MIN_INNER_SPAN, anchor: SummaryTopAnchor | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """裁剪并门控总结页数值区域 支持黑边解析 顶栏锚定与空白跳过"""
    rbars = resolve_effective_bars(img_bgr, aspect=aspect, bars=bars)
    m_top = make_safe_mapping(img_bgr.shape, BASE_RESOLUTION, "top", aspect=aspect, bars=rbars)
    m_center = make_safe_mapping(img_bgr.shape, BASE_RESOLUTION, "center", aspect=aspect, bars=rbars)
    skip_set = set(skip_fields)
    crops: dict[str, np.ndarray] = {}
    skipped: dict[str, str] = {}
    top_anchor = anchor if anchor is not None else get_shared_summary_top_anchor()
    squad_kills_allowed = True
    placement_status: str | None = None
    aligned_sk_y: int | None = None
    if "summary_placement" not in skip_set and "placement" not in skip_set:
        if top_anchor.available:
            res = top_anchor.locate_placement(
                img_bgr, aspect=aspect, bars=rbars, allow_mid_slide=allow_mid_slide, min_inner_span=min_inner_span
            )
            placement_status = res.status
            squad_kills_allowed = res.squad_kills_allowed
            if res.crop_bgr is not None and has_banner_toast_occlusion(res.crop_bgr):
                skipped["summary_placement"] = "occluded_overlay"
            elif res.crop_bgr is not None:
                crops["summary_placement"] = res.crop_bgr
                if res.squad_kills_allowed:
                    aligned_sk_y = max(95, min(190, int(round(res.y_base - 4))))
            else:
                skipped["summary_placement"] = res.status
        else:
            piece = _cut_roi(img_bgr, m_top, SUMMARY_SELF_ROIS["summary_placement"][0])
            if piece.size > 0 and has_banner_toast_occlusion(piece):
                skipped["summary_placement"] = "occluded_overlay"
            elif piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
                crops["summary_placement"] = piece
            else:
                skipped["summary_placement"] = "low_contrast"
    # 小队总击杀 未命中前缀时禁止送模 命中静止前缀时动态对齐纵坐标
    if "summary_squad_kills" not in skip_set and "squad_kills" not in skip_set:
        roi = SUMMARY_SELF_ROIS["summary_squad_kills"][0]
        if aligned_sk_y is not None:
            roi = (roi[0], aligned_sk_y, roi[2], roi[3])
        if placement_status == "no_prefix":
            piece = _cut_roi(img_bgr, m_top, roi)
            if piece.size > 0 and inner_bg_color_span(piece) >= float(min_inner_span):
                skipped["summary_squad_kills"] = "no_prefix"
            else:
                skipped["summary_squad_kills"] = "low_contrast"
        elif not squad_kills_allowed:
            skipped["summary_squad_kills"] = "placement_sliding"
        else:
            piece = _cut_roi(img_bgr, m_top, roi)
            if piece.size > 0 and has_banner_toast_occlusion(piece):
                skipped["summary_squad_kills"] = "occluded_overlay"
            elif piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
                crops["summary_squad_kills"] = piece
            else:
                skipped["summary_squad_kills"] = "low_contrast"
    for name in TEAMMATE_BASE_FIELDS:
        if name in skip_set or name.removeprefix("summary_") in skip_set:
            skipped[name] = "mode_skipped"
            continue
        piece = _cut_roi(img_bgr, m_center, SUMMARY_SELF_ROIS[name][0])
        if piece.size > 0 and has_card_hover_occlusion(piece):
            skipped[name] = "occluded_overlay"
        elif piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
            crops[name] = piece
        else:
            skipped[name] = "low_contrast"
    if include_teammates:
        tm_crops, tm_skipped = _crop_teammate_slots(
            img_bgr, m_center, aspect=aspect, bars=rbars, skip_set=skip_set, min_inner_span=min_inner_span)
        crops.update(tm_crops); skipped.update(tm_skipped)
    return crops, skipped
