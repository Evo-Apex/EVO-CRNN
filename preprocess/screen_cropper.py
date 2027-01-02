"""Standalone multi-aspect ROI cropper for Apex Summary and XP numeric screens.

Reproduces Evo's aspect-ratio and letterbox coordinate mapping using only
NumPy and OpenCV so EVO-CRNN training and deployment remain self-contained.
Only pure numeric/symbol regions are cropped (never player names or IDs).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASE_RESOLUTION: tuple[int, int] = (1920, 1080)
SAME_ASPECT = 0.01

ASPECT_RATIOS: dict[str, float] = {
    "16:9": 16 / 9,
    "16:10": 16 / 10,
    "4:3": 4 / 3,
    "4:3-stretch": 4 / 3,
    "4:3-bars": 4 / 3,
    "5:4": 5 / 4,
    "21:9": 64 / 27,
    "16:11": 16 / 11,
    "29:20": 29 / 20,
    "9:8": 9 / 8,
    "13:8": 13 / 8,
    "5:3": 5 / 3,
}

ANCHOR_VALUES: dict[str, float] = {
    "top": 0.0,
    "center": 0.5,
    "bottom": 1.0,
    "left": 0.0,
    "right": 1.0,
}

# Letterbox detection defaults matching Evo config/aspect.json
LETTERBOX_PICTURES: tuple[float, ...] = (16 / 10, 16 / 9)
_LETTERBOX_NARROW_ASPECTS: tuple[float, ...] = (4.0 / 3.0, 16.0 / 11.0, 5.0 / 4.0)
LETTERBOX_DARK = 12
LETTERBOX_DARK_SHARE = 0.96
LETTERBOX_CONTENT_SHARE = 0.10

# Exact Evo top_right HUD strip in 1920x1080 reference (config/hud.json: top_right.box)
HUD_TOP_ROI: tuple[int, int, int, int] = (1466, 46, 439, 90)
HUD_TOP_ANCHOR: tuple[str, str] = ("top", "right")

# Tightened 1920x1080 base numeric ROIs for Summary page (17 fields total:
# placement, squad_kills, self 5 fields, left teammate 5 fields, right teammate 5 fields).
SUMMARY_SELF_ROIS: dict[str, tuple[tuple[int, int, int, int], str]] = {
    "summary_placement":     ((1428, 152, 160, 66), "top"),
    "summary_squad_kills":   ((1716, 152, 136, 66), "top"),
    "summary_kda":           ((748, 407, 136, 37), "center"),
    "summary_damage":        ((748, 479, 138, 37), "center"),
    "summary_survival_time": ((748, 549, 136, 37), "center"),
    "summary_revives":       ((748, 619, 100, 35), "center"),
    "summary_respawns":      ((748, 689, 100, 35), "center"),
}

TEAMMATE_OFFSETS: dict[str, int] = {"left": -530, "right": 530}
TEAMMATE_BASE_FIELDS: tuple[str, ...] = (
    "summary_kda",
    "summary_damage",
    "summary_survival_time",
    "summary_revives",
    "summary_respawns",
)

# Split-column 1920x1080 base numeric ROIs for Ranked XP page (12 single-number fields).
# Excludes next_rank (multi-language tier names & Roman numerals).
XP_NUMERIC_ROIS: dict[str, tuple[tuple[int, int, int, int], str]] = {
    "xp_rp_shown":        ((830, 214, 170, 50), "top"),
    "xp_progress":        ((838, 322, 125, 26), "top"),
    "xp_combat_total":    ((486, 570, 116, 40), "bottom"),
    "xp_bonus_total":     ((1126, 570, 116, 40), "bottom"),
    "xp_placement_total": ((1766, 570, 116, 40), "bottom"),
    "xp_kills_count":     ((420, 624, 72, 38), "bottom"),
    "xp_kills_pts":       ((492, 624, 110, 38), "bottom"),
    "xp_assists_count":   ((420, 667, 72, 36), "bottom"),
    "xp_assists_pts":     ((492, 667, 110, 36), "bottom"),
    "xp_placement_rank":  ((1665, 624, 96, 38), "bottom"),
    "xp_placement_pts":   ((1761, 624, 120, 38), "bottom"),
    "xp_entry_fee":       ((1766, 667, 116, 36), "bottom"),
}


def parse_aspect(aspect: str | float | None) -> float | None:
    if aspect is None:
        return None
    if isinstance(aspect, (int, float)):
        return float(aspect) if aspect > 0 else None
    key = str(aspect).strip()
    if not key or key in ("unknown", "other", "auto"):
        return None
    if key in ASPECT_RATIOS:
        return ASPECT_RATIOS[key]
    if ":" in key:
        parts = key.split(":", 1)
        try:
            a, b = float(parts[0]), float(parts[1])
            if a > 0 and b > 0:
                return a / b
        except ValueError:
            return None
    return None


def detect_bars_universal(
    frame_bgr: np.ndarray,
    game_aspect: float | None = None,
    min_bar_ratio: float = 0.025,
) -> tuple[float, float, float, float] | None:
    """Detect symmetric or asymmetric flat black letterbox/pillarbox bars on all 4 edges."""
    h, w = frame_bgr.shape[:2]
    if h < 64 or w < 64:
        return None

    min_v = max(8, int(round(h * min_bar_ratio)))
    max_v = int(h * 0.34)
    trim_x = max(2, int(w * 0.04))
    step_x = max(1, (w - 2 * trim_x) // 160)
    sub_v = frame_bgr[:, trim_x : w - trim_x : step_x, :].max(axis=2)
    row_p98 = np.percentile(sub_v, 98, axis=1)
    row_flat = np.percentile(np.abs(np.diff(sub_v.astype(np.int16), axis=1)), 95, axis=1)
    is_bar_row = (row_p98 <= 18.0) & (row_flat <= 4.0)

    top_px = 0
    while top_px < max_v and is_bar_row[top_px]:
        top_px += 1
    bot_px = 0
    while bot_px < max_v and is_bar_row[h - 1 - bot_px]:
        bot_px += 1

    # 校验顶边下方全宽水平直线阶跃 避免将游戏内暗角误判为黑边
    if top_px >= min_v:
        band = sub_v[min(h - 1, top_px + 1) : min(h, top_px + 8)]
        bar_lvl = float(np.median(sub_v[:top_px]))
        segs = np.array_split(band, 16, axis=1)
        if sum(1 for s in segs if float(s.mean()) >= bar_lvl + 7.0) < 8:
            top_px = 0
    else:
        top_px = 0

    # 底栏按钮常集中在右侧五段 因此放宽底部阶跃分段数并在近似对称时对齐顶边深度
    if bot_px >= min_v:
        band = sub_v[max(0, h - bot_px - 8) : max(1, h - bot_px - 1)]
        bar_lvl = float(np.median(sub_v[h - bot_px :]))
        segs = np.array_split(band, 16, axis=1)
        bot_jumped = sum(1 for s in segs if float(s.mean()) >= bar_lvl + 6.0)
        if top_px >= min_v and 0 <= (bot_px - top_px) <= int(round(h * 0.025)):
            bot_px = top_px
        elif bot_jumped < 5:
            if top_px >= min_v and bot_px >= top_px:
                bot_px = top_px
            else:
                bot_px = 0
    else:
        bot_px = 0

    min_h = max(8, int(round(w * min_bar_ratio)))
    max_h = int(w * 0.30)
    trim_y = max(2, int(h * 0.06))
    step_y = max(1, (h - 2 * trim_y) // 120)
    sub_h = frame_bgr[trim_y : h - trim_y : step_y, :, :].max(axis=2)
    col_p98 = np.percentile(sub_h, 98, axis=0)
    col_flat = np.percentile(np.abs(np.diff(sub_h.astype(np.int16), axis=0)), 95, axis=0)
    is_bar_col = (col_p98 <= 18.0) & (col_flat <= 4.0)

    left_px = 0
    while left_px < max_h and is_bar_col[left_px]:
        left_px += 1
    right_px = 0
    while right_px < max_h and is_bar_col[w - 1 - right_px]:
        right_px += 1

    if left_px >= min_h:
        band = sub_h[:, min(w - 1, left_px + 1) : min(w, left_px + 8)]
        bar_lvl = float(np.median(sub_h[:, :left_px]))
        segs = np.array_split(band, 16, axis=0)
        if sum(1 for s in segs if float(s.mean()) >= bar_lvl + 7.0) < 8:
            left_px = 0
    else:
        left_px = 0

    if right_px >= min_h:
        band = sub_h[:, max(0, w - right_px - 8) : max(1, w - right_px - 1)]
        bar_lvl = float(np.median(sub_h[:, w - right_px :]))
        segs = np.array_split(band, 16, axis=0)
        if sum(1 for s in segs if float(s.mean()) >= bar_lvl + 7.0) < 8:
            right_px = 0
    else:
        right_px = 0

    if top_px == 0 and bot_px == 0 and left_px == 0 and right_px == 0:
        return None
    in_w = w - left_px - right_px
    in_h = h - top_px - bot_px
    if in_w < 64 or in_h < 64:
        return None
    eff_aspect = (game_aspect or (w / h)) * (in_w / w) / (in_h / h)
    if not (1.15 <= eff_aspect <= 3.65):
        return None
    inside = frame_bgr[top_px + 2 : h - bot_px - 2, left_px + 2 : w - right_px - 2]
    if inside.size == 0:
        return None
    content = float((inside[::4, ::4, :3].max(axis=2) > LETTERBOX_DARK).mean())
    if content < 0.08:
        return None
    return (left_px / w, top_px / h, right_px / w, bot_px / h)


def detect_letterbox_bars(
    frame_bgr: np.ndarray, game_aspect: float | None = None
) -> tuple[float, float, float, float] | None:
    """Detect flat black letterbox or pillarbox bars prioritizing exact measured edge depth."""
    # 优先使用四边物理阶跃实测黑边深度 避免浅层预设比例提前截断更深的真实黑边
    measured = detect_bars_universal(frame_bgr, game_aspect=game_aspect)
    if measured is not None:
        return measured
    h, w = frame_bgr.shape[:2]
    if h < 64 or w < 64:
        return None
    game_w = float(w) if game_aspect is None else float(h) * float(game_aspect)
    for picture in LETTERBOX_PICTURES:
        if game_w / h > picture - SAME_ASPECT:
            continue
        size = (h - game_w / picture) / 2.0
        n = int(size) - 2
        if n < 4:
            continue
        top_band = frame_bgr[:n]
        bot_band = frame_bgr[h - n :]
        inside = frame_bgr[int(size) + 2 : h - int(size) - 2]
        if inside.size == 0:
            continue
        dark_top = float((top_band[::2, ::2, :3].max(axis=2) <= LETTERBOX_DARK).mean())
        dark_bot = float((bot_band[::2, ::2, :3].max(axis=2) <= LETTERBOX_DARK).mean())
        if min(dark_top, dark_bot) < LETTERBOX_DARK_SHARE:
            continue
        content = float((inside[::4, ::4, :3].max(axis=2) > LETTERBOX_DARK).mean())
        if content < LETTERBOX_CONTENT_SHARE:
            return None
        return (0.0, size / h, 0.0, size / h)
    return None


@dataclass(frozen=True)
class ScreenMapping:
    x0: float
    y0: float
    dx: float
    dy: float
    sx: float
    sy: float

    @classmethod
    def create(
        cls,
        shape: tuple[int, ...],
        anchor: str | float | tuple[str | float, str | float] = "center",
        game_aspect: float | None = None,
        bars: tuple[float, float, float, float] | None = None,
        base: tuple[int, int] = BASE_RESOLUTION,
    ) -> ScreenMapping:
        h, w = shape[:2]
        left, top, right, bottom = bars or (0.0, 0.0, 0.0, 0.0)
        raw_aspect = w / h
        eff_aspect = (game_aspect or raw_aspect) * (1.0 - left - right) / max(1e-6, 1.0 - top - bottom)
        # 未确认比例且检出纯上下黑边时 禁止推导超宽比例误入带鱼屏右移分支
        if (
            game_aspect is None
            and raw_aspect <= 16.0 / 9.0 + 0.02
            and (top + bottom) >= 0.025
            and (left + right) <= 0.005
        ):
            v_in = 1.0 - top - bottom
            scaled_narrow = 1.60 * v_in
            if (
                raw_aspect >= 16.0 / 9.0 - 0.04
                and abs(top - bottom) <= 0.025
                and any(abs(scaled_narrow - target) <= 0.03 for target in _LETTERBOX_NARROW_ASPECTS)
            ):
                eff_aspect = 16.0 / 10.0
            else:
                eff_aspect = min(eff_aspect, max(raw_aspect, 16.0 / 9.0))
        bw, bh = base
        if isinstance(anchor, (list, tuple)):
            v_raw, h_raw = anchor
            vert = ANCHOR_VALUES[v_raw] if isinstance(v_raw, str) else float(v_raw)
            horiz = ANCHOR_VALUES[h_raw] if isinstance(h_raw, str) else float(h_raw)
        else:
            vert = ANCHOR_VALUES[anchor] if isinstance(anchor, str) else float(anchor)
            horiz = 0.5
        dx = dy = 0.0
        canvas_w, canvas_h = float(bw), float(bh)
        if eff_aspect < bw / bh - SAME_ASPECT:
            canvas_h = bw / eff_aspect
            dy = vert * (canvas_h - bh)
        elif eff_aspect > bw / bh + SAME_ASPECT:
            canvas_w = bh * eff_aspect
            dx = horiz * (canvas_w - bw)
        x0, y0 = left * w, top * h
        sx = w * (1.0 - left - right) / canvas_w
        sy = h * (1.0 - top - bottom) / canvas_h
        return cls(x0=x0, y0=y0, dx=dx, dy=dy, sx=sx, sy=sy)

    def box(self, roi: tuple[int, int, int, int], shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        x, y, rw, rh = roi
        h, w = shape[:2]
        x0 = max(0, min(w, round(self.x0 + (x + self.dx) * self.sx)))
        y0 = max(0, min(h, round(self.y0 + (y + self.dy) * self.sy)))
        x1 = max(x0, min(w, round(self.x0 + (x + self.dx + rw) * self.sx)))
        y1 = max(y0, min(h, round(self.y0 + (y + self.dy + rh) * self.sy)))
        return x0, y0, x1, y1

    def cut(self, img: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
        x0, y0, x1, y1 = self.box(roi, img.shape)
        return img[y0:y1, x0:x1]


def crop_hud_top(
    img_bgr: np.ndarray,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
) -> np.ndarray:
    """Crop Evo's exact top-right HUD strip (1466, 46, 439, 90) with 21:9 right anchor."""
    asp = parse_aspect(aspect)
    resolved_bars = (
        detect_letterbox_bars(img_bgr, game_aspect=asp) if bars == "auto" else bars
    )
    mapper = ScreenMapping.create(img_bgr.shape, HUD_TOP_ANCHOR, asp, resolved_bars)
    return mapper.cut(img_bgr, HUD_TOP_ROI)


def crop_summary_numeric(
    img_bgr: np.ndarray,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
    include_teammates: bool = True,
) -> dict[str, np.ndarray]:
    """Crop up to 17 pure numeric fields from a post-match Summary screenshot."""
    asp = parse_aspect(aspect)
    resolved_bars = (
        detect_letterbox_bars(img_bgr, game_aspect=asp) if bars == "auto" else bars
    )
    m_top = ScreenMapping.create(img_bgr.shape, "top", asp, resolved_bars)
    m_center = ScreenMapping.create(img_bgr.shape, "center", asp, resolved_bars)

    crops: dict[str, np.ndarray] = {}
    for name, (roi, anchor) in SUMMARY_SELF_ROIS.items():
        mapper = m_top if anchor == "top" else m_center
        piece = mapper.cut(img_bgr, roi)
        if piece.size > 0:
            crops[name] = piece

    if include_teammates:
        for slot, dx in TEAMMATE_OFFSETS.items():
            for base_name in TEAMMATE_BASE_FIELDS:
                (x, y, rw, rh), _ = SUMMARY_SELF_ROIS[base_name]
                shifted = (x + dx, y, rw, rh)
                piece = m_center.cut(img_bgr, shifted)
                if piece.size > 0:
                    short = base_name.removeprefix("summary_")
                    crops[f"summary_{slot}_{short}"] = piece
    return crops


def crop_xp_numeric(
    img_bgr: np.ndarray,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
) -> dict[str, np.ndarray]:
    """Crop 12 split single-number fields from a Ranked XP screenshot."""
    asp = parse_aspect(aspect)
    resolved_bars = (
        detect_letterbox_bars(img_bgr, game_aspect=asp) if bars == "auto" else bars
    )
    m_top = ScreenMapping.create(img_bgr.shape, "top", asp, resolved_bars)
    m_bottom = ScreenMapping.create(img_bgr.shape, "bottom", asp, resolved_bars)

    crops: dict[str, np.ndarray] = {}
    for name, (roi, anchor) in XP_NUMERIC_ROIS.items():
        mapper = m_top if anchor == "top" else m_bottom
        piece = mapper.cut(img_bgr, roi)
        if piece.size > 0:
            crops[name] = piece
    return crops
