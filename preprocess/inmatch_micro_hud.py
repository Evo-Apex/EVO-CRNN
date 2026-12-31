"""Zero-PyTorch in-match micro-feature extractors for continuous-play post-match replay.

Implements M7-2 (bottom-left 5-slot armor & HP 1D projection), M7-3 (hot-path
96x96 minimap teammate blob extraction and post-match kinematic Ping stripping),
and M7-4 objective 3-second death diagnosis tag synthesis.

All hot-path extractors run in < 0.1 ms per frame with pure NumPy/OpenCV and
discard raw pixels immediately so non-recording ranked grinders get full replay
analytics with < 60 KB RAM overhead per match.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .inmatch_cropper import resolve_bars
from .map_register import MapAnchor, MapAtlasPyramid, MapTrackPoint, resolve_map_calib
from .minimap_vo import VoStep
from .screen_cropper import ScreenMapping

# 1920x1080 左下角血甲与队友色标基准框 均按左下边缘锚定兼容宽屏与四比三拉伸画幅
VITALS_ANCHOR: tuple[str, str] = ("bottom", "left")
SELF_VITALS_ROI: tuple[int, int, int, int] = (172, 986, 248, 36)
TEAMMATES_HP_ROI: tuple[int, int, int, int] = (115, 814, 195, 84)
TEAMMATES_SWATCH_ROI: tuple[int, int, int, int] = (54, 790, 22, 118)

_BLOB_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_BLOB_YY48, _BLOB_XX48 = np.ogrid[:48, :48]
_BLOB_RR48 = np.hypot(_BLOB_XX48 - 23.5, _BLOB_YY48 - 23.5)
_BLOB_VALID_FIXED_48 = (_BLOB_RR48 >= 3.0) & (_BLOB_XX48 >= 1) & (_BLOB_XX48 < 47) & (_BLOB_YY48 >= 1) & (_BLOB_YY48 < 47)
_BLOB_SELF_CONE_48 = (np.abs(_BLOB_XX48 - 23.5) <= 2.6) & (_BLOB_YY48 >= 18.5) & (_BLOB_YY48 <= 24.5)
_BLOB_VALID_ROT_48 = (_BLOB_RR48 >= 3.2) & (_BLOB_RR48 <= 21.8) & (~_BLOB_SELF_CONE_48)


@dataclass(frozen=True)
class SquadVitalsTick:
    t: float
    segment_id: int
    self_hp: int | None
    self_shield: int | None
    shield_tier: int | None
    mate1_hp: int | None = None
    mate2_hp: int | None = None
    mate1_hue: float | None = None
    mate2_hue: float | None = None
    valid: bool = True


@dataclass(frozen=True)
class SolvedVitalsTick:
    t: float
    segment_id: int
    self_hp: int | None
    self_shield: int | None
    shield_tier: int | None
    mate1_hp: int | None
    mate2_hp: int | None
    self_shield_broken: bool = False


@dataclass(frozen=True)
class FightVitalsSummary:
    fight_id: int
    entry_hp: int | None
    entry_shield: int | None
    damage_taken: int
    trade_ratio: float | None
    self_shield_breaks: int


@dataclass(frozen=True)
class MinimapBlob:
    dx_px: float
    dy_px: float
    b: int
    g: int
    r: int
    clamped: bool
    score: int


@dataclass(frozen=True)
class SquadSpreadPoint:
    t: float
    segment_id: int
    nearest_mate_m: float | None
    max_mate_m: float | None
    tracked_mates: int
    out_of_range_count: int
    mates_xy: list[tuple[float, float]]


@dataclass(frozen=True)
class DeathDiagnosisTag:
    kind: str
    label: str
    detail: str
    severity: str = "info"

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "label": self.label,
            "detail": self.detail,
            "severity": self.severity,
        }


def _bgr_to_hue_deg(b: int, g: int, r: int) -> float:
    """Fast scalar RGB to hue angle in [0, 360) without allocating OpenCV images."""
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    cmax = max(rf, gf, bf)
    cmin = min(rf, gf, bf)
    delta = cmax - cmin
    if delta <= 1e-6:
        return 0.0
    if cmax == rf:
        h = 60.0 * (((gf - bf) / delta) % 6.0)
    elif cmax == gf:
        h = 60.0 * (((bf - rf) / delta) + 2.0)
    else:
        h = 60.0 * (((rf - gf) / delta) + 4.0)
    return float(h % 360.0)


def _hue_dist_deg(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _circular_hue_median_deg(hues_deg: Sequence[float]) -> float | None:
    """Compute a wrap-safe circular hue estimate in [0, 360) rejecting outliers."""
    if not hues_deg:
        return None
    rad = np.deg2rad(np.asarray(hues_deg, dtype=np.float64))
    mean_ang = math.degrees(math.atan2(float(np.median(np.sin(rad))), float(np.median(np.cos(rad))))) % 360.0
    # 围绕主向量做环绕展开后取精确中位数 避免零度与三百六十度交界翻转
    offsets = ((np.asarray(hues_deg, dtype=np.float64) - mean_ang + 180.0) % 360.0) - 180.0
    return float((mean_ang + float(np.median(offsets))) % 360.0)


def _extract_bar_fill_1d(strip_bgr: np.ndarray, ref_gray: float) -> int | None:
    """Measure white horizontal HP bar fill percentage [0..100] with hit-flash protection."""
    if strip_bgr.size == 0 or strip_bgr.shape[1] < 20:
        return None
    w = strip_bgr.shape[1]
    b = strip_bgr[:, :, 0].astype(np.float32)
    g = strip_bgr[:, :, 1].astype(np.float32)
    r = strip_bgr[:, :, 2].astype(np.float32)
    gray_1d = (0.114 * b + 0.587 * g + 0.299 * r).mean(axis=0)
    chroma_1d = (np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)).mean(axis=0)

    # 遭遇受击红闪时整条血条泛红失效 直接诚实返回空值等待下一帧
    red_flash_frac = float(((r.mean(axis=0) - g.mean(axis=0)) >= 55.0).mean())
    if red_flash_frac >= 0.45:
        return None

    # 动态亮度门槛封顶于 220 避免雪地或闪光背景拉高参考行导致纯白血条被误清零
    white_thr = min(220.0, max(165.0, ref_gray + 75.0))
    on = (gray_1d >= white_thr) & (chroma_1d <= 48.0)
    if not np.any(on):
        return 0
    k7 = np.convolve(on.astype(np.float32), np.ones(7, dtype=np.float32) / 7.0, mode="same")
    hits = np.where(k7 >= 0.55)[0]
    if len(hits) == 0:
        return 0
    return int(np.clip(round((float(hits[-1] + 1) / float(w)) * 100.0), 0, 100))


def extract_squad_vitals_1d(
    frame_bgr: np.ndarray,
    *,
    t_sec: float = 0.0,
    segment_id: int = 0,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
    read_teammates: bool = True,
    sample_swatches: bool = False,
) -> SquadVitalsTick:
    """Extract self HP, 5-slot fixed-width armor shield, and optional teammate HP/color swatches (~0.025 ms).

    Colorblind-invariant: detects colored shields via pixel chroma and Level-1 white
    shields via brightness excess above the built-in dark HUD shelf directly above.
    """
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.shape[0] < 200 or frame_bgr.shape[1] < 320:
        return SquadVitalsTick(float(t_sec), int(segment_id), None, None, None, valid=False)

    asp, resolved_bars = resolve_bars(frame_bgr, aspect=aspect, bars=bars)
    m_bl = ScreenMapping.create(frame_bgr.shape, VITALS_ANCHOR, asp, resolved_bars)
    patch = m_bl.cut(frame_bgr, SELF_VITALS_ROI)
    if patch.size == 0 or patch.shape[0] < 10 or patch.shape[1] < 60:
        return SquadVitalsTick(float(t_sec), int(segment_id), None, None, None, valid=False)

    p = cv2.resize(patch, (248, 36), interpolation=cv2.INTER_LINEAR)
    ref_strip = p[2:6, 5:240]
    ref_g = float(np.median(cv2.cvtColor(ref_strip, cv2.COLOR_BGR2GRAY)))
    # 参考暗衬底过亮代表处于结算页大白屏或遮挡态 直接拒绝输出伪血量
    if ref_g >= 185.0:
        return SquadVitalsTick(float(t_sec), int(segment_id), None, None, None, valid=False)

    self_hp = _extract_bar_fill_1d(p[24:31, 5:242], ref_g)
    if self_hp is None:
        return SquadVitalsTick(float(t_sec), int(segment_id), None, None, None, valid=False)

    # 现代进化护甲采用五格固定物理宽度向右累加 每格二十五盾 逐槽测实心占比天然免疫全部色盲
    sh_strip = p[11:17, 5:238]
    sb = sh_strip[:, :, 0].astype(np.float32)
    sg = sh_strip[:, :, 1].astype(np.float32)
    sr = sh_strip[:, :, 2].astype(np.float32)
    sh_gray = (0.114 * sb + 0.587 * sg + 0.299 * sr).mean(axis=0)
    sh_max = np.maximum(np.maximum(sb, sg), sr).mean(axis=0)
    sh_min = np.minimum(np.minimum(sb, sg), sr).mean(axis=0)
    sh_chroma = sh_max - sh_min

    white_thr = min(220.0, max(165.0, ref_g + 75.0))
    sh_on = ((sh_chroma >= 45.0) & (sh_max >= 125.0)) | ((sh_gray >= white_thr) & (sh_chroma <= 40.0))

    slot_fills: list[float] = []
    for k in range(5):
        sx0 = int(round(k * 46.5)) + 5
        sx1 = min(sh_on.shape[0], int(round(k * 46.5)) + 39)
        seg = sh_on[sx0:sx1]
        slot_fills.append(float(seg.mean()) if seg.size else 0.0)

    sh_total = 0.0
    active_slots = 0
    for k, frac in enumerate(slot_fills):
        if k > 0 and slot_fills[k - 1] < 0.12:
            break
        if frac >= 0.08:
            active_slots = k + 1
            sh_total += frac * 25.0
    self_shield = int(np.clip(round(sh_total), 0, 125))
    shield_tier = active_slots if self_shield > 0 else 0

    mate1_hp: int | None = None
    mate2_hp: int | None = None
    if read_teammates:
        tp = m_bl.cut(frame_bgr, TEAMMATES_HP_ROI)
        if tp.size > 0 and tp.shape[0] >= 20 and tp.shape[1] >= 40:
            tp_std = cv2.resize(tp, (195, 84), interpolation=cv2.INTER_LINEAR)
            # 队友 1 血条位于基准 y 819 到 825 队友 2 血条位于基准 y 885 到 891
            mate1_hp = _extract_bar_fill_1d(tp_std[5:12, 8:185], ref_g)
            mate2_hp = _extract_bar_fill_1d(tp_std[71:78, 8:185], ref_g)

    mate1_hue: float | None = None
    mate2_hue: float | None = None
    if sample_swatches:
        sw = m_bl.cut(frame_bgr, TEAMMATES_SWATCH_ROI)
        if sw.size > 0 and sw.shape[0] >= 30 and sw.shape[1] >= 8:
            sw_std = cv2.resize(sw, (22, 118), interpolation=cv2.INTER_LINEAR)
            sw_hsv = cv2.cvtColor(sw_std, cv2.COLOR_BGR2HSV)
            for idx_m, (y0, y1) in enumerate(((0, 54), (64, 118))):
                sub = sw_std[y0:y1, :]
                cmax = np.maximum(np.maximum(sub[:, :, 0], sub[:, :, 1]), sub[:, :, 2])
                cmin = np.minimum(np.minimum(sub[:, :, 0], sub[:, :, 1]), sub[:, :, 2])
                ch = cmax.astype(np.int16) - cmin.astype(np.int16)
                h_cv = sw_hsv[y0:y1, :, 0]
                # 排除倒地流血红闪色相 仅采有效高饱和队友身份边框像素
                non_red = (h_cv >= 14) & (h_cv <= 166)
                ys, xs = np.where((ch >= 55) & (cmax >= 110) & non_red)
                if len(xs) >= 18:
                    hue_val = round(float(np.median(h_cv[ys, xs])) * 2.0, 1)
                    if idx_m == 0:
                        mate1_hue = hue_val
                    else:
                        mate2_hue = hue_val

    return SquadVitalsTick(
        t=round(float(t_sec), 3),
        segment_id=int(segment_id),
        self_hp=self_hp,
        self_shield=self_shield,
        shield_tier=shield_tier,
        mate1_hp=mate1_hp,
        mate2_hp=mate2_hp,
        mate1_hue=mate1_hue,
        mate2_hue=mate2_hue,
        valid=True,
    )


def _median_filter_opt(vals: list[int | None], radius: int = 1) -> list[int | None]:
    """Apply small odd-window median smoothing over optional integer sequences."""
    n = len(vals)
    out: list[int | None] = []
    for i in range(n):
        if vals[i] is None:
            out.append(None)
            continue
        win = [vals[j] for j in range(max(0, i - radius), min(n, i + radius + 1)) if vals[j] is not None]
        if not win:
            out.append(None)
        else:
            win.sort()
            out.append(int(win[len(win) // 2]))
    return out


def solve_vitals_timeline(
    ticks: Sequence[SquadVitalsTick],
    fights: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[SolvedVitalsTick], list[float], list[FightVitalsSummary]]:
    """Temporally denoise raw vitals ticks, detect own shield breaks, and score fight trade ratios."""
    if not ticks:
        return [], [], []

    by_seg: dict[int, list[int]] = {}
    for i, tk in enumerate(ticks):
        by_seg.setdefault(int(tk.segment_id), []).append(i)

    solved: list[SolvedVitalsTick | None] = [None] * len(ticks)
    shield_break_times: list[float] = []

    for seg_id, idxs in by_seg.items():
        raw_hp = [ticks[i].self_hp if ticks[i].valid else None for i in idxs]
        raw_sh = [ticks[i].self_shield if ticks[i].valid else None for i in idxs]
        raw_m1 = [ticks[i].mate1_hp if ticks[i].valid else None for i in idxs]
        raw_m2 = [ticks[i].mate2_hp if ticks[i].valid else None for i in idxs]

        # 三点时序中值滤波自动剥离打药白条单帧闪烁与受击火花噪点
        sm_hp = _median_filter_opt(raw_hp, radius=1)
        sm_sh = _median_filter_opt(raw_sh, radius=1)
        sm_m1 = _median_filter_opt(raw_m1, radius=1)
        sm_m2 = _median_filter_opt(raw_m2, radius=1)

        prev_sh: int | None = None
        prev_t = -1e9
        last_break_t = -1e9
        for k, gi in enumerate(idxs):
            t_cur = float(ticks[gi].t)
            hp_v = sm_hp[k]
            sh_v = sm_sh[k]
            tier_v = int(math.ceil(sh_v / 25.0)) if (sh_v is not None and sh_v > 0) else (0 if sh_v == 0 else None)
            broke = False
            if (
                prev_sh is not None
                and sh_v is not None
                and prev_sh >= 15
                and sh_v <= 2
                and 0.0 < (t_cur - prev_t) <= 4.0
                and (t_cur - last_break_t) >= 3.0
                and (hp_v is None or hp_v > 0)
            ):
                broke = True
                last_break_t = t_cur
                shield_break_times.append(round(t_cur, 3))
            if sh_v is not None:
                prev_sh = sh_v
                prev_t = t_cur
            solved[gi] = SolvedVitalsTick(
                t=round(t_cur, 3),
                segment_id=seg_id,
                self_hp=hp_v,
                self_shield=sh_v,
                shield_tier=tier_v,
                mate1_hp=sm_m1[k],
                mate2_hp=sm_m2[k],
                self_shield_broken=broke,
            )

    solved_out = [s for s in solved if s is not None]
    fight_summaries: list[FightVitalsSummary] = []
    if fights:
        for f in fights:
            fid = int(f.get("fight_id", 0))
            seg_f = f.get("segment_id")
            t0 = float(f.get("t_start", 0.0))
            t1 = float(f.get("t_last", t0))
            dmg_dealt = int(f.get("total_damage") or 0)
            win_ticks = [
                s
                for s in solved_out
                if (seg_f is None or s.segment_id == int(seg_f))
                and (t0 - 1.5 <= s.t <= t1 + 2.5)
                and s.self_hp is not None
                and s.self_shield is not None
            ]
            if not win_ticks:
                fight_summaries.append(FightVitalsSummary(fid, None, None, 0, None, 0))
                continue
            entry_hp = win_ticks[0].self_hp
            entry_sh = win_ticks[0].self_shield
            dmg_taken = 0
            n_breaks = 0
            prev_tot = int(win_ticks[0].self_hp or 0) + int(win_ticks[0].self_shield or 0)
            for s in win_ticks[1:]:
                if s.self_shield_broken:
                    n_breaks += 1
                cur_tot = int(s.self_hp or 0) + int(s.self_shield or 0)
                if cur_tot < prev_tot - 2:
                    dmg_taken += prev_tot - cur_tot
                prev_tot = cur_tot
            ratio = round(float(dmg_dealt) / float(dmg_taken), 2) if dmg_taken >= 5 else None
            fight_summaries.append(
                FightVitalsSummary(
                    fight_id=fid,
                    entry_hp=entry_hp,
                    entry_shield=entry_sh,
                    damage_taken=int(dmg_taken),
                    trade_ratio=ratio,
                    self_shield_breaks=n_breaks,
                )
            )
    return solved_out, shield_break_times, fight_summaries


def extract_minimap_teammate_blobs_96(
    mm_bgr_96: np.ndarray,
    *,
    is_rot: bool = False,
    top_k: int = 10,
) -> list[MinimapBlob]:
    """Extract compact high-chroma teammate candidate blobs from a 96x96 BGR minimap (~0.08 ms).

    Runs in the in-match hot path immediately before converting BGR to grayscale so
    raw color frames can be discarded while retaining sub-pixel teammate candidates.
    """
    if mm_bgr_96 is None or mm_bgr_96.ndim != 3 or mm_bgr_96.shape[:2] != (96, 96):
        return []
    sm = cv2.resize(mm_bgr_96, (48, 48), interpolation=cv2.INTER_AREA)
    # 局部七乘七均值饱和差分直接抑制大面积橙色岩浆与大范围毒雾染色
    bg = cv2.boxFilter(sm, ddepth=-1, ksize=(7, 7), normalize=True)
    diff_u8 = cv2.subtract(sm, bg)
    pb, pg, pr = diff_u8[:, :, 0], diff_u8[:, :, 1], diff_u8[:, :, 2]
    p_chroma = cv2.subtract(cv2.max(cv2.max(pb, pg), pr), cv2.min(cv2.min(pb, pg), pr))

    b_ch, g_ch, r_ch = sm[:, :, 0], sm[:, :, 1], sm[:, :, 2]
    cmax = cv2.max(cv2.max(b_ch, g_ch), r_ch)
    cmin = cv2.min(cv2.min(b_ch, g_ch), r_ch)
    raw_chroma = cv2.subtract(cmax, cmin)

    # 纯整数色相守卫剔除红橙跑毒引导线与敌火红点 保留全部金黄青绿蓝紫及色盲队友箭头
    r_i = r_ch.astype(np.int16)
    g_i = g_ch.astype(np.int16)
    b_i = b_ch.astype(np.int16)
    is_orange_red = ((r_i >= g_i) & (g_i >= b_i) & (2 * (g_i - b_i) < (r_i - b_i))) | (
        (r_i >= b_i) & (b_i > g_i) & (2 * (b_i - g_i) < (r_i - g_i))
    )
    valid_geom = _BLOB_VALID_ROT_48 if is_rot else _BLOB_VALID_FIXED_48
    valid = valid_geom & (p_chroma >= 24) & (raw_chroma >= 36) & (cmax >= 90) & (~is_orange_red)

    sc = np.where(valid, p_chroma, np.uint8(0))
    peaks = (sc >= 28) & (sc == cv2.dilate(sc, _BLOB_K5))
    ys, xs = np.nonzero(peaks)
    if len(xs) == 0:
        return []
    vals = sc[ys, xs]
    if len(xs) > top_k:
        ord_i = np.argsort(vals)[::-1][:top_k]
        xs, ys, vals = xs[ord_i], ys[ord_i], vals[ord_i]

    out: list[MinimapBlob] = []
    for x_i, y_i, v_i in zip(xs, ys, vals):
        x, y = int(x_i), int(y_i)
        y0, y1 = max(0, y - 1), min(48, y + 2)
        x0, x1 = max(0, x - 1), min(48, x + 2)
        w_sub = sc[y0:y1, x0:x1]
        ws = int(w_sub.sum())
        if ws > 0:
            col_s = w_sub.sum(axis=0)
            row_s = w_sub.sum(axis=1)
            cx48 = float(sum((x0 + k) * int(col_s[k]) for k in range(len(col_s)))) / float(ws)
            cy48 = float(sum((y0 + k) * int(row_s[k]) for k in range(len(row_s)))) / float(ws)
        else:
            cx48, cy48 = float(x), float(y)
        dx = (cx48 + 0.5) * 2.0 - 47.5
        dy = (cy48 + 0.5) * 2.0 - 47.5
        clamped = (abs(dx) >= 40.5 or abs(dy) >= 40.5) if (not is_rot) else (math.hypot(dx, dy) >= 39.5)
        out.append(
            MinimapBlob(
                dx_px=round(dx, 1),
                dy_px=round(dy, 1),
                b=int(b_ch[y, x]),
                g=int(g_ch[y, x]),
                r=int(r_ch[y, x]),
                clamped=bool(clamped),
                score=int(v_i),
            )
        )
    return out


def solve_teammate_spread_timeline(
    blobs_per_frame: Sequence[Sequence[MinimapBlob]],
    track_points: Sequence[MapTrackPoint],
    vo_steps: Sequence[VoStep],
    map_calib: dict[str, Any] | None = None,
    *,
    mate_hues_deg: Sequence[float] | None = None,
    vitals_ticks: Sequence[SquadVitalsTick] | None = None,
    anchors: Sequence[MapAnchor] | None = None,
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid | None = None,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
) -> list[SquadSpreadPoint]:
    """Track moving teammates in world coordinates while stripping static Pings and HUD overlays.

    Clamped border icons (r >= 40 px) are counted in out_of_range_count rather than
    fabricated into fake meter distances.
    """
    n = min(len(blobs_per_frame), len(track_points), len(vo_steps))
    if n == 0:
        return []

    entry = resolve_map_calib(map_calib)
    span_m = float(entry.get("span_meters") or 2288.84)
    tiers_4k = list(entry.get("minimap_sz4k_tiers") or [664, 830])
    default_sz4k = float(tiers_4k[1] if len(tiers_4k) >= 2 else tiers_4k[0])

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

    # 优先采用左下角实采队友边框色相 缺失时按常见高饱和队友色相做无监督聚类追踪
    eff_hues: list[float] = []
    if mate_hues_deg:
        eff_hues = [float(h) % 360.0 for h in mate_hues_deg if h is not None]
    elif vitals_ticks:
        m1_hs = [float(tk.mate1_hue) for tk in vitals_ticks if tk.mate1_hue is not None]
        m2_hs = [float(tk.mate2_hue) for tk in vitals_ticks if tk.mate2_hue is not None]
        h1_med = _circular_hue_median_deg(m1_hs)
        h2_med = _circular_hue_median_deg(m2_hs)
        if h1_med is not None:
            eff_hues.append(h1_med)
        if h2_med is not None:
            eff_hues.append(h2_med)

    anc_t = np.array([a.t for a in (anchors or []) if a.sz4k is not None and a.sz4k > 200.0], dtype=np.float64)
    anc_sz = np.array([a.sz4k for a in (anchors or []) if a.sz4k is not None and a.sz4k > 200.0], dtype=np.float64)
    if len(anc_t) > 1:
        ord_a = np.argsort(anc_t)
        anc_t = anc_t[ord_a]
        anc_sz = anc_sz[ord_a]

    atlas_b: np.ndarray | None = None
    if map_atlas_bgr is not None:
        pyr = MapAtlasPyramid.from_image(map_atlas_bgr)
        atlas_b = pyr.bgr_1024

    tracks: list[dict[str, Any]] = []
    active: list[int] = []
    clamped_counts: list[int] = [0] * n

    for i in range(n):
        pt = track_points[i]
        blobs = blobs_per_frame[i]
        if pt.minimap_xy is None or pt.minimap_state in ("lost", "skydive"):
            continue
        hdg = eff_headings[i] if use_rot else 0.0
        if use_rot and hdg is None:
            continue

        sz4k = float(np.interp(pt.t, anc_t, anc_sz)) if len(anc_t) else default_sz4k
        npp = (sz4k / 4096.0) / 96.0
        px, py = float(pt.minimap_xy[0]), float(pt.minimap_xy[1])
        hr = math.radians(float(hdg)) if use_rot else 0.0
        ch, sh = math.cos(hr), math.sin(hr)

        obs: list[tuple[float, float, float, float, int, float, int]] = []
        n_clamp_match = 0
        for bl in blobs:
            hb = _bgr_to_hue_deg(bl.b, bl.g, bl.r)
            # 暖橙岩浆与暖色地形频段提高彩度与响应门槛 防止静态暖地貌混入黄橙槽位
            if hb < 48.0 and ((max(bl.b, bl.g, bl.r) - min(bl.b, bl.g, bl.r)) < 56 or bl.score < 42):
                continue
            slot_id = 0
            if eff_hues:
                best_hd = 999.0
                matched_slot: int | None = None
                for si, mh in enumerate(eff_hues):
                    hd_v = _hue_dist_deg(hb, mh)
                    if hd_v <= 16.0 and hd_v < best_hd:
                        best_hd = hd_v
                        matched_slot = si
                if matched_slot is None:
                    continue
                slot_id = matched_slot
            else:
                if bl.score < 46 or not ((32.0 <= hb <= 245.0) or (270.0 <= hb <= 325.0)):
                    continue
                slot_id = int(hb // 60.0)

            if bl.clamped:
                n_clamp_match += 1
                continue

            wx = px + (ch * bl.dx_px - sh * bl.dy_px) * npp
            wy = py + (sh * bl.dx_px + ch * bl.dy_px) * npp
            if not (0.0 <= wx <= 1.0 and 0.0 <= wy <= 1.0):
                continue
            if atlas_b is not None:
                ax = min(1023, max(0, int(round(wx * 1023.0))))
                ay = min(1023, max(0, int(round(wy * 1023.0))))
                ab, ag, ar = int(atlas_b[ay, ax, 0]), int(atlas_b[ay, ax, 1]), int(atlas_b[ay, ax, 2])
                if max(abs(bl.b - ab), abs(bl.g - ag), abs(bl.r - ar)) < 48:
                    continue
            obs.append((wx, wy, bl.dx_px, bl.dy_px, slot_id, hb, bl.score))

        clamped_counts[i] = min(2, n_clamp_match)
        active = [tid for tid in active if (pt.t - tracks[tid]["last_t"]) <= 4.0 and tracks[tid]["seg"] == pt.segment_id]
        used_obs: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        for tid in active:
            tr = tracks[tid]
            dt = max(pt.t - tr["last_t"], 0.1)
            max_d = min(32.0, 8.0 + 11.0 * dt)
            lx, ly = tr["pts"][-1][2], tr["pts"][-1][3]
            for oi, (wx, wy, _, _, sm_i, hb, _) in enumerate(obs):
                if sm_i != tr["slot"]:
                    continue
                if _hue_dist_deg(hb, tr["hue"]) > 30.0:
                    continue
                dm = math.hypot(wx - lx, wy - ly) * span_m
                if dm <= max_d:
                    pairs.append((dm, tid, oi))
        pairs.sort()
        matched_t: set[int] = set()
        for _, tid, oi in pairs:
            if tid in matched_t or oi in used_obs:
                continue
            matched_t.add(tid)
            used_obs.add(oi)
            wx, wy, dx, dy, _, hb, sc = obs[oi]
            tracks[tid]["pts"].append((i, pt.t, wx, wy, dx, dy, sc))
            tracks[tid]["last_t"] = pt.t
        for oi, (wx, wy, dx, dy, sm_i, hb, sc) in enumerate(obs):
            if oi in used_obs:
                continue
            tid = len(tracks)
            tracks.append({"seg": pt.segment_id, "last_t": pt.t, "slot": sm_i, "hue": hb, "pts": [(i, pt.t, wx, wy, dx, dy, sc)]})
            active.append(tid)

    # 双坐标系运动学过滤 剔除世界静止的标点或信标以及屏幕静止的主播水印边框
    mate_tracks: list[tuple[float, dict[str, Any]]] = []
    for tr in tracks:
        pts = tr["pts"]
        if len(pts) < 6:
            continue
        dur = float(pts[-1][1] - pts[0][1])
        if dur < 6.0:
            continue
        xs = np.array([p[2] for p in pts], dtype=np.float64) * span_m
        ys = np.array([p[3] for p in pts], dtype=np.float64) * span_m
        dxs = np.array([p[4] for p in pts], dtype=np.float64)
        dys = np.array([p[5] for p in pts], dtype=np.float64)
        max_w = float(np.max(np.hypot(xs - xs[0], ys - ys[0])))
        net_w = float(math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
        std_w = float(math.hypot(xs.std(), ys.std()))
        std_scr = float(math.hypot(dxs.std(), dys.std()))
        if max_w >= 40.0 and std_w >= 10.5 and net_w >= 26.0 and std_scr >= 1.1:
            q = dur * math.log1p(len(pts)) * float(np.mean([p[6] for p in pts]))
            mate_tracks.append((q, tr))

    per_frame_slots: list[dict[int, tuple[float, float, float]]] = [{} for _ in range(n)]
    for q, tr in mate_tracks:
        sl = int(tr["slot"])
        for fi, _, wx, wy, _, _, _ in tr["pts"]:
            prev = per_frame_slots[fi].get(sl)
            if prev is None or q > prev[0]:
                per_frame_slots[fi][sl] = (q, wx, wy)

    out_points: list[SquadSpreadPoint] = []
    for i in range(n):
        pt = track_points[i]
        slot_vals = sorted(per_frame_slots[i].values(), key=lambda r: -r[0])
        mates_xy: list[tuple[float, float]] = []
        for _, wx, wy in slot_vals:
            if all(math.hypot(wx - kx, wy - ky) * span_m >= 10.0 for kx, ky in mates_xy):
                mates_xy.append((round(wx, 5), round(wy, 5)))
                if len(mates_xy) >= 2:
                    break
        dists: list[float] = []
        if pt.minimap_xy is not None and mates_xy:
            px, py = float(pt.minimap_xy[0]), float(pt.minimap_xy[1])
            dists = [math.hypot(wx - px, wy - py) * span_m for wx, wy in mates_xy]
        out_points.append(
            SquadSpreadPoint(
                t=round(float(pt.t), 3),
                segment_id=int(pt.segment_id),
                nearest_mate_m=round(min(dists), 1) if dists else None,
                max_mate_m=round(max(dists), 1) if dists else None,
                tracked_mates=len(mates_xy),
                out_of_range_count=int(clamped_counts[i]),
                mates_xy=mates_xy,
            )
        )
    return out_points


def build_death_diagnosis_tags(
    *,
    fights: Sequence[Mapping[str, Any]] | None = None,
    fight_vitals: Sequence[FightVitalsSummary] | None = None,
    spread_points: Sequence[SquadSpreadPoint] | None = None,
    track_points: Sequence[MapTrackPoint] | None = None,
    map_calib: dict[str, Any] | None = None,
    death_t: float | None = None,
    window_sec: float = 25.0,
) -> list[DeathDiagnosisTag]:
    """Synthesize objective 3-second top-bar death diagnosis tags strictly from observed data."""
    tags: list[DeathDiagnosisTag] = []
    entry = resolve_map_calib(map_calib)
    span_m = float(entry.get("span_meters") or 2288.84)

    eff_t = death_t
    if eff_t is None:
        if fights:
            eff_t = float(fights[-1].get("t_last", 0.0))
        elif track_points:
            eff_t = float(track_points[-1].t)
        elif spread_points:
            eff_t = float(spread_points[-1].t)
    if eff_t is None:
        return tags

    # 1 终波双向换血比与接战残甲诊断
    if fights and fight_vitals:
        fv_map = {fv.fight_id: fv for fv in fight_vitals}
        last_f = fights[-1]
        if abs(eff_t - float(last_f.get("t_last", -1e9))) <= window_sec + 10.0:
            fv = fv_map.get(int(last_f.get("fight_id", 0)))
            dealt = int(last_f.get("total_damage") or 0)
            if fv is not None and fv.damage_taken >= 25:
                sev = "critical" if dealt < fv.damage_taken * 0.65 else ("info" if dealt >= fv.damage_taken * 1.25 else "warn")
                tags.append(
                    DeathDiagnosisTag(
                        kind="final_trade",
                        label=f"终波换血 {dealt}:{fv.damage_taken}",
                        detail=f"最终交火打出 {dealt} 伤害 承受约 {fv.damage_taken} 伤害",
                        severity=sev,
                    )
                )
            if fv is not None and fv.entry_shield is not None and fv.entry_shield <= 35:
                tags.append(
                    DeathDiagnosisTag(
                        kind="low_entry_shield",
                        label=f"残甲 {fv.entry_shield} 盾接战",
                        detail=f"最终交火起手护甲仅 {fv.entry_shield}",
                        severity="warn",
                    )
                )

    # 2 终局阵型脱节距离诊断
    if spread_points:
        near_pts = [p for p in spread_points if (eff_t - window_sec) <= p.t <= (eff_t + 3.0)]
        dists = [p.nearest_mate_m for p in near_pts if p.nearest_mate_m is not None]
        oor_frames = sum(1 for p in near_pts if p.out_of_range_count > 0 and p.tracked_mates == 0)
        if dists:
            med_d = float(np.median(dists))
            if med_d >= 65.0:
                tags.append(
                    DeathDiagnosisTag(
                        kind="squad_spread",
                        label=f"倒地距队友 {med_d:.0f}m",
                        detail=f"终局前最近队友中位距离 {med_d:.0f} 米",
                        severity="critical" if med_d >= 100.0 else "warn",
                    )
                )
        elif oor_frames >= 3:
            tags.append(
                DeathDiagnosisTag(
                    kind="squad_spread_oor",
                    label="队友超出 200m 脱节",
                    detail="终局前队友箭头持续贴靠小地图外框",
                    severity="critical",
                )
            )

    # 3 终局圈外抗毒倒地诊断 仅在存在已验证安全区坐标时触发
    if track_points:
        near_trk = [
            p
            for p in track_points
            if (eff_t - window_sec) <= p.t <= (eff_t + 3.0)
            and p.minimap_xy is not None
            and p.safe_zone is not None
            and p.minimap_state == "locked"
        ]
        if near_trk:
            last_p = near_trk[-1]
            sz = last_p.safe_zone
            assert last_p.minimap_xy is not None and sz is not None
            dist_c = math.hypot(last_p.minimap_xy[0] - float(sz["cx"]), last_p.minimap_xy[1] - float(sz["cy"]))
            outside_m = (dist_c - float(sz["r"])) * span_m
            if outside_m >= 15.0:
                tags.append(
                    DeathDiagnosisTag(
                        kind="outside_safe_zone",
                        label=f"圈外倒地 距圈边 {outside_m:.0f}m",
                        detail=f"终局锁定轨迹位于安全区外约 {outside_m:.0f} 米",
                        severity="critical",
                    )
                )

    return tags
