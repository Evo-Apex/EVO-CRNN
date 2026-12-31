"""左下角五槽进化甲与血条一维提取 队友色标采样与双向换血比解算"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from preprocess.screen_cropper import ScreenMapping
from .inmatch_hud import resolve_bars

# 1920x1080 左下角血甲与队友色标基准框 均按左下边缘锚定兼容宽屏与四比三拉伸画幅
VITALS_ANCHOR: tuple[str, str] = ("bottom", "left")
SELF_VITALS_ROI: tuple[int, int, int, int] = (172, 986, 248, 36)
TEAMMATES_HP_ROI: tuple[int, int, int, int] = (115, 814, 195, 84)
TEAMMATES_SWATCH_ROI: tuple[int, int, int, int] = (54, 790, 22, 118)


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


def _bgr_to_hue_deg(b: int, g: int, r: int) -> float:
    """纯标量快速将蓝绿红像素转换为零至三百六十度色相角"""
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
    """计算抗零度环绕翻转与离群值的稳定色相中位数"""
    if not hues_deg:
        return None
    rad = np.deg2rad(np.asarray(hues_deg, dtype=np.float64))
    mean_ang = math.degrees(math.atan2(float(np.median(np.sin(rad))), float(np.median(np.cos(rad))))) % 360.0
    # 围绕主向量做环绕展开后取精确中位数 避免零度与三百六十度交界翻转
    offsets = ((np.asarray(hues_deg, dtype=np.float64) - mean_ang + 180.0) % 360.0) - 180.0
    return float((mean_ang + float(np.median(offsets))) % 360.0)


def _extract_bar_fill_1d(strip_bgr: np.ndarray, ref_gray: float) -> int | None:
    """测量白色水平血条一维填充百分比 并拦截受击红闪帧"""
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
    """提取左下角自身血量 五槽固定宽度护甲与可选队友血条色标 全色盲免疫"""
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
    """对含空值的整数序列执行小窗口时序中值去噪"""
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
    """时序去噪血甲序列 检出自身碎甲时刻并计算每波交火双向换血比"""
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
