"""左下角五槽进化甲与血条一维提取 队友护盾状态识别与双向换血比解算"""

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
SELF_VITALS_SCAN_ROI: tuple[int, int, int, int] = (172, 980, 248, 64)
SELF_NAME_ALERT_ROI: tuple[int, int, int, int] = (172, 968, 240, 18)
SELF_BORDER_ALERT_ROI: tuple[int, int, int, int] = (172, 1024, 240, 10)
TEAMMATES_HP_ROI: tuple[int, int, int, int] = (115, 814, 195, 84)
TEAMMATES_VITALS_ROI: tuple[int, int, int, int] = (45, 776, 325, 150)
TEAMMATES_SWATCH_ROI: tuple[int, int, int, int] = (54, 790, 22, 118)

# 自身与队友五槽护甲等宽列索引表 用于一次向量化计算全部五槽避免循环开销
_SELF_SLOT_IDX = np.asarray(
    [np.arange(s0, s0 + 34, dtype=np.intp) for s0 in (5, 51, 98, 145, 191)],
    dtype=np.intp,
)
_MATE_SLOT_IDX = np.asarray(
    [np.arange(s0, s0 + 24, dtype=np.intp) for s0 in (3, 34, 66, 97, 129)],
    dtype=np.intp,
)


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
    self_state: str | None = None
    mate1_shield: int | None = None
    mate2_shield: int | None = None
    mate1_state: str | None = None
    mate2_state: str | None = None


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
    self_state: str | None = None
    mate1_shield: int | None = None
    mate2_shield: int | None = None
    mate1_state: str | None = None
    mate2_state: str | None = None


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


# 闭合色板常量 覆盖常规与红绿蓝三种色盲合法队友色相并排除导播纯绿与双红污染
_WARM_HUE_RANGE: tuple[float, float] = (24.0, 66.0)
_CYAN_BLUE_HUE_RANGE: tuple[float, float] = (155.0, 235.0)
_YELLOW_GREEN_HUE_RANGE: tuple[float, float] = (66.0, 92.0)
_MIN_TEAMMATE_HUE_SEP_DEG: float = 26.0


def _norm_valid_hue_deg(hue: float | None) -> float | None:
    if hue is None or isinstance(hue, bool):
        return None
    val = float(hue)
    if not math.isfinite(val):
        return None
    return val % 360.0


def _is_warm_teammate_hue(hue_deg: float) -> bool:
    return _WARM_HUE_RANGE[0] <= hue_deg <= _WARM_HUE_RANGE[1]


def _is_companion_teammate_hue(hue_deg: float) -> bool:
    return (
        (_CYAN_BLUE_HUE_RANGE[0] <= hue_deg <= _CYAN_BLUE_HUE_RANGE[1])
        or (_YELLOW_GREEN_HUE_RANGE[0] < hue_deg <= _YELLOW_GREEN_HUE_RANGE[1])
        or (hue_deg >= 305.0 or hue_deg <= 12.0)
    )


def validate_or_fallback_teammate_hues(
    h0: float | None,
    h1: float | None,
    *,
    default: tuple[float, float] = (176.0, 38.0),
) -> tuple[tuple[float, float], bool, str]:
    """校验双队友色相是否满足闭合色板物理守卫 异常时回退默认先验并返回原因码"""
    def_out = (float(default[0]) % 360.0, float(default[1]) % 360.0)
    v0 = _norm_valid_hue_deg(h0)
    v1 = _norm_valid_hue_deg(h1)

    if v0 is None and v1 is None:
        return def_out, True, "missing_hue"

    # 任一槽位缺失或非有限数时 合法单槽按互补默认补齐 否则整体回退
    if v0 is None or v1 is None:
        kept = v0 if v0 is not None else v1
        assert kept is not None
        if _is_warm_teammate_hue(kept):
            fill = def_out[0] if _is_companion_teammate_hue(def_out[0]) else (
                def_out[1] if _is_companion_teammate_hue(def_out[1]) else 176.0
            )
        elif _is_companion_teammate_hue(kept):
            fill = def_out[1] if _is_warm_teammate_hue(def_out[1]) else (
                def_out[0] if _is_warm_teammate_hue(def_out[0]) else 38.0
            )
        else:
            return def_out, True, "out_of_palette"
        return ((kept, fill) if v0 is not None else (fill, kept)), True, "partial_missing_hue"

    # 双槽色相过近或同色时判定为战队边框污染并回退默认色板
    if _hue_dist_deg(v0, v1) < _MIN_TEAMMATE_HUE_SEP_DEG:
        return def_out, True, "duplicate_hue"

    # 常规与全部色盲双队友色相必为恰好一暖黄橙槽配一合法伴随槽
    pair_ok = (
        (_is_warm_teammate_hue(v0) and _is_companion_teammate_hue(v1))
        or (_is_warm_teammate_hue(v1) and _is_companion_teammate_hue(v0))
    )
    if not pair_ok:
        return def_out, True, "out_of_palette"
    return (v0, v1), False, "ok"


def _last_run_hit_5(on_1d: np.ndarray) -> int:
    """五点整数滑窗定位水平亮条最右有效像素下标 未命中返回负一"""
    n = on_1d.shape[0]
    if n < 5:
        return -1
    u = on_1d.view(np.uint8)
    s5 = u[:-4] + u[1:-3] + u[2:-2] + u[3:-1] + u[4:]
    hits = np.flatnonzero(s5 >= 3)
    if hits.size == 0:
        return -1
    last_center = int(hits[-1]) + 2
    # 右端最后两列若仍点亮则顺延至实际白条最右像素 保持满血精确到一百
    end_idx = last_center
    for k in range(last_center + 1, min(n, last_center + 3)):
        if on_1d[k]:
            end_idx = k
        else:
            break
    return end_idx


def _extract_bar_fill_1d(strip_bgr: np.ndarray, ref_gray: float) -> int | None:
    """测量白色水平血条一维填充百分比 并拦截受击红闪帧"""
    if strip_bgr.size == 0 or strip_bgr.shape[1] < 20:
        return None
    w = strip_bgr.shape[1]
    mean_bgr = strip_bgr.mean(axis=0, dtype=np.float32)
    b = mean_bgr[:, 0]
    g = mean_bgr[:, 1]
    r = mean_bgr[:, 2]
    gray_1d = 0.114 * b + 0.587 * g + 0.299 * r
    cmax = np.maximum(np.maximum(b, g), r)
    cmin = np.minimum(np.minimum(b, g), r)
    chroma_1d = cmax - cmin

    # 遭遇受击红闪时整条血条泛红失效 直接诚实返回空值等待下一帧
    if int(np.count_nonzero((r - g) >= 55.0)) * 100 >= w * 45:
        return None

    # 兼容视频电视色域两百亮度白血条与高反光背景 避免亮墙抬高参考行误清零
    white_thr = min(192.0, max(158.0, ref_gray + 42.0))
    on = (gray_1d >= white_thr) & (chroma_1d <= 48.0)
    last_idx = _last_run_hit_5(on)
    if last_idx < 0:
        return 0
    val = int(round(((last_idx + 1) / float(w)) * 100.0))
    return 0 if val < 0 else (100 if val > 100 else val)


def _sum_slots_to_shield(
    col_on: np.ndarray,
    wht_on: np.ndarray,
    seg_c: np.ndarray,
    bg_diff: np.ndarray,
    bg_c: np.ndarray,
    *,
    extra_c_thr: float = 52.0,
    extra_diff_thr: float = 48.0,
    extra_dc_thr: float = 34.0,
) -> tuple[int, int]:
    """根据五槽布尔掩码应用单甲色一致性物理守卫并聚合护甲值"""
    n_seg = float(col_on.shape[1])
    c0 = float(np.count_nonzero(col_on[0])) / n_seg
    w0 = float(np.count_nonzero(wht_on[0])) / n_seg
    first_is_color = c0 >= 0.35
    first_is_white = (w0 >= 0.45) and (c0 < 0.20)

    on = col_on | wht_on
    # 物理守卫 首槽为彩色甲时后槽禁止白背景冒充白甲 首槽为一级白甲时三到五槽仅放行强彩度临时盾
    if first_is_color:
        on[1:] = col_on[1:]
    elif first_is_white:
        on[2:] = (
            col_on[2:]
            & (seg_c[2:] >= extra_c_thr)
            & (bg_diff[2:] >= extra_diff_thr)
            & (seg_c[2:] >= bg_c[2:] + extra_dc_thr)
        )

    fracs = np.count_nonzero(on, axis=1) / n_seg
    sh_total = 0.0
    active_slots = 0
    for k in range(5):
        f_k = float(fracs[k])
        if k > 0 and float(fracs[k - 1]) < 0.12:
            break
        if f_k >= 0.08:
            active_slots = k + 1
            sh_total += f_k * 25.0
    val = int(round(sh_total))
    val = 0 if val < 0 else (125 if val > 125 else val)
    return val, (active_slots if val > 0 else 0)


def _extract_self_shield_5slots(
    p_self: np.ndarray,
    ref_g: float,
    *,
    sh_y0: int = 12,
    bg_y0: int = 2,
) -> tuple[int, int]:
    """一次向量化测量自身五格固定宽度护甲 抑制亮背景白甲归零与透底色墙假阳性"""
    sh_bgr = p_self[sh_y0 : sh_y0 + 4, 5:238].mean(axis=0, dtype=np.float32)[_SELF_SLOT_IDX]
    bg_bgr = p_self[bg_y0 : bg_y0 + 4, 5:238].mean(axis=0, dtype=np.float32)[_SELF_SLOT_IDX].mean(axis=1)

    sb, sg, sr = sh_bgr[:, :, 0], sh_bgr[:, :, 1], sh_bgr[:, :, 2]
    sh_gray = 0.114 * sb + 0.587 * sg + 0.299 * sr
    sh_max = np.maximum(np.maximum(sb, sg), sr)
    sh_min = np.minimum(np.minimum(sb, sg), sr)
    sh_c = sh_max - sh_min

    bg_b = bg_bgr[:, 0:1]
    bg_g = bg_bgr[:, 1:2]
    bg_r = bg_bgr[:, 2:3]
    bg_c = np.maximum(np.maximum(bg_b, bg_g), bg_r) - np.minimum(np.minimum(bg_b, bg_g), bg_r)
    bg_luma = np.minimum(0.114 * bg_b + 0.587 * bg_g + 0.299 * bg_r, ref_g + 14.0)

    bg_diff = np.maximum(np.maximum(np.abs(sb - bg_b), np.abs(sg - bg_g)), np.abs(sr - bg_r))
    sh_white_thr = max(148.0, ref_g + 28.0)

    col_on = (sh_c >= 42.0) & (sh_max >= 118.0) & ((bg_diff >= 32.0) | (sh_c >= bg_c + 24.0))
    wht_on = (sh_gray >= sh_white_thr) & (sh_c <= 38.0) & ((sh_gray - bg_luma) >= 24.0)
    return _sum_slots_to_shield(col_on, wht_on, sh_c, bg_diff, bg_c)


def _find_self_hp_bar_ext(p_ext: np.ndarray, ref_g: float) -> tuple[int, int, int] | None:
    """在扩展纵带中自底向上定位左对齐实心白血条 兼容未标定拉伸画幅的纵向漂移"""
    strip = p_ext[24:62, 5:242]
    b = strip[:, :, 0].astype(np.float32)
    g = strip[:, :, 1].astype(np.float32)
    r = strip[:, :, 2].astype(np.float32)
    gray = 0.114 * b + 0.587 * g + 0.299 * r
    ch = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
    white_thr = min(192.0, max(158.0, ref_g + 42.0))
    on = (gray >= white_thr) & (ch <= 48.0)
    left_ok = on[:, :16].sum(axis=1) >= 8

    runs: list[tuple[int, int]] = []
    y = 4
    while y <= 34:
        if left_ok[y]:
            y0 = y
            while y + 1 <= 35 and left_ok[y + 1]:
                y += 1
            y1 = y
            if 3 <= (y1 - y0 + 1) <= 13:
                runs.append((y0, y1))
        y += 1

    w_bar = strip.shape[1]
    for y0, y1 in reversed(runs):
        # 拦截受击红闪行 防止误判为有效白血条
        rg_row = (r[y0 : y1 + 1].mean(axis=0) - g[y0 : y1 + 1].mean(axis=0))
        if int(np.count_nonzero(rg_row >= 55.0)) * 100 >= w_bar * 45:
            continue
        core = on[y0 : y1 + 1].mean(axis=0) >= 0.5
        last_idx = _last_run_hit_5(core)
        if last_idx < 14:
            continue
        bar_len = last_idx + 1
        if float(np.count_nonzero(core[:bar_len])) / float(bar_len) < 0.82:
            continue
        bar_luma = float(gray[y0 : y1 + 1, :bar_len].mean())
        dn0 = min(gray.shape[0] - 1, y1 + 2)
        dn1 = min(gray.shape[0], y1 + 5)
        if dn1 <= dn0:
            continue
        below_luma = float(gray[dn0:dn1, :bar_len].min(axis=0).mean())
        if (bar_luma - below_luma) < 28.0:
            continue
        up0 = max(0, y0 - 4)
        up1 = max(up0 + 1, y0 - 1)
        above_luma = float(gray[up0:up1, :bar_len].min(axis=0).mean())
        if (bar_luma - above_luma) < 22.0:
            continue
        hp_val = int(round((bar_len / float(w_bar)) * 100.0))
        hp_val = 1 if hp_val < 1 else (100 if hp_val > 100 else hp_val)
        return 24 + y0, 24 + y1, hp_val
    return None


def _is_self_knocked_frame(
    frame_bgr: np.ndarray,
    m_bl: ScreenMapping,
    p_self: np.ndarray,
    ref_g: float,
    self_shield: int,
) -> bool:
    """区分真实自身倒地黄红流血条与菜单遮挡或存活受击红闪"""
    if self_shield > 0 or ref_g > 72.0:
        return False

    hp_bgr = p_self[24:31, 5:242].mean(axis=0, dtype=np.float32)
    hb, hg, hr = hp_bgr[:, 0], hp_bgr[:, 1], hp_bgr[:, 2]
    h_max = np.maximum(np.maximum(hb, hg), hr)
    h_min = np.minimum(np.minimum(hb, hg), hr)
    h_chroma = h_max - h_min

    # 存活受击红闪左端仍带白色或粉白残血高蓝通道 倒地黄红流血条左端蓝通道极低
    if float(hb[:20].mean()) >= 78.0:
        return False

    bleed = (hr - hb >= 42.0) & (hr >= hg - 12.0) & (h_chroma >= 42.0) & (np.maximum(hr, hg) >= 100.0)
    yellow_gold = (hr >= 115.0) & (hg >= 90.0) & (hb <= 65.0) & (hr >= hg - 12.0)
    if int(np.count_nonzero(bleed)) < 14 or int(np.count_nonzero(bleed[:36])) < 9 or int(np.count_nonzero(yellow_gold[:44])) < 9:
        return False

    # 仅在有效流血列上对比上方暗衬底阶跃 保证残血倒地末段仍清晰可判
    bar_luma = float((0.114 * hb[bleed] + 0.587 * hg[bleed] + 0.299 * hr[bleed]).mean())
    mid_bgr = p_self[20:23, 5:242].mean(axis=0, dtype=np.float32)
    mid_luma = float((0.114 * mid_bgr[bleed, 0] + 0.587 * mid_bgr[bleed, 1] + 0.299 * mid_bgr[bleed, 2]).mean())
    hp_edge = bar_luma - mid_luma
    if hp_edge < 30.0:
        return False

    # 真实倒地卡必然伴随上方红字或下方独立红框 与存活受击红闪形成数量级隔离
    nm_patch = m_bl.cut(frame_bgr, SELF_NAME_ALERT_ROI)
    if nm_patch.size > 0 and nm_patch.shape[0] >= 4 and nm_patch.shape[1] >= 40:
        nm_s = nm_patch[::2, ::2]
        nr = nm_s[:, :, 2].astype(np.int16)
        ng = nm_s[:, :, 1].astype(np.int16)
        if float(np.count_nonzero((nr - ng >= 40) & (nr >= 85))) / float(nr.size) >= 0.07:
            return True

    bt_patch = m_bl.cut(frame_bgr, SELF_BORDER_ALERT_ROI)
    if bt_patch.size > 0 and bt_patch.shape[0] >= 2 and bt_patch.shape[1] >= 40:
        bt_s = bt_patch[:, ::2]
        br = bt_s[:, :, 2].astype(np.int16)
        bg = bt_s[:, :, 1].astype(np.int16)
        bot_red = float(np.count_nonzero((br - bg >= 45) & (br >= 95))) / float(br.size)
        if bot_red >= 0.20 and int(np.count_nonzero(yellow_gold)) >= 35 and hp_edge >= 45.0:
            return True
    return False


def _extract_mate_shield_5slots(
    tp_std: np.ndarray,
    y_hp_bot: int,
    hp_luma: float,
) -> int:
    """以白血条下沿精确定位护甲中心四行并一次向量化测五槽护甲"""
    y_sh0 = max(0, y_hp_bot - 12)
    y_sh1 = max(y_sh0 + 2, y_hp_bot - 8)
    sh_bgr = tp_std[y_sh0:y_sh1, 94:251].mean(axis=0, dtype=np.float32)[_MATE_SLOT_IDX]

    sb, sg, sr = sh_bgr[:, :, 0], sh_bgr[:, :, 1], sh_bgr[:, :, 2]
    sh_gray = 0.114 * sb + 0.587 * sg + 0.299 * sr
    sh_max = np.maximum(np.maximum(sb, sg), sr)
    sh_min = np.minimum(np.minimum(sb, sg), sr)
    sh_c = sh_max - sh_min

    # 取护甲条正上方纯暗卡面与右端空白板共同构建逐槽背景参照
    yp0 = max(0, y_hp_bot - 18)
    yp1 = max(yp0 + 1, y_hp_bot - 14)
    plate_bgr = tp_std[yp0:yp1, 94:251].mean(axis=0, dtype=np.float32)[_MATE_SLOT_IDX].mean(axis=1)
    p_luma = 0.114 * plate_bgr[:, 0] + 0.587 * plate_bgr[:, 1] + 0.299 * plate_bgr[:, 2]

    r_plate = tp_std[y_sh0:y_sh1, 253:265].mean(axis=(0, 1), dtype=np.float32)
    rp_luma = float(0.114 * r_plate[0] + 0.587 * r_plate[1] + 0.299 * r_plate[2])

    # 优先采用较暗一侧作为卡片底色 防止左侧昵称下缘抬高前两槽背景参考
    use_plate = p_luma <= (rp_luma + 16.0)
    bg_bgr = np.where(use_plate[:, None], plate_bgr, r_plate[None, :])
    bg_b = bg_bgr[:, 0:1]
    bg_g = bg_bgr[:, 1:2]
    bg_r = bg_bgr[:, 2:3]
    bg_luma = 0.114 * bg_b + 0.587 * bg_g + 0.299 * bg_r
    bg_c = np.maximum(np.maximum(bg_b, bg_g), bg_r) - np.minimum(np.minimum(bg_b, bg_g), bg_r)

    base_bg_g = min(rp_luma, float(p_luma.mean()))
    sh_white_thr = max(142.0, base_bg_g + 26.0, 0.72 * hp_luma)

    bg_diff = np.maximum(np.maximum(np.abs(sb - bg_b), np.abs(sg - bg_g)), np.abs(sr - bg_r))
    col_on = (sh_c >= 42.0) & (sh_max >= 112.0) & ((bg_diff >= 30.0) | (sh_c >= bg_c + 24.0))
    wht_on = (sh_gray >= sh_white_thr) & (sh_c <= 36.0) & ((sh_gray - bg_luma) >= 22.0)
    val, _ = _sum_slots_to_shield(
        col_on,
        wht_on,
        sh_c,
        bg_diff,
        bg_c,
        extra_c_thr=52.0,
        extra_diff_thr=46.0,
        extra_dc_thr=34.0,
    )
    return val


def _try_nominal_alive_mate(tp_std: np.ndarray, y_nom: int) -> tuple[int, int] | None:
    """标准位置一维快速路径 命中九成以上常规存活队友帧避免展开全带扫描"""
    # 常规无天赋位移下白血条中心位于 y_nom 实心主干覆盖 y_nom-2 至 y_nom+2 下沿位于 y_nom+3 或 +4
    mid_bgr = tp_std[y_nom - 2 : y_nom + 2, 94:251].mean(axis=0, dtype=np.float32)
    mb, mg, mr = mid_bgr[:, 0], mid_bgr[:, 1], mid_bgr[:, 2]
    m_gray = 0.114 * mb + 0.587 * mg + 0.299 * mr
    m_c = np.maximum(np.maximum(mb, mg), mr) - np.minimum(np.minimum(mb, mg), mr)
    on_1d = (m_gray >= 158.0) & (m_c <= 46.0)
    if int(np.count_nonzero(on_1d[:16])) < 8:
        return None
    last_idx = _last_run_hit_5(on_1d)
    if last_idx < 14:
        return None
    bar_len = last_idx + 1
    if float(np.count_nonzero(on_1d[:bar_len])) / float(bar_len) < 0.82:
        return None

    # 向下逐行锁定精确最后实心白行 y_hp_bot 并校验下方暗底与护甲上方暗卡板
    y_bot = y_nom + 1
    h_tot = tp_std.shape[0]
    while y_bot < min(h_tot - 3, y_nom + 7):
        row = tp_std[y_bot + 1, 94 : 94 + bar_len]
        rb = row[:, 0].astype(np.int16)
        rg = row[:, 1].astype(np.int16)
        rr = row[:, 2].astype(np.int16)
        r_g = (rb + (rg << 1) + rr) >> 2
        r_c = np.maximum(np.maximum(rb, rg), rr) - np.minimum(np.minimum(rb, rg), rr)
        if float(np.count_nonzero((r_g >= 152) & (r_c <= 48))) / float(bar_len) >= 0.65:
            y_bot += 1
        else:
            break

    bar_luma = float(m_gray[:bar_len].mean())
    dn_patch = tp_std[min(h_tot - 2, y_bot + 2) : min(h_tot, y_bot + 4), 94 : 94 + bar_len : 2]
    dn_bgr = dn_patch.mean(axis=(0, 1), dtype=np.float32)
    below_luma = float(0.114 * dn_bgr[0] + 0.587 * dn_bgr[1] + 0.299 * dn_bgr[2])
    if (bar_luma - below_luma) < 30.0:
        return None

    pl_patch = tp_std[max(0, y_bot - 18) : max(1, y_bot - 14), 94 : 94 + bar_len : 2]
    pl_bgr = pl_patch.mean(axis=(0, 1), dtype=np.float32)
    plate_luma = float(0.114 * pl_bgr[0] + 0.587 * pl_bgr[1] + 0.299 * pl_bgr[2])
    if (bar_luma - plate_luma) < 28.0:
        return None

    mate_hp = int(round((float(bar_len) / 157.0) * 100.0))
    mate_hp = 1 if mate_hp < 1 else (100 if mate_hp > 100 else mate_hp)
    mate_sh = _extract_mate_shield_5slots(tp_std, y_bot, bar_luma)
    return mate_hp, mate_sh


def _parse_teammate_slot_1d(
    tp_std: np.ndarray,
    y_nom: int,
    y_lo: int,
    y_hi: int,
) -> tuple[int | None, int | None, str | None]:
    """解析单个队友槽位血量 五槽护甲与存活倒地阵亡状态 空槽或遮挡严格返回空值"""
    # 优先走标准位置快速路径 命中常规存活帧直接返回
    fast_res = _try_nominal_alive_mate(tp_std, y_nom)
    if fast_res is not None:
        return fast_res[0], fast_res[1], "alive"

    h_tot = tp_std.shape[0]
    y_lo = max(14, y_lo)
    y_hi = min(h_tot - 6, y_hi)

    # 仅切片当前槽位纵向带并用整型移位计算无溢出亮度与彩度
    s0 = max(0, y_lo - 18)
    s1 = min(h_tot, y_hi + 6)
    band = tp_std[s0:s1, 94:251]
    b_i = band[:, :, 0].astype(np.int16)
    g_i = band[:, :, 1].astype(np.int16)
    r_i = band[:, :, 2].astype(np.int16)
    gray_2d = (b_i + (g_i << 1) + r_i) >> 2
    cmax_2d = np.maximum(np.maximum(b_i, g_i), r_i)
    cmin_2d = np.minimum(np.minimum(b_i, g_i), r_i)
    ch_2d = cmax_2d - cmin_2d

    # 三行整数滑动求和定位带垂直位移或极短残血的存活白血条
    o0 = y_lo - s0
    o1 = y_hi - s0
    g3 = gray_2d[o0 - 1 : o1] + gray_2d[o0 : o1 + 1] + gray_2d[o0 + 1 : o1 + 2]
    c3 = ch_2d[o0 - 1 : o1] + ch_2d[o0 : o1 + 1] + ch_2d[o0 + 1 : o1 + 2]
    below_dark = np.minimum(
        np.minimum(gray_2d[o0 + 2 : o1 + 3], gray_2d[o0 + 3 : o1 + 4]),
        gray_2d[o0 + 4 : o1 + 5],
    )

    white_on_2d = (g3 >= 474) & (c3 <= 138) & ((g3 - 3 * below_dark) >= 90)
    left_cnt = white_on_2d[:, :16].sum(axis=1)
    tot_cnt = white_on_2d.sum(axis=1)
    cand_rows = np.flatnonzero((left_cnt >= 7) & (tot_cnt >= 9))

    if cand_rows.size > 0:
        reps: list[int] = []
        for idx_c in range(cand_rows.size):
            r_cur = int(cand_rows[idx_c])
            if idx_c == cand_rows.size - 1 or int(cand_rows[idx_c + 1]) > r_cur + 1:
                reps.append(r_cur)

        best_alive: tuple[float, int, int, float] | None = None
        w_bar = gray_2d.shape[1]
        for r_idx in reps:
            on_1d = white_on_2d[r_idx]
            last_idx = _last_run_hit_5(on_1d)
            if last_idx < 8:
                continue
            bar_len = last_idx + 1
            fill_density = float(np.count_nonzero(on_1d[:bar_len])) / float(bar_len)
            if fill_density < 0.78:
                continue

            y_bot_rel = (y_lo + r_idx) - s0
            while y_bot_rel < gray_2d.shape[0] - 3:
                dn = y_bot_rel + 1
                dn_on = (gray_2d[dn, :bar_len] >= 152) & (ch_2d[dn, :bar_len] <= 48)
                if float(np.count_nonzero(dn_on)) / float(bar_len) >= 0.65:
                    y_bot_rel = dn
                else:
                    break

            y_hp_bot = s0 + y_bot_rel
            c_top = max(0, y_bot_rel - 4)
            bar_luma = float(gray_2d[c_top : y_bot_rel + 1, :bar_len].mean())
            below_luma = float(
                np.minimum(
                    gray_2d[min(gray_2d.shape[0] - 1, y_bot_rel + 2), :bar_len],
                    gray_2d[min(gray_2d.shape[0] - 1, y_bot_rel + 3), :bar_len],
                ).mean()
            )
            if (bar_luma - below_luma) < 30.0:
                continue
            plate_r0 = max(0, y_bot_rel - 18)
            plate_r1 = max(plate_r0 + 1, y_bot_rel - 14)
            plate_luma = float(gray_2d[plate_r0:plate_r1, :bar_len].mean())
            if (bar_luma - plate_luma) < 28.0:
                continue
            if bar_len < 22 and bar_len + 20 < w_bar:
                right_luma = float(gray_2d[c_top : y_bot_rel + 1, bar_len + 4 : min(w_bar, bar_len + 36)].mean())
                if (bar_luma - right_luma) < 42.0:
                    continue

            mid_r0 = max(0, y_bot_rel - 4)
            mid_r1 = max(mid_r0 + 1, y_bot_rel - 1)
            mid_g = gray_2d[mid_r0:mid_r1].mean(axis=0)
            mid_c = ch_2d[mid_r0:mid_r1].mean(axis=0)
            mid_on = (mid_g >= 158.0) & (mid_c <= 46.0)
            mid_last = _last_run_hit_5(mid_on)
            eff_len = (mid_last + 1) if mid_last >= 6 else bar_len
            y_center = float(y_hp_bot) - 3.0
            score = float(eff_len) + 30.0 * fill_density - 0.8 * abs(y_center - float(y_nom))
            if best_alive is None or score > best_alive[0]:
                best_alive = (score, y_hp_bot, eff_len, bar_luma)

        if best_alive is not None:
            _, y_hp_bot, eff_len, hp_luma = best_alive
            mate_hp = int(round((float(eff_len) / float(w_bar)) * 100.0))
            mate_hp = 1 if mate_hp < 1 else (100 if mate_hp > 100 else mate_hp)
            mate_sh = _extract_mate_shield_5slots(tp_std, y_hp_bot, hp_luma)
            return mate_hp, mate_sh, "alive"

    # 未检出存活白血条时 校验倒地黄红流血条 强垂直色彩阶跃与右侧黑底红绿三角
    b3 = b_i[o0 - 1 : o1] + b_i[o0 : o1 + 1] + b_i[o0 + 1 : o1 + 2]
    g3_c = g_i[o0 - 1 : o1] + g_i[o0 : o1 + 1] + g_i[o0 + 1 : o1 + 2]
    r3 = r_i[o0 - 1 : o1] + r_i[o0 : o1 + 1] + r_i[o0 + 1 : o1 + 2]
    bleed_2d = ((r3 - b3) >= 120) & (r3 >= g3_c - 36) & (c3 >= 126) & (np.maximum(r3, g3_c) >= 300)
    yg_2d = (r3 >= 345) & (g3_c >= 270) & (b3 <= 195) & (r3 >= g3_c - 36)
    b_left = bleed_2d[:, :24].mean(axis=1)
    b_frac = bleed_2d.mean(axis=1)
    yg_frac = yg_2d.mean(axis=1)
    ys_cand = np.arange(y_lo, y_hi + 1, dtype=np.float32)
    # 优先锁定靠近血条基准高度的黄红流血行 避免被上方纯红名字框抢占峰值
    b_scores = b_frac * 90.0 + yg_frac * 45.0 + b_left * 25.0 - 0.80 * np.abs(ys_cand - float(y_nom))
    b_peak = int(np.argmax(b_scores))
    best_b_frac = float(b_frac[b_peak])
    near_peak = np.flatnonzero((b_frac >= best_b_frac * 0.85) & (np.abs(np.arange(b_frac.size) - b_peak) <= 5))
    b_idx = int(near_peak[near_peak.size // 2]) if near_peak.size > 0 else b_peak
    y_bleed = y_lo + b_idx
    best_b_frac = float(b_frac[b_idx])
    best_b_left = float(b_left[b_idx])

    # 跨过六至七像素条带厚度检测上下紧邻卡片暗区色彩阶跃 既兼容橙红墙背景又拦截纯色墙空位
    b_rel = y_bleed - s0
    bar_cols = bleed_2d[b_idx]
    has_bar_step = False
    yg_left = 0.0
    left_white_stub = False
    if best_b_frac >= 0.04 and np.any(bar_cols):
        bar_b = float(b_i[b_rel, bar_cols].mean())
        bar_g = float(g_i[b_rel, bar_cols].mean())
        bar_r = float(r_i[b_rel, bar_cols].mean())
        step_up = 0.0
        for d_u in (5, 7):
            ur = max(0, b_rel - d_u)
            s_u = max(
                abs(bar_b - float(b_i[ur, bar_cols].mean())),
                abs(bar_g - float(g_i[ur, bar_cols].mean())),
                abs(bar_r - float(r_i[ur, bar_cols].mean())),
            )
            if s_u > step_up:
                step_up = s_u
        step_dn = 0.0
        for d_d in (4, 6):
            dr = min(gray_2d.shape[0] - 1, b_rel + d_d)
            s_d = max(
                abs(bar_b - float(b_i[dr, bar_cols].mean())),
                abs(bar_g - float(g_i[dr, bar_cols].mean())),
                abs(bar_r - float(r_i[dr, bar_cols].mean())),
            )
            if s_d > step_dn:
                step_dn = s_d
        has_bar_step = (step_up >= 32.0) and (step_dn >= 30.0)
        # 存活受击红闪左端仍带白色残血高蓝绿通道 倒地黄红条左端蓝通道极低
        left_white_stub = (float(b_i[b_rel, :14].mean()) >= 95.0) and (float(g_i[b_rel, :14].mean()) >= 95.0)
        yg_row = (r_i[b_rel, :36] >= 115) & (g_i[b_rel, :36] >= 90) & (b_i[b_rel, :36] <= 65) & (r_i[b_rel, :36] >= g_i[b_rel, :36] - 12)
        yg_left = float(np.count_nonzero(yg_row)) / 36.0

    # 右侧倒三角图标区 必须同时具备鲜红或扶起绿图标与暗底高对比 拒绝平滑纯色背景墙
    rt_y0 = max(0, y_bleed - 26)
    rt_y1 = min(h_tot, y_bleed + 10)
    rt_s = tp_std[rt_y0:rt_y1:2, 271:321:2]
    rb, rg, rr = rt_s[:, :, 0].astype(np.int16), rt_s[:, :, 1].astype(np.int16), rt_s[:, :, 2].astype(np.int16)
    rt_gray = (rb + (rg << 1) + rr) >> 2
    rt_red = float(np.count_nonzero((rr - rg >= 48) & (rr >= 100))) / float(max(1, rr.size))
    rt_grn = float(np.count_nonzero((rg - rr >= 26) & (rg - rb >= 24) & (rg >= 95))) / float(max(1, rg.size))
    rt_dark_frac = float(np.count_nonzero(rt_gray <= 56)) / float(max(1, rt_gray.size))
    rt_r_span = int(rr.max() - rr.min()) if rr.size else 0
    rt_g_span = int(rg.max() - rg.min()) if rg.size else 0
    rt_red_tri = (rt_red >= 0.11) and (rt_dark_frac >= 0.10) and (rt_r_span >= 85)
    rt_grn_tri = (rt_grn >= 0.08) and (rt_dark_frac >= 0.08) and (rt_g_span >= 85)

    # 卡片红框采样严格避开左侧传奇头像与下方血条 防止红发头像或受击红闪误触发倒地
    card_y0 = max(0, y_bleed - 26)
    card_y1 = max(card_y0 + 4, y_bleed - 11)
    card_s = tp_std[card_y0:card_y1:2, 90:260:2]
    cg, cr = card_s[:, :, 1].astype(np.int16), card_s[:, :, 2].astype(np.int16)
    rg_diff = cr - cg
    card_red = float(np.count_nonzero((rg_diff >= 35) & (cr >= 80))) / float(max(1, cr.size))
    card_red_span = int(rg_diff.max() - rg_diff.min()) if rg_diff.size else 0
    card_red_ok = (card_red >= 0.12) and (card_red_span >= 65)

    if not left_white_stub and has_bar_step and best_b_frac >= 0.08 and best_b_left >= 0.30 and (
        rt_red_tri or (card_red_ok and yg_left >= 0.20) or (rt_grn_tri and yg_left >= 0.40)
    ):
        return 0, 0, "knocked"
    if not left_white_stub and rt_red_tri and card_red_ok and has_bar_step and best_b_frac >= 0.04:
        return 0, 0, "knocked"

    # 校验阵亡待复活绿色卡片 覆盖右侧绿心电图与已拾旗运送绿框两种外观
    dy0 = max(0, y_nom - 18)
    dy1 = min(h_tot, y_nom + 10)
    d_s = tp_std[dy0:dy1:2, 88:255:2]
    db, dg, dr = d_s[:, :, 0].astype(np.int16), d_s[:, :, 1].astype(np.int16), d_s[:, :, 2].astype(np.int16)
    d_gray = (db + (dg << 1) + dr) >> 2
    d_grn = float(np.count_nonzero((dg - dr >= 20) & (dg - db >= 20) & (dg >= 95))) / float(max(1, dg.size))
    d_dark_frac = float(np.count_nonzero(d_gray <= 88)) / float(max(1, d_gray.size))
    d_g_span = int(dg.max() - dg.min()) if dg.size else 0

    rt_d_s = tp_std[max(0, y_nom - 28) : min(h_tot, y_nom + 10) : 2, 271:321:2]
    rdb, rdg, rdr = rt_d_s[:, :, 0].astype(np.int16), rt_d_s[:, :, 1].astype(np.int16), rt_d_s[:, :, 2].astype(np.int16)
    rt_d_gray = (rdb + (rdg << 1) + rdr) >> 2
    rt_d_grn = float(np.count_nonzero((rdg - rdr >= 24) & (rdg - rdb >= 22) & (rdg >= 95))) / float(max(1, rdg.size))
    rt_d_tri = (rt_d_grn >= 0.08) and (float(np.count_nonzero(rt_d_gray <= 58)) / float(max(1, rt_d_gray.size)) >= 0.10)

    bot_g_s = tp_std[min(h_tot - 4, y_nom + 4) : min(h_tot, y_nom + 10), 88:255:2]
    bg_b, bg_g, bg_r = bot_g_s[:, :, 0].astype(np.int16), bot_g_s[:, :, 1].astype(np.int16), bot_g_s[:, :, 2].astype(np.int16)
    bot_grn_border = float(np.count_nonzero((bg_g - bg_r >= 26) & (bg_g - bg_b >= 26) & (bg_g >= 100))) / float(max(1, bg_g.size))

    if d_grn >= 0.055 and d_dark_frac >= 0.25 and d_g_span >= 65 and (
        rt_d_tri or (d_grn >= 0.09 and bot_grn_border >= 0.15)
    ):
        return 0, 0, "dead"

    # 双排单排空槽或遮挡态诚实置空 严禁猜测阵亡或倒地
    return None, None, None


def _extract_swatch_hue_deg(
    sw_std: np.ndarray,
    sw_hsv: np.ndarray,
    y0: int,
    y1: int,
    mate_state: str | None,
    read_teammates: bool,
) -> float | None:
    """双层色标色相提取 存活态放行低饱和色盲粉紫并屏蔽下方升级横幅与倒地红闪"""
    if read_teammates and mate_state != "alive":
        return None
    sub = sw_std[y0:y1, :]
    cmax = np.maximum(np.maximum(sub[:, :, 0], sub[:, :, 1]), sub[:, :, 2])
    cmin = np.minimum(np.minimum(sub[:, :, 0], sub[:, :, 1]), sub[:, :, 2])
    ch = cmax.astype(np.int16) - cmin.astype(np.int16)
    h_cv = sw_hsv[y0:y1, :, 0]
    h_deg = h_cv.astype(np.float32) * 2.0

    if not read_teammates:
        # 未读队友状态时保守排除红闪区间 防止倒地告警污染色相
        non_red = (h_cv >= 14) & (h_cv <= 166)
        ys, xs = np.where((ch >= 55) & (cmax >= 110) & non_red)
        if len(xs) >= 18:
            h_med = _circular_hue_median_deg(h_deg[ys, xs].tolist())
            return round(float(h_med), 1) if h_med is not None else None
        return None

    # 第一层优先采样高饱和鲜明边框 存活态已排除倒地红闪故放行全色环
    ys, xs = np.where((ch >= 55) & (cmax >= 110))
    if len(xs) >= 18:
        h_med = _circular_hue_median_deg(h_deg[ys, xs].tolist())
        return round(float(h_med), 1) if h_med is not None else None

    # 第二层兜底低饱和色盲淡紫淡粉边框 取色度最高的四十五个像素抑制背景串色
    ys2, xs2 = np.where((ch >= 18) & (cmax >= 95))
    if len(xs2) >= 18:
        ch_vals = ch[ys2, xs2]
        if len(ch_vals) > 45:
            top_idx = np.argpartition(ch_vals, -45)[-45:]
            h_sel = h_deg[ys2[top_idx], xs2[top_idx]]
        else:
            h_sel = h_deg[ys2, xs2]
        h_med = _circular_hue_median_deg(h_sel.tolist())
        return round(float(h_med), 1) if h_med is not None else None
    return None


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
    """提取左下角自身与队友血量 五槽固定宽度护甲及状态 全色盲免疫"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.shape[0] < 200 or frame_bgr.shape[1] < 320:
        return SquadVitalsTick(float(t_sec), int(segment_id), None, None, None, valid=False)

    asp, resolved_bars = resolve_bars(frame_bgr, aspect=aspect, bars=bars)
    m_bl = ScreenMapping.create(frame_bgr.shape, VITALS_ANCHOR, asp, resolved_bars)
    scan_patch = m_bl.cut(frame_bgr, SELF_VITALS_SCAN_ROI)
    if scan_patch.size == 0 or scan_patch.shape[0] < 16 or scan_patch.shape[1] < 60:
        return SquadVitalsTick(float(t_sec), int(segment_id), None, None, None, valid=False)

    if scan_patch.shape[0] == 64 and scan_patch.shape[1] == 248:
        p_ext = scan_patch
    else:
        p_ext = cv2.resize(scan_patch, (248, 64), interpolation=cv2.INTER_LINEAR)
    p = p_ext[6:42]
    ref_bgr = p[2:6, 5:240:2].mean(axis=(0, 1), dtype=np.float32)
    ref_g = float(0.114 * ref_bgr[0] + 0.587 * ref_bgr[1] + 0.299 * ref_bgr[2])
    # 参考暗衬底过亮代表处于结算页大白屏或强光遮挡 直接拒绝输出伪血量
    if ref_g >= 180.0:
        return SquadVitalsTick(float(t_sec), int(segment_id), None, None, None, valid=False)

    hp_nom = _extract_bar_fill_1d(p[24:31, 5:242], ref_g)
    # 若标称血条下方出现更低实心白血条 说明未标定拉伸画幅发生纵向漂移 须重锚定血条与护甲带
    lower_hp: tuple[int, int, int] | None = None
    if hp_nom is None or hp_nom == 0:
        lower_hp = _find_self_hp_bar_ext(p_ext, ref_g)
    else:
        # 轻量预检左端下移带 常规对齐帧直接跳过全带扫描保持零开销
        low_left = p_ext[41:59, 5:21]
        ll_max = np.maximum(np.maximum(low_left[:, :, 0], low_left[:, :, 1]), low_left[:, :, 2])
        if int(np.count_nonzero(ll_max >= 158)) >= 16:
            lower_hp = _find_self_hp_bar_ext(p_ext, ref_g)

    shifted = False
    hp_y0 = 30
    hp_y1 = 38
    self_hp: int | None = hp_nom
    if lower_hp is not None and lower_hp[1] >= 42:
        hp_y0, hp_y1, self_hp = lower_hp
        shifted = True
    elif (hp_nom is None or hp_nom == 0) and lower_hp is not None:
        if hp_nom == 0:
            hp_y0, hp_y1, self_hp = lower_hp
            shifted = abs(hp_y1 - 38) >= 4

    self_shield: int | None
    shield_tier: int | None
    if not shifted:
        sh_val, sh_tier = _extract_self_shield_5slots(p_ext, ref_g, sh_y0=18, bg_y0=8)
        if sh_val == 0 and self_hp is not None and self_hp > 0:
            # 标称位置零甲时做上下两像素微寻峰 兼容十六比十一等轻微亚像素偏移
            for sy in (16, 17, 19, 20):
                v2, t2 = _extract_self_shield_5slots(p_ext, ref_g, sh_y0=sy, bg_y0=max(0, sy - 10))
                if v2 > sh_val:
                    sh_val, sh_tier = v2, t2
        self_shield, shield_tier = sh_val, sh_tier
    else:
        # 按左下锚定透视缩放推导拉伸压缩后的护甲纵向间距 并在两像素微窗内取峰
        y_bot_1080 = 980.0 + float(hp_y1)
        v_scale = max(0.62, min(1.05, (1080.0 - y_bot_1080) / 62.0))
        d_sh = int(round(18.0 * v_scale))
        sh_pred = max(4, min(hp_y0 - 5, hp_y1 - d_sh - 2))
        bg_gap = max(6, int(round(10.0 * v_scale)))
        bg_ref_y0 = max(0, sh_pred - bg_gap)
        rbgr = p_ext[bg_ref_y0 : bg_ref_y0 + 4, 5:240:2].mean(axis=(0, 1), dtype=np.float32)
        ref_g_sh = float(0.114 * rbgr[0] + 0.587 * rbgr[1] + 0.299 * rbgr[2])
        if ref_g_sh >= 180.0:
            self_shield, shield_tier = None, None
        else:
            best_sh = 0
            best_tier = 0
            for dy in (0, -1, 1, -2, 2):
                sy = sh_pred + dy
                if sy < 2 or sy + 4 > hp_y0 - 2:
                    continue
                v2, t2 = _extract_self_shield_5slots(p_ext, ref_g_sh, sh_y0=sy, bg_y0=max(0, sy - bg_gap))
                if v2 > best_sh:
                    best_sh, best_tier = v2, t2
            # 未标定偏移态下若仍未检出有效护甲信号 诚实返回空值绝不伪报零甲
            if best_sh == 0:
                self_shield, shield_tier = None, None
            else:
                self_shield, shield_tier = best_sh, best_tier

    self_state: str | None = None
    if self_hp is None or self_hp == 0:
        # 自身血条无白条时仅放行经流血条与红框双重确认的真实倒地 其余持甲遮挡或菜单一律拒识
        if _is_self_knocked_frame(frame_bgr, m_bl, p, ref_g, int(self_shield or 0)):
            self_hp = 0
            self_shield = 0
            shield_tier = 0
            self_state = "knocked"
        else:
            return SquadVitalsTick(float(t_sec), int(segment_id), None, None, None, valid=False)
    else:
        self_state = "alive"

    mate1_hp: int | None = None
    mate2_hp: int | None = None
    mate1_shield: int | None = None
    mate2_shield: int | None = None
    mate1_state: str | None = None
    mate2_state: str | None = None
    if read_teammates:
        tp = m_bl.cut(frame_bgr, TEAMMATES_VITALS_ROI)
        if tp.size > 0 and tp.shape[0] >= 40 and tp.shape[1] >= 80:
            if tp.shape[0] == 150 and tp.shape[1] == 325:
                tp_std = tp
            else:
                tp_std = cv2.resize(tp, (325, 150), interpolation=cv2.INTER_LINEAR)
            # 队友 1 基准白血条中心在局部 46 队友 2 在局部 112
            mate1_hp, mate1_shield, mate1_state = _parse_teammate_slot_1d(tp_std, y_nom=46, y_lo=26, y_hi=58)
            mate2_hp, mate2_shield, mate2_state = _parse_teammate_slot_1d(tp_std, y_nom=112, y_lo=92, y_hi=126)

    mate1_hue: float | None = None
    mate2_hue: float | None = None
    if sample_swatches:
        sw = m_bl.cut(frame_bgr, TEAMMATES_SWATCH_ROI)
        if sw.size > 0 and sw.shape[0] >= 30 and sw.shape[1] >= 8:
            sw_std = sw if (sw.shape[0] == 118 and sw.shape[1] == 22) else cv2.resize(sw, (22, 118), interpolation=cv2.INTER_LINEAR)
            sw_hsv = cv2.cvtColor(sw_std, cv2.COLOR_BGR2HSV)
            # 纵向收窄至四至四十四与六十八至一百零八行 避开卡片底部青色升级提示条
            mate1_hue = _extract_swatch_hue_deg(sw_std, sw_hsv, 4, 44, mate1_state, read_teammates)
            mate2_hue = _extract_swatch_hue_deg(sw_std, sw_hsv, 68, 108, mate2_state, read_teammates)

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
        self_state=self_state,
        mate1_shield=mate1_shield,
        mate2_shield=mate2_shield,
        mate1_state=mate1_state,
        mate2_state=mate2_state,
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
        if len(win) < 3:
            out.append(int(vals[i]))
        else:
            win.sort()
            out.append(int(win[len(win) // 2]))
    return out


def _mode_filter_state_opt(vals: list[str | None], radius: int = 1) -> list[str | None]:
    """对含空值的状态序列做三点多数决去噪 剥离单帧状态误跳"""
    n = len(vals)
    out: list[str | None] = []
    for i in range(n):
        cur = vals[i]
        if cur is None:
            out.append(None)
            continue
        win = [vals[j] for j in range(max(0, i - radius), min(n, i + radius + 1)) if vals[j] is not None]
        if len(win) < 3:
            out.append(cur)
            continue
        # 仅当相邻帧严格过半一致且不同于当前单帧时纠偏 防止吞掉真实状态切换
        counts: dict[str, int] = {}
        for st in win:
            counts[st] = counts.get(st, 0) + 1
        best_st, best_cnt = max(counts.items(), key=lambda kv: kv[1])
        out.append(best_st if best_cnt > len(win) // 2 else cur)
    return out


def solve_vitals_timeline(
    ticks: Sequence[SquadVitalsTick],
    fights: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[SolvedVitalsTick], list[float], list[FightVitalsSummary]]:
    """时序去噪全队血甲与状态序列 检出自身碎甲时刻并计算每波交火双向换血比"""
    if not ticks:
        return [], [], []

    by_seg: dict[int, list[int]] = {}
    for i, tk in enumerate(ticks):
        by_seg.setdefault(int(tk.segment_id), []).append(i)

    solved: list[SolvedVitalsTick | None] = [None] * len(ticks)
    shield_break_times: list[float] = []

    for seg_id, idxs in by_seg.items():
        n_seg = len(idxs)
        t_arr = [float(ticks[i].t) for i in idxs]
        keep = [bool(ticks[i].valid) for i in idxs]

        # 物理守卫 剔除持甲为零血的异常遮挡帧与瞬时全队骤降后三点五秒内回弹的界面半遮挡帧
        for k, gi in enumerate(idxs):
            if not keep[k]:
                continue
            tk = ticks[gi]
            if tk.self_hp == 0 and tk.self_shield is not None and tk.self_shield >= 15:
                keep[k] = False
                continue
            if tk.self_hp is not None and tk.self_state != "knocked":
                m1_low = tk.mate1_hp is None or tk.mate1_hp <= 5
                m2_low = tk.mate2_hp is None or tk.mate2_hp <= 5
                if m1_low and m2_low:
                    prev_hp = None
                    prev_had_mate = False
                    for j in range(k - 1, max(-1, k - 4), -1):
                        if keep[j] and ticks[idxs[j]].self_hp is not None and (t_arr[k] - t_arr[j]) <= 3.5:
                            prev_hp = ticks[idxs[j]].self_hp
                            prev_had_mate = ((ticks[idxs[j]].mate1_hp or 0) >= 20) or ((ticks[idxs[j]].mate2_hp or 0) >= 20)
                            break
                    next_hp = None
                    for j in range(k + 1, min(n_seg, k + 5)):
                        if keep[j] and ticks[idxs[j]].self_hp is not None and (t_arr[j] - t_arr[k]) <= 3.6:
                            next_hp = ticks[idxs[j]].self_hp
                            break
                    if (
                        prev_had_mate
                        and prev_hp is not None
                        and next_hp is not None
                        and (prev_hp - tk.self_hp) >= 45
                        and next_hp >= 75
                    ):
                        keep[k] = False

        raw_hp = [ticks[idxs[k]].self_hp if keep[k] else None for k in range(n_seg)]
        raw_sh = [ticks[idxs[k]].self_shield if keep[k] else None for k in range(n_seg)]
        raw_sst = [ticks[idxs[k]].self_state if keep[k] else None for k in range(n_seg)]
        raw_m1_hp = [ticks[idxs[k]].mate1_hp if keep[k] else None for k in range(n_seg)]
        raw_m2_hp = [ticks[idxs[k]].mate2_hp if keep[k] else None for k in range(n_seg)]
        raw_m1_sh = [ticks[idxs[k]].mate1_shield if keep[k] else None for k in range(n_seg)]
        raw_m2_sh = [ticks[idxs[k]].mate2_shield if keep[k] else None for k in range(n_seg)]
        raw_m1_st = [ticks[idxs[k]].mate1_state if keep[k] else None for k in range(n_seg)]
        raw_m2_st = [ticks[idxs[k]].mate2_state if keep[k] else None for k in range(n_seg)]

        # 三点时序中值滤波自动剥离打药白条单帧闪烁与受击火花噪点
        sm_hp = _median_filter_opt(raw_hp, radius=1)
        sm_sh = _median_filter_opt(raw_sh, radius=1)
        sm_sst = _mode_filter_state_opt(raw_sst, radius=1)
        sm_m1_hp = _median_filter_opt(raw_m1_hp, radius=1)
        sm_m2_hp = _median_filter_opt(raw_m2_hp, radius=1)
        sm_m1_sh = _median_filter_opt(raw_m1_sh, radius=1)
        sm_m2_sh = _median_filter_opt(raw_m2_sh, radius=1)
        sm_m1_st = _mode_filter_state_opt(raw_m1_st, radius=1)
        sm_m2_st = _mode_filter_state_opt(raw_m2_st, radius=1)

        prev_sh: int | None = None
        prev_t = -1e9
        last_break_t = -1e9
        for k, gi in enumerate(idxs):
            t_cur = t_arr[k]
            hp_v = sm_hp[k]
            sh_v = sm_sh[k]
            sst_v = sm_sst[k]
            if sst_v == "knocked":
                hp_v = 0
                sh_v = 0
            tier_v = int(math.ceil(sh_v / 25.0)) if (sh_v is not None and sh_v > 0) else (0 if sh_v == 0 else None)

            m1_hp_v, m1_sh_v, m1_st_v = sm_m1_hp[k], sm_m1_sh[k], sm_m1_st[k]
            if m1_st_v in ("knocked", "dead"):
                m1_hp_v = 0
                m1_sh_v = 0
            m2_hp_v, m2_sh_v, m2_st_v = sm_m2_hp[k], sm_m2_sh[k], sm_m2_st[k]
            if m2_st_v in ("knocked", "dead"):
                m2_hp_v = 0
                m2_sh_v = 0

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
                mate1_hp=m1_hp_v,
                mate2_hp=m2_hp_v,
                self_shield_broken=broke,
                self_state=sst_v,
                mate1_shield=m1_sh_v,
                mate2_shield=m2_sh_v,
                mate1_state=m1_st_v,
                mate2_state=m2_st_v,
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
