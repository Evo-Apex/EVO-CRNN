"""基于底图差分与卡尔曼滤波的队友定位与超距方位解算模块"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from inmatch_micro_hud import SquadVitalsTick, _circular_hue_median_deg, _hue_dist_deg
from replay_vision.atlas import (
    MapAnchor,
    MapAtlasPyramid,
    MapTrackPoint,
    _derotate_any_96,
    align_minimap_and_atlas_96,
    resolve_map_calib,
)
from replay_vision.minimap_vo import VoStep

_YY96, _XX96 = np.ogrid[:96, :96]
_RR96 = np.hypot(_XX96 - 47.5, _YY96 - 47.5)
_VALID_FIXED_96 = (_RR96 >= 2.2) & (_XX96 >= 1) & (_XX96 < 95) & (_YY96 >= 1) & (_YY96 < 95)
# 旋转小地图中心扩大排除半径 防止自身箭头与视锥边缘反旋后误认青蓝队友
_VALID_ROT_96 = (_RR96 >= 5.2) & (_RR96 <= 44.5)
_EYE4 = np.eye(4, dtype=np.float64)
_H_POS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
_SRC_RANK = {"fullmap": 3, "atlas_96": 2, "kalman": 1}
_ST_RANK = {"live": 3, "knocked": 2, "estimated": 1}


@dataclass(frozen=True)
class TeammateSlotFix:
    """单个队友槽位在某一帧的解算坐标与状态"""
    slot: int
    xy: tuple[float, float]
    dist_m: float | None
    state: str
    source: str


@dataclass(frozen=True)
class TeammateOorBearing:
    """超距队友在小地图边缘对应的顺时针真北方位角"""
    slot: int
    bearing_deg: float


@dataclass(frozen=True)
class TeammateTrackPoint:
    """单帧双队友定位结果 前七个字段与阵型间距结构保持一致"""
    t: float
    segment_id: int
    nearest_mate_m: float | None
    max_mate_m: float | None
    tracked_mates: int
    out_of_range_count: int
    mates_xy: list[tuple[float, float]]
    mates: list[TeammateSlotFix]
    oor_slots: list[TeammateOorBearing]


def encode_minimap_crcb_48(mm_bgr_96: np.ndarray | None) -> np.ndarray | None:
    """将九十六像素彩色小地图色度下采样为四十八像素双通道数组"""
    if mm_bgr_96 is None:
        return None
    arr = np.asarray(mm_bgr_96)
    if arr.size == 0 or arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        return None
    if arr.shape[:2] != (96, 96):
        arr = cv2.resize(arr, (96, 96), interpolation=cv2.INTER_AREA)
    crcb = cv2.cvtColor(arr, cv2.COLOR_BGR2YCrCb)[:, :, 1:3]
    return np.ascontiguousarray(cv2.resize(crcb, (48, 48), interpolation=cv2.INTER_AREA), dtype=np.uint8)


def reconstruct_bgr_96_from_y_crcb(frame_96: np.ndarray | None, crcb_48: np.ndarray | None) -> np.ndarray | None:
    """从灰度亮度图与四十八像素色度缓存还原九十六像素彩色小地图"""
    if frame_96 is None:
        return None
    arr = np.asarray(frame_96)
    if arr.dtype != np.uint8 or arr.size == 0:
        return None
    if arr.ndim == 3 and arr.shape == (96, 96, 3):
        return arr
    if arr.ndim == 2 and arr.shape == (96, 96) and crcb_48 is not None:
        cb = np.asarray(crcb_48)
        if cb.ndim == 3 and cb.shape == (48, 48, 2) and cb.dtype == np.uint8:
            ycrcb = np.dstack((arr, cv2.resize(cb, (96, 96), interpolation=cv2.INTER_LINEAR)))
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return None


def extract_teammate_candidates_atlas_96(
    mm_bgr_96: np.ndarray,
    atlas_bgr_96: np.ndarray,
    *,
    eff_hues: Sequence[float],
    eff_hue_origins: Sequence[int | None],
    is_rot: bool = False,
    heading_deg: float | None = None,
    dead_slots: Sequence[int] = (),
    already_aligned: bool = False,
    from_crcb: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """用底图差分与局部差分双滤波提取小地图内场及边缘队友候选点"""
    if (
        mm_bgr_96 is None or atlas_bgr_96 is None
        or mm_bgr_96.shape != (96, 96, 3) or mm_bgr_96.dtype != np.uint8
        or atlas_bgr_96.shape != (96, 96, 3) or atlas_bgr_96.dtype != np.uint8
    ):
        return [], []
    if is_rot and not already_aligned and heading_deg is None:
        return [], []
    work_mm = _derotate_any_96(mm_bgr_96, float(heading_deg)) if (is_rot and not already_aligned) else mm_bgr_96
    mm_f = work_mm.astype(np.float32)
    diff_atlas = np.linalg.norm(mm_f - atlas_bgr_96.astype(np.float32), axis=2)
    bg_11 = cv2.boxFilter(work_mm, ddepth=-1, ksize=(11, 11), normalize=True)
    diff_local = np.linalg.norm(mm_f - bg_11.astype(np.float32), axis=2)
    hsv = cv2.cvtColor(work_mm, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0].astype(np.float32) * 2.0, hsv[:, :, 1], hsv[:, :, 2]
    # 局内色度下采样还原适当放宽饱和度与局部差分门槛 补偿四十八像素色度衰减
    min_local = 28.0 if from_crcb else 34.0
    min_sat = 70 if from_crcb else 92
    min_warm_sat = 88.0 if from_crcb else 115.0
    # 双重差分同时剔除静态亮地形与大面积橙色毒雾
    valid_geom = _VALID_ROT_96 if is_rot else _VALID_FIXED_96
    fg = (valid_geom & (diff_atlas >= 50.0) & (diff_local >= min_local) & (ss >= min_sat) & (vv >= 102)).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    h_list = [float(h) % 360.0 for h in eff_hues]
    o_list = list(eff_hue_origins)
    dead_set = {int(s) for s in dead_slots}
    interior: list[dict[str, Any]] = []
    clamped_out: list[dict[str, Any]] = []
    for lbl in range(1, n_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bx, by = int(stats[lbl, cv2.CC_STAT_LEFT]), int(stats[lbl, cv2.CC_STAT_TOP])
        bw, bh = int(stats[lbl, cv2.CC_STAT_WIDTH]), int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if area < 2 or area > 26 or bw > 10 or bh > 10 or max(bw, bh) / max(1, min(bw, bh)) > 2.6:
            continue
        cm = labels[by : by + bh, bx : bx + bw] == lbl
        lw = diff_local[by : by + bh, bx : bx + bw][cm]
        aw = diff_atlas[by : by + bh, bx : bx + bw][cm]
        ys_l, xs_l = np.nonzero(cm)
        ws = float(lw.sum())
        cx = bx + (float((xs_l * lw).sum()) / ws if ws > 1e-6 else float(xs_l.mean()))
        cy = by + (float((ys_l * lw).sum()) / ws if ws > 1e-6 else float(ys_l.mean()))
        dx, dy = cx - 47.5, cy - 47.5
        clamped = (abs(dx) >= 40.5 or abs(dy) >= 40.5) if (not is_rot) else (math.hypot(dx, dy) >= 35.5)
        if area < (2 if clamped else 3):
            continue
        med_h = _circular_hue_median_deg(hh[by : by + bh, bx : bx + bw][cm].tolist())
        if med_h is None:
            continue
        med_s = float(np.median(ss[by : by + bh, bx : bx + bw][cm]))
        pk_a, pk_l = float(aw.max()), float(lw.max())
        # 剔除红火点 仅放行匹配已知色盲队友色标的红色候选
        if (med_h < 16.0 or med_h > 330.0) and (not h_list or min(_hue_dist_deg(med_h, mh) for mh in h_list) > 14.0):
            continue
        hd_best = 999.0
        if h_list:
            best_si: int | None = None
            for si, mh in enumerate(h_list):
                hd = _hue_dist_deg(med_h, mh)
                if hd <= 22.0 and hd < hd_best:
                    hd_best, best_si = hd, si
            if best_si is None or (med_h < 48.0 and (med_s < min_warm_sat or pk_l < 42.0)):
                continue
            orig = o_list[best_si] if best_si < len(o_list) else best_si
            if clamped and (hd_best > 16.0 or pk_a < 58.0 or (orig is not None and int(orig) in dead_set)):
                continue
            slot = int(orig) if orig in (0, 1) else (best_si if best_si in (0, 1) else 0)
            hue_aff = max(0.0, 1.0 - hd_best / 22.0)
        else:
            if clamped or pk_a < 68.0 or pk_l < 48.0 or not ((32.0 <= med_h <= 245.0) or (270.0 <= med_h <= 325.0)):
                continue
            slot, hue_aff = (0 if med_h >= 60.0 else 1), 0.5
        area_aff = 1.0 if 4 <= area <= 18 else max(0.4, 1.0 - abs(area - 11.0) * 0.05)
        score = (0.55 * min(pk_l / 90.0, 1.6) + 0.45 * min(pk_a / 110.0, 1.6)) * (0.45 + 0.55 * hue_aff) * area_aff * 100.0
        cand = {
            "slot": slot, "dx": round(dx, 3), "dy": round(dy, 3), "area": area,
            "hue": round(med_h, 2), "sat": round(med_s, 1),
            "hue_dist": round(hd_best, 2) if h_list else None,
            "pk_atlas": round(pk_a, 2), "pk_local": round(pk_l, 2),
            "clamped": bool(clamped),
            "bearing_deg": round((math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0, 2),
            "score": round(score, 2),
        }
        (clamped_out if clamped else interior).append(cand)
    return interior, clamped_out


class _KalmanSlot2D:
    """单槽位常速度二维卡尔曼滤波器"""

    def __init__(self, span_m: float) -> None:
        self.span_m = max(span_m, 1.0)
        self.max_spd = 14.0 / self.span_m
        self.r_mm = (4.5 / self.span_m) ** 2
        self.r_fm = (2.5 / self.span_m) ** 2
        self.q_pos = (1.5 / self.span_m) ** 2
        self.q_vel = (4.0 / self.span_m) ** 2
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.meas_count = 0
        self.x = np.zeros(4, dtype=np.float64)
        self.p = _EYE4 * 1e-2
        self.last_step_t = self.last_meas_t = -1e9

    def _clamp_vel(self) -> None:
        spd = math.hypot(float(self.x[2]), float(self.x[3]))
        if spd > self.max_spd and spd > 1e-9:
            self.x[2] *= self.max_spd / spd
            self.x[3] *= self.max_spd / spd

    def init_pos(self, wx: float, wy: float, t: float, r_var: float) -> None:
        self.x[:] = (wx, wy, 0.0, 0.0)
        self.p = np.diag([r_var, r_var, (6.0 / self.span_m) ** 2, (6.0 / self.span_m) ** 2])
        self.initialized, self.meas_count, self.last_step_t, self.last_meas_t = True, 1, t, t

    def predict(self, t: float) -> None:
        dt = max(0.0, t - self.last_step_t)
        self.last_step_t = t
        if not self.initialized or dt <= 0.0:
            return
        f = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        self.x = f @ self.x
        self._clamp_vel()
        self.p = f @ self.p @ f.T + np.diag([self.q_pos * dt, self.q_pos * dt, self.q_vel * dt, self.q_vel * dt])
        self.p = 0.5 * (self.p + self.p.T)
        self.p[0, 0], self.p[1, 1] = min(self.p[0, 0], 1.0), min(self.p[1, 1], 1.0)

    def update(self, wx: float, wy: float, t: float, r_var: float) -> None:
        z = np.array([wx, wy], dtype=np.float64)
        s = _H_POS @ self.p @ _H_POS.T + np.eye(2, dtype=np.float64) * r_var
        k = self.p @ _H_POS.T @ np.linalg.inv(s)
        self.x = self.x + k @ (z - _H_POS @ self.x)
        self.p = 0.5 * ((_EYE4 - k @ _H_POS) @ self.p + ((_EYE4 - k @ _H_POS) @ self.p).T)
        self._clamp_vel()
        self.meas_count += 1
        self.last_meas_t = t

    def xy(self) -> tuple[float, float]:
        return float(min(1.0, max(0.0, self.x[0]))), float(min(1.0, max(0.0, self.x[1])))


def _parse_fullmap_anchors(fullmap_anchors: Sequence[Any] | None) -> list[dict[str, Any]]:
    """统一解析数据类与字典格式的大地图锚点并跳过观战帧"""
    parsed: list[dict[str, Any]] = []
    for anc in (fullmap_anchors or ()):
        get = anc.get if isinstance(anc, Mapping) else lambda k, d=None: getattr(anc, k, d)
        t_val = get("t")
        if bool(get("is_spectating", False)) or t_val is None:
            continue
        mates_raw, hues_raw = get("teammates_xy") or (), get("teammates_hues_deg") or ()
        xy = [(float(p[0]), float(p[1])) for p in mates_raw if p is not None and len(p) >= 2]
        hues = [
            (float(hues_raw[idx]) % 360.0) if (idx < len(hues_raw) and hues_raw[idx] is not None) else None
            for idx, p in enumerate(mates_raw) if p is not None and len(p) >= 2
        ]
        if xy:
            parsed.append({"t": float(t_val), "seg": int(get("segment_id", 0)), "xy": xy, "hues": hues})
    parsed.sort(key=lambda item: item["t"])
    return parsed


def _filter_tracklets(
    raw_obs: list[list[dict[str, Any]]],
    track_points: Sequence[MapTrackPoint],
    mate_states: list[tuple[str | None, str | None]],
    fm_parsed: list[dict[str, Any]],
    *,
    has_hues: bool,
    span_m: float,
    median_dt: float,
) -> list[dict[int, dict[str, Any]]]:
    """按运动学轨迹关联过滤静态图标与长期屏幕水印"""
    n = len(raw_obs)
    tracks: list[dict[str, Any]] = []
    active: list[int] = []
    for i, obs in enumerate(raw_obs):
        if not obs:
            continue
        t_cur, seg = float(track_points[i].t), int(track_points[i].segment_id)
        active = [tid for tid in active if (t_cur - tracks[tid]["last_t"]) <= 4.5 and tracks[tid]["seg"] == seg]
        pairs: list[tuple[float, float, int, int]] = []
        for tid in active:
            tr = tracks[tid]
            dt = max(t_cur - tr["last_t"], 0.1)
            max_d = min(36.0, 10.0 + 13.0 * dt)
            lp = tr["pts"][-1]
            for oi, c in enumerate(obs):
                if c["slot"] == tr["slot"]:
                    dm = math.hypot(c["wx"] - lp["wx"], c["wy"] - lp["wy"]) * span_m
                    if dm <= max_d:
                        pairs.append((dm, -float(c["score"]), tid, oi))
        pairs.sort()
        ut: set[int] = set()
        uo: set[int] = set()
        for _, _, tid, oi in pairs:
            if tid not in ut and oi not in uo:
                ut.add(tid)
                uo.add(oi)
                tracks[tid]["pts"].append(obs[oi])
                tracks[tid]["last_t"] = t_cur
        for oi, c in enumerate(obs):
            if oi not in uo:
                tracks.append({"seg": seg, "slot": c["slot"], "last_t": t_cur, "pts": [c]})
                active.append(len(tracks) - 1)

    min_pts = max(2, int(round(3.0 / max(median_dt, 0.5))))
    best_per_frame: list[dict[int, dict[str, Any]]] = [{} for _ in range(n)]
    for tr in tracks:
        pts, slot, seg = tr["pts"], int(tr["slot"]), int(tr["seg"])
        t0, t1 = float(pts[0]["t"]), float(pts[-1]["t"])
        dur = (t1 - t0) if len(pts) >= 2 else 0.0
        xs = np.array([p["wx"] for p in pts], dtype=np.float64) * span_m
        ys = np.array([p["wy"] for p in pts], dtype=np.float64) * span_m
        dxs = np.array([p["dx"] for p in pts], dtype=np.float64)
        dys = np.array([p["dy"] for p in pts], dtype=np.float64)
        max_w = float(np.max(np.hypot(xs - xs[0], ys - ys[0])))
        net_w = float(math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
        std_w = float(math.hypot(xs.std(), ys.std()))
        r90_w = float(np.percentile(np.hypot(xs - float(np.median(xs)), ys - float(np.median(ys))), 90))
        std_scr = float(math.hypot(dxs.std(), dys.std()))
        med_d = float(np.median([p["dist_m"] for p in pts]))
        mean_pk = float(np.mean([p["pk_local"] for p in pts]))
        if has_hues:
            if dur > 45.0 and std_scr < 0.35:
                continue
            close = med_d <= 26.0 and len(pts) >= 2 and mean_pk >= 64.0 and (len(pts) >= 3 or max_w >= 5.0)
            if not (close or (len(pts) >= min_pts and dur >= 2.0)):
                continue
            knocked = any(mate_states[int(p["fi"])][slot] == "knocked" for p in pts)
            mwx, mwy = float(np.median([p["wx"] for p in pts])), float(np.median([p["wy"] for p in pts]))
            fm_ok = any(
                fm["seg"] == seg and (t0 - 2.5) <= fm["t"] <= (t1 + 2.5)
                and any(math.hypot(fx - mwx, fy - mwy) * span_m <= 30.0 for fx, fy in fm["xy"])
                for fm in fm_parsed
            )
            # 拦截长期滞留同一世界坐标且仅随里程计微小抖动的重生信标与进化采集器
            static_beacon = (dur >= 16.0 and std_w < 11.5 and r90_w < 18.0 and net_w < 28.0)
            if static_beacon and not (knocked or close or fm_ok):
                continue
            if not (max_w >= 12.0 or net_w >= 8.0 or knocked or close or fm_ok):
                continue
        elif len(pts) < 5 or dur < 5.0 or max_w < 32.0 or net_w < 20.0 or std_scr < 1.0:
            continue
        # 封顶时长权重并引入世界位移奖励 避免长驻静态图标压过真实移动队友
        q = (
            min(max(dur, 1.0), 20.0)
            * math.log1p(min(len(pts), 24))
            * float(np.mean([p["score"] for p in pts]))
            * (1.0 + 0.5 * min(1.0, std_w / 20.0))
        )
        for p in pts:
            fi = int(p["fi"])
            prev = best_per_frame[fi].get(slot)
            if prev is None or q > prev["_q"]:
                rec = dict(p)
                rec["_q"] = q
                best_per_frame[fi][slot] = rec
    return best_per_frame


def _match_fullmap(
    fm_parsed: list[dict[str, Any]], t_cur: float, seg: int, slot_hues: Sequence[float | None], kfs: Sequence[_KalmanSlot2D], span_m: float,
) -> dict[int, tuple[float, float]]:
    """匹配二秒内同段大地图锚点用于高精度卡尔曼校准"""
    best_fm = min(
        (fm for fm in fm_parsed if fm["seg"] == seg and abs(fm["t"] - t_cur) <= 2.0),
        key=lambda fm: abs(fm["t"] - t_cur),
        default=None,
    )
    if best_fm is None:
        return {}
    matched: dict[int, tuple[float, float]] = {}
    used: set[int] = set()
    for s in (0, 1):
        if slot_hues[s] is None:
            continue
        cands = [(_hue_dist_deg(fh, float(slot_hues[s])), j) for j, fh in enumerate(best_fm["hues"]) if j not in used and fh is not None]
        # 放宽大地图色相匹配容差至三十五度 兼容橙黄队标在大地图上的色偏
        cands = [c for c in cands if c[0] <= 35.0]
        if cands:
            _, j = min(cands)
            used.add(j)
            matched[s] = best_fm["xy"][j]
    for s in (0, 1):
        if s in matched or not kfs[s].initialized:
            continue
        px, py = kfs[s].xy()
        cands = [(math.hypot(fx - px, fy - py) * span_m, j) for j, (fx, fy) in enumerate(best_fm["xy"]) if j not in used]
        cands = [c for c in cands if c[0] <= 55.0]
        if cands:
            _, j = min(cands)
            used.add(j)
            matched[s] = best_fm["xy"][j]
    return matched


def solve_teammate_tracks_atlas(
    frames_bgr_96: Sequence[np.ndarray | None],
    track_points: Sequence[MapTrackPoint],
    vo_steps: Sequence[VoStep],
    map_calib: dict[str, Any] | None = None,
    *,
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid,
    vitals_ticks: Sequence[SquadVitalsTick] | None = None,
    anchors: Sequence[MapAnchor] | None = None,
    fullmap_anchors: Sequence[Any] | None = None,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    mate_hues_deg: Sequence[float | None] | None = None,
    frames_crcb_48: Sequence[np.ndarray | None] | None = None,
) -> tuple[list[TeammateTrackPoint], list[float | None]]:
    """联合底图差分 大地图锚点与双槽位卡尔曼滤波重建队友轨迹"""
    n = min(len(frames_bgr_96), len(track_points), len(vo_steps))
    if n == 0:
        return [], [None, None]
    entry = resolve_map_calib(map_calib)
    span_m = float(entry.get("span_meters") or 2288.84)
    tiers_4k = list(entry.get("minimap_sz4k_tiers") or [664, 830])
    default_sz4k = float(tiers_4k[1] if len(tiers_4k) >= 2 else tiers_4k[0])
    use_rot = bool(next((s.minimap_rotate for s in vo_steps[:n] if s.minimap_rotate is not None), False)) if minimap_rotate is None else bool(minimap_rotate)
    eff_headings = [
        float(headings_deg[i]) if (headings_deg is not None and i < len(headings_deg) and headings_deg[i] is not None)
        else (float(vo_steps[i].heading_deg) if vo_steps[i].heading_deg is not None else None)
        for i in range(n)
    ]
    pyr = MapAtlasPyramid.from_image(map_atlas_bgr)

    slot_hues: list[float | None] = [None, None]
    if mate_hues_deg:
        for s in range(min(2, len(mate_hues_deg))):
            if mate_hues_deg[s] is not None:
                slot_hues[s] = float(mate_hues_deg[s]) % 360.0
    elif vitals_ticks:
        slot_hues[0] = _circular_hue_median_deg([float(tk.mate1_hue) for tk in vitals_ticks if tk.mate1_hue is not None])
        slot_hues[1] = _circular_hue_median_deg([float(tk.mate2_hue) for tk in vitals_ticks if tk.mate2_hue is not None])
    eff_hues = [float(slot_hues[s]) for s in (0, 1) if slot_hues[s] is not None]
    eff_origins = [s for s in (0, 1) if slot_hues[s] is not None]

    mate_states: list[tuple[str | None, str | None]] = [(None, None)] * n
    if vitals_ticks:
        vt = sorted(vitals_ticks, key=lambda tk: float(tk.t))
        vi = 0
        for i in range(n):
            ti = float(track_points[i].t)
            while vi + 1 < len(vt) and abs(float(vt[vi + 1].t) - ti) <= abs(float(vt[vi].t) - ti):
                vi += 1
            if abs(float(vt[vi].t) - ti) <= 2.5:
                mate_states[i] = (vt[vi].mate1_state, vt[vi].mate2_state)

    fm_parsed = _parse_fullmap_anchors(fullmap_anchors)
    anc_t = np.array([a.t for a in (anchors or ()) if a.sz4k is not None and a.sz4k > 200.0], dtype=np.float64)
    anc_sz = np.array([a.sz4k for a in (anchors or ()) if a.sz4k is not None and a.sz4k > 200.0], dtype=np.float64)
    if len(anc_t) > 1:
        ord_a = np.argsort(anc_t)
        anc_t, anc_sz = anc_t[ord_a], anc_sz[ord_a]

    raw_obs: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    clamped_all: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for i in range(n):
        pt = track_points[i]
        hdg = eff_headings[i] if use_rot else None
        if pt.minimap_xy is None or pt.minimap_state in ("lost", "skydive") or (use_rot and hdg is None):
            continue
        crcb = frames_crcb_48[i] if (frames_crcb_48 is not None and i < len(frames_crcb_48)) else None
        raw_fr = frames_bgr_96[i]
        used_crcb = bool(crcb is not None and raw_fr is not None and np.asarray(raw_fr).ndim == 2)
        mm_bgr = reconstruct_bgr_96_from_y_crcb(raw_fr, crcb)
        if mm_bgr is None:
            continue
        sz4k = float(np.interp(pt.t, anc_t, anc_sz)) if len(anc_t) else default_sz4k
        npp = (sz4k / 4096.0) / 96.0
        px, py = float(pt.minimap_xy[0]), float(pt.minimap_xy[1])
        aligned_mm, _, atlas_bgr = align_minimap_and_atlas_96(
            mm_bgr, pyr, px, py, sz4k, is_rot=use_rot, heading_deg=hdg, need_bgr=True,
        )
        if aligned_mm is None or atlas_bgr is None:
            continue
        dead_slots = tuple(s for s in (0, 1) if mate_states[i][s] == "dead")
        inter, clmp = extract_teammate_candidates_atlas_96(
            aligned_mm,
            atlas_bgr,
            eff_hues=eff_hues,
            eff_hue_origins=eff_origins,
            is_rot=use_rot,
            heading_deg=hdg,
            dead_slots=dead_slots,
            already_aligned=True,
            from_crcb=used_crcb,
        )
        for c in inter:
            wx, wy = px + float(c["dx"]) * npp, py + float(c["dy"]) * npp
            if 0.0 <= wx <= 1.0 and 0.0 <= wy <= 1.0:
                c.update(fi=i, t=float(pt.t), wx=wx, wy=wy, dist_m=math.hypot(wx - px, wy - py) * span_m)
                raw_obs[i].append(c)
        clamped_all[i] = clmp

    # 整局屏幕像素频次掩码 剔除因背景闪烁被切段的固定角标水印
    scr_cells: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    valid_mm_cnt = 0
    for i in range(n):
        if track_points[i].minimap_xy is None or track_points[i].minimap_state in ("lost", "skydive"):
            continue
        valid_mm_cnt += 1
        px, py = float(track_points[i].minimap_xy[0]), float(track_points[i].minimap_xy[1])
        for c in raw_obs[i]:
            key_s = (int(c["slot"]), int(round(float(c["dx"]) * 0.5)), int(round(float(c["dy"]) * 0.5)))
            scr_cells.setdefault(key_s, []).append((px, py))
    wm_min_hits = max(6, int(round(0.06 * valid_mm_cnt)))
    static_scr_keys = {
        k for k, xys in scr_cells.items()
        if len(xys) >= wm_min_hits and max(math.hypot(x - xys[0][0], y - xys[0][1]) * span_m for x, y in xys[1:]) >= 35.0
    }
    if static_scr_keys:
        for i in range(n):
            if raw_obs[i]:
                raw_obs[i] = [
                    c for c in raw_obs[i]
                    if (int(c["slot"]), int(round(float(c["dx"]) * 0.5)), int(round(float(c["dy"]) * 0.5))) not in static_scr_keys
                ]

    pos_dts = [float(track_points[k].t - track_points[k - 1].t) for k in range(1, n) if (track_points[k].t - track_points[k - 1].t) > 0.05]
    accepted = _filter_tracklets(raw_obs, track_points, mate_states, fm_parsed, has_hues=bool(eff_hues), span_m=span_m, median_dt=float(np.median(pos_dts)) if pos_dts else 1.0)

    # 剔除随玩家位移长期锁死同一像素位置的边缘静态伪影
    bstats: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    for i in range(n):
        if track_points[i].minimap_xy is None:
            continue
        px, py = float(track_points[i].minimap_xy[0]), float(track_points[i].minimap_xy[1])
        for c in clamped_all[i]:
            bstats.setdefault((int(c["slot"]), int(round(c["dx"])), int(round(c["dy"]))), []).append((px, py))
    bad_keys = {
        k for k, xys in bstats.items()
        if len(xys) >= 4 and max(math.hypot(x - xys[0][0], y - xys[0][1]) * span_m for x, y in xys[1:]) >= 25.0
    }
    valid_clamped: list[dict[int, list[float]]] = [{} for _ in range(n)]
    for i in range(n):
        for c in clamped_all[i]:
            if (int(c["slot"]), int(round(c["dx"])), int(round(c["dy"]))) not in bad_keys:
                valid_clamped[i].setdefault(int(c["slot"]), []).append(float(c["bearing_deg"]))

    # 第二遍运行双槽位常速度卡尔曼滤波并输出超距方位角
    kfs = [_KalmanSlot2D(span_m), _KalmanSlot2D(span_m)]
    prev_seg: int | None = None
    out_points: list[TeammateTrackPoint] = []
    for i in range(n):
        pt = track_points[i]
        t_cur, seg = float(pt.t), int(pt.segment_id)
        if prev_seg is not None and seg != prev_seg:
            kfs[0].reset()
            kfs[1].reset()
        prev_seg = seg
        dts = [max(0.0, t_cur - kfs[s].last_step_t) if kfs[s].initialized else 0.0 for s in (0, 1)]
        for s in (0, 1):
            kfs[s].reset() if mate_states[i][s] == "dead" else kfs[s].predict(t_cur)
        fm_match = _match_fullmap(fm_parsed, t_cur, seg, slot_hues, kfs, span_m)
        mates: list[TeammateSlotFix] = []
        oor_slots: list[TeammateOorBearing] = []
        for s in (0, 1):
            m_state = mate_states[i][s]
            if m_state == "dead":
                continue
            kf, fm_xy, meas = kfs[s], fm_match.get(s), accepted[i].get(s)
            emit_xy: tuple[float, float] | None = None
            emit_st, emit_src = "", ""
            if fm_xy is not None:
                kf.update(fm_xy[0], fm_xy[1], t_cur, kf.r_fm) if kf.initialized else kf.init_pos(fm_xy[0], fm_xy[1], t_cur, kf.r_fm)
                emit_xy, emit_st, emit_src = kf.xy(), ("knocked" if m_state == "knocked" else "live"), "fullmap"
            if meas is not None:
                mwx, mwy = float(meas["wx"]), float(meas["wy"])
                if not kf.initialized:
                    kf.init_pos(mwx, mwy, t_cur, kf.r_mm)
                    emit_xy, emit_st, emit_src = kf.xy(), ("knocked" if m_state == "knocked" else "live"), "atlas_96"
                else:
                    pkx, pky = kf.xy()
                    if math.hypot(mwx - pkx, mwy - pky) * span_m > 65.0:
                        if (t_cur - kf.last_meas_t) > 3.0 or float(meas["score"]) >= 85.0:
                            kf.init_pos(mwx, mwy, t_cur, kf.r_mm)
                            emit_xy, emit_st, emit_src = kf.xy(), ("knocked" if m_state == "knocked" else "live"), "atlas_96"
                    else:
                        kf.update(mwx, mwy, t_cur, kf.r_mm)
                        emit_xy, emit_st = kf.xy(), ("knocked" if m_state == "knocked" else "live")
                        emit_src = emit_src or "atlas_96"
            if emit_xy is None and kf.initialized:
                gap = t_cur - kf.last_meas_t
                if m_state == "knocked" and gap <= 35.0:
                    kf.x[2] = kf.x[3] = 0.0
                    emit_xy, emit_st, emit_src = kf.xy(), "knocked", "kalman"
                elif kf.meas_count >= 2 and gap <= 4.0 and pt.minimap_state not in ("lost", "skydive"):
                    kf.x[2] *= 0.82 ** dts[s]
                    kf.x[3] *= 0.82 ** dts[s]
                    emit_xy, emit_st, emit_src = kf.xy(), "estimated", "kalman"
            if emit_xy is not None:
                dm = round(math.hypot(emit_xy[0] - float(pt.minimap_xy[0]), emit_xy[1] - float(pt.minimap_xy[1])) * span_m, 1) if pt.minimap_xy is not None else None
                mates.append(TeammateSlotFix(slot=s, xy=(round(emit_xy[0], 5), round(emit_xy[1], 5)), dist_m=dm, state=emit_st, source=emit_src))
            else:
                direct = valid_clamped[i].get(s, ())
                bs = list(direct)
                if not bs:
                    j = i - 1
                    while j >= 0 and int(track_points[j].segment_id) == seg and abs(float(track_points[j].t) - t_cur) <= 1.5:
                        bs.extend(valid_clamped[j].get(s, ()))
                        j -= 1
                    j = i + 1
                    while j < n and int(track_points[j].segment_id) == seg and abs(float(track_points[j].t) - t_cur) <= 1.5:
                        bs.extend(valid_clamped[j].get(s, ()))
                        j += 1
                if direct or len(bs) > 1:
                    bm = _circular_hue_median_deg(bs)
                    if bm is not None:
                        oor_slots.append(TeammateOorBearing(slot=s, bearing_deg=round(bm % 360.0, 1)))
        # 仅未知色相时去重极近槽位 已知色相允许双队友贴身站位
        if not eff_hues and len(mates) == 2 and math.hypot(mates[0].xy[0] - mates[1].xy[0], mates[0].xy[1] - mates[1].xy[1]) * span_m < 4.0:
            k0 = (_SRC_RANK.get(mates[0].source, 0), _ST_RANK.get(mates[0].state, 0))
            k1 = (_SRC_RANK.get(mates[1].source, 0), _ST_RANK.get(mates[1].state, 0))
            mates = [mates[0] if k0 >= k1 else mates[1]]
        dists = [m.dist_m for m in mates if m.dist_m is not None]
        out_points.append(TeammateTrackPoint(
            t=round(t_cur, 3), segment_id=seg,
            nearest_mate_m=round(min(dists), 1) if dists else None,
            max_mate_m=round(max(dists), 1) if dists else None,
            tracked_mates=len(mates), out_of_range_count=len(oor_slots),
            mates_xy=[m.xy for m in mates], mates=mates, oor_slots=oor_slots,
        ))
    return out_points, slot_hues
