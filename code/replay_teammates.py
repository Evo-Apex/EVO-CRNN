"""基于底图差分与卡尔曼滤波的队友定位与超距方位解算模块"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from evo_log import EVO_LOGW
from inmatch_micro_hud import (
    SquadVitalsTick,
    _circular_hue_median_deg,
    _hue_dist_deg,
    validate_or_fallback_teammate_hues,
)
from paths import CONFIG_DIR, DATA_DIR, EXE_DIR
from replay_vision.atlas import (
    MapAnchor,
    MapAtlasPyramid,
    MapTrackPoint,
    _derotate_any_96,
    align_minimap_and_atlas_96,
    resolve_map_calib,
)
from replay_vision.minimap_vo import VoStep
from replay_vision.teammate_dart160 import (
    DART160_WEIGHT_FILENAMES,
    DEFAULT_DART160_THRESHOLDS,
    TeammateDart160Inferencer,
)
from replay_vision.teammate_heatmap import (
    DEFAULT_HEATMAP_THRESHOLDS,
    DEFAULT_WEIGHT_FILENAMES,
    TeammateHeatmapInferencer,
)

_YY96, _XX96 = np.ogrid[:96, :96]
_RR96 = np.hypot(_XX96 - 47.5, _YY96 - 47.5)
_VALID_FIXED_96 = (_RR96 >= 2.2) & (_XX96 >= 1) & (_XX96 < 95) & (_YY96 >= 1) & (_YY96 < 95)
# 旋转小地图中心扩大排除半径 防止自身箭头与视锥边缘反旋后误认青蓝队友
_VALID_ROT_96 = (_RR96 >= 5.2) & (_RR96 <= 44.5)
_BORDER_FIXED_96 = _VALID_FIXED_96 & ((np.abs(_XX96 - 47.5) >= 38.5) | (np.abs(_YY96 - 47.5) >= 38.5))
_BORDER_ROT_96 = _VALID_ROT_96 & (_RR96 >= 33.5)
_EYE4 = np.eye(4, dtype=np.float64)
_H_POS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
_SRC_RANK = {"fullmap": 5, "dart160_v2": 4, "heatmap_p2": 3, "atlas_96": 2, "kalman": 1}
_ST_RANK = {"live": 3, "knocked": 2, "estimated": 1}
_HM_CACHE_LOCK = threading.Lock()
_HM_CACHE: dict[str, TeammateHeatmapInferencer] = {}
_DART_CACHE_LOCK = threading.Lock()
_DART_CACHE: dict[str, TeammateDart160Inferencer] = {}


def reset_teammate_dart160_cache() -> None:
    """清空队友燕尾标推理器进程缓存"""
    with _DART_CACHE_LOCK:
        _DART_CACHE.clear()


def reset_teammate_heatmap_cache() -> None:
    """清空队友残差热图推理器进程缓存"""
    with _HM_CACHE_LOCK:
        _HM_CACHE.clear()


def load_teammate_dart160_inferencer(
    *,
    model_path: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> TeammateDart160Inferencer | None:
    """按参数 环境变量与标准模型目录自动发现并缓存无底图队友燕尾标推理器"""
    cand_paths: list[Path] = []
    if model_path is not None:
        cand_paths.append(Path(model_path))
    else:
        if model_dir is None:
            try:
                import beta_ota

                ota_path = beta_ota.active_weight_path("dart160")
                if ota_path is not None:
                    cand_paths.append(Path(ota_path))
            except Exception:
                pass
    env_path = os.environ.get("EVO_TEAMMATE_DART160_PATH", "").strip()
    if env_path:
        cand_paths.append(Path(env_path))

    cand_dirs: list[Path] = []
    if model_dir is not None:
        cand_dirs.append(Path(model_dir))
    for env_key in ("EVO_TEAMMATE_DART160_DIR", "EVO_TEAMMATE_HEATMAP_DIR", "EVO_CRNN_MODEL_DIR"):
        raw_d = os.environ.get(env_key, "").strip()
        if raw_d:
            cand_dirs.append(Path(raw_d))
    cand_dirs.extend(
        (
            CONFIG_DIR / "crnn_hud",
            DATA_DIR / "models",
            EXE_DIR / "models",
            EXE_DIR / "models" / "evo_crnn",
            Path(__file__).resolve().parent.parent / "models",
        )
    )
    for d in cand_dirs:
        for fname in DART160_WEIGHT_FILENAMES:
            cand_paths.append(d / fname)

    resolved: Path | None = None
    for p in cand_paths:
        if p.is_file():
            resolved = p.resolve()
            break
    if resolved is None:
        return None
    key = str(resolved)
    with _DART_CACHE_LOCK:
        cached = _DART_CACHE.get(key)
        if cached is not None:
            return cached if cached.available else None
        inf = TeammateDart160Inferencer(model_path=resolved, strict=False)
        _DART_CACHE[key] = inf
        return inf if inf.available else None


def load_teammate_heatmap_inferencer(
    *,
    model_path: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> TeammateHeatmapInferencer | None:
    """按参数 环境变量与标准模型目录自动发现并缓存队友残差热图推理器"""
    cand_paths: list[Path] = []
    if model_path is not None:
        cand_paths.append(Path(model_path))
    env_path = os.environ.get("EVO_TEAMMATE_HEATMAP_PATH", "").strip()
    if env_path:
        cand_paths.append(Path(env_path))

    cand_dirs: list[Path] = []
    if model_dir is not None:
        cand_dirs.append(Path(model_dir))
    for env_key in ("EVO_TEAMMATE_HEATMAP_DIR", "EVO_CRNN_MODEL_DIR"):
        raw_d = os.environ.get(env_key, "").strip()
        if raw_d:
            cand_dirs.append(Path(raw_d))
    cand_dirs.extend(
        (
            CONFIG_DIR / "crnn_hud",
            DATA_DIR / "models",
            EXE_DIR / "models",
            EXE_DIR / "models" / "evo_crnn",
            Path(__file__).resolve().parent.parent / "models",
        )
    )
    for d in cand_dirs:
        for fname in DEFAULT_WEIGHT_FILENAMES:
            cand_paths.append(d / fname)

    resolved: Path | None = None
    for p in cand_paths:
        if p.is_file():
            resolved = p.resolve()
            break
    if resolved is None:
        return None
    key = str(resolved)
    with _HM_CACHE_LOCK:
        cached = _HM_CACHE.get(key)
        if cached is not None:
            return cached if cached.available else None
        inf = TeammateHeatmapInferencer(model_path=resolved, strict=False)
        _HM_CACHE[key] = inf
        return inf if inf.available else None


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
    dead_slots: tuple[int, ...] = ()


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
    border_only: bool = False,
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
    if border_only:
        valid_geom = _BORDER_ROT_96 if is_rot else _BORDER_FIXED_96
    else:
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
        self.max_prob = 0.0
        self.x = np.zeros(4, dtype=np.float64)
        self.p = _EYE4 * 1e-2
        self.last_step_t = self.last_meas_t = -1e9
        self.last_meas_xy: tuple[float, float] | None = None

    def _clamp_vel(self) -> None:
        spd = math.hypot(float(self.x[2]), float(self.x[3]))
        if spd > self.max_spd and spd > 1e-9:
            self.x[2] *= self.max_spd / spd
            self.x[3] *= self.max_spd / spd

    def init_pos(self, wx: float, wy: float, t: float, r_var: float, *, prob: float = 1.0) -> None:
        self.x[:] = (wx, wy, 0.0, 0.0)
        self.p = np.diag([r_var, r_var, (6.0 / self.span_m) ** 2, (6.0 / self.span_m) ** 2])
        self.initialized, self.meas_count, self.max_prob, self.last_step_t, self.last_meas_t = True, 1, float(prob), t, t
        self.last_meas_xy = (float(wx), float(wy))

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

    def update(self, wx: float, wy: float, t: float, r_var: float, *, prob: float = 1.0) -> None:
        z = np.array([wx, wy], dtype=np.float64)
        s = _H_POS @ self.p @ _H_POS.T + np.eye(2, dtype=np.float64) * r_var
        k = self.p @ _H_POS.T @ np.linalg.inv(s)
        self.x = self.x + k @ (z - _H_POS @ self.x)
        self.p = 0.5 * ((_EYE4 - k @ _H_POS) @ self.p + ((_EYE4 - k @ _H_POS) @ self.p).T)
        self._clamp_vel()
        self.meas_count += 1
        if prob > self.max_prob:
            self.max_prob = float(prob)
        self.last_meas_t = t
        self.last_meas_xy = (float(wx), float(wy))

    def xy(self) -> tuple[float, float]:
        return float(min(1.0, max(0.0, self.x[0]))), float(min(1.0, max(0.0, self.x[1])))


def _jump_tp_req(kf_obj: _KalmanSlot2D, cand: dict[str, Any], gap_s: float, span_m: float, base_req: float) -> tuple[float, float]:
    """按上一帧已确认位置与隐含速度分档计算跨门控跳变所需置信度"""
    px, py = kf_obj.last_meas_xy if kf_obj.last_meas_xy is not None else (float(kf_obj.x[0]), float(kf_obj.x[1]))
    jump_m = math.hypot(float(cand["wx"]) - px, float(cand["wy"]) - py) * span_m
    v_imp = jump_m / max(0.5, gap_s)
    if v_imp <= 16.0:
        return 0.0, v_imp
    if v_imp <= 55.0:
        return max(0.55, base_req), v_imp
    if jump_m > 120.0:
        return 0.78, v_imp
    return max(0.55, base_req), v_imp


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


def _filter_static_screen_watermarks(
    per_frame_obs: list[list[dict[str, Any]]],
    track_points: Sequence[MapTrackPoint],
    span_m: float,
) -> None:
    """整局外圈屏幕像素频次去水印 豁免十四像素内圈保护贴身跟跑队友"""
    n = len(per_frame_obs)
    scr_cells: dict[tuple[int, int, int], list[tuple[float, float]]] = {}
    valid_mm_cnt = 0
    for i in range(n):
        if track_points[i].minimap_xy is None or track_points[i].minimap_state in ("lost", "skydive"):
            continue
        valid_mm_cnt += 1
        px, py = float(track_points[i].minimap_xy[0]), float(track_points[i].minimap_xy[1])
        for c in per_frame_obs[i]:
            if math.hypot(float(c["dx"]), float(c["dy"])) < 14.0:
                continue
            key_s = (int(c["slot"]), int(round(float(c["dx"]) * 0.5)), int(round(float(c["dy"]) * 0.5)))
            scr_cells.setdefault(key_s, []).append((px, py))
    wm_min_hits = max(6, int(round(0.06 * valid_mm_cnt)))
    static_scr_keys = {
        k for k, xys in scr_cells.items()
        if len(xys) >= wm_min_hits and max(math.hypot(x - xys[0][0], y - xys[0][1]) * span_m for x, y in xys[1:]) >= 35.0
    }
    if not static_scr_keys:
        return
    for i in range(n):
        if per_frame_obs[i]:
            per_frame_obs[i] = [
                c for c in per_frame_obs[i]
                if math.hypot(float(c["dx"]), float(c["dy"])) < 14.0
                or (int(c["slot"]), int(round(float(c["dx"]) * 0.5)), int(round(float(c["dy"]) * 0.5))) not in static_scr_keys
            ]


def _filter_static_world_icons(
    per_frame_obs: list[list[dict[str, Any]]],
    track_points: Sequence[MapTrackPoint],
    mate_states: Sequence[tuple[str | None, str | None]],
    fm_parsed: Sequence[dict[str, Any]],
    span_m: float,
) -> None:
    """剔除长期固定在世界坐标且无进出过渡轨迹的进化收割机与弹药库静态图标"""
    n = len(per_frame_obs)
    by_key: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for i in range(n):
        seg = int(track_points[i].segment_id)
        for c in per_frame_obs[i]:
            by_key.setdefault((seg, int(c["slot"])), []).append(c)

    bad_zones: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for (seg, slot), items in by_key.items():
        if len(items) < 5:
            continue
        clusters: list[dict[str, Any]] = []
        for c in items:
            wx, wy = float(c["wx"]), float(c["wy"])
            best_cl: dict[str, Any] | None = None
            best_d = 22.0
            for cl in clusters:
                dm = math.hypot(wx - cl["cx"], wy - cl["cy"]) * span_m
                if dm <= best_d:
                    best_d = dm
                    best_cl = cl
            if best_cl is None:
                clusters.append({"cx": wx, "cy": wy, "pts": [c]})
            else:
                pts_c = best_cl["pts"]
                pts_c.append(c)
                k_n = float(len(pts_c))
                best_cl["cx"] += (wx - best_cl["cx"]) / k_n
                best_cl["cy"] += (wy - best_cl["cy"]) / k_n

        for cl in clusters:
            pts_c = cl["pts"]
            if len(pts_c) < 5:
                continue
            t0, t1 = float(pts_c[0]["t"]), float(pts_c[-1]["t"])
            if (t1 - t0) < 16.0:
                continue
            xs = np.array([float(p["wx"]) for p in pts_c], dtype=np.float64) * span_m
            ys = np.array([float(p["wy"]) for p in pts_c], dtype=np.float64) * span_m
            med_x, med_y = float(np.median(xs)), float(np.median(ys))
            std_w = float(math.hypot(xs.std(), ys.std()))
            r90_w = float(np.percentile(np.hypot(xs - med_x, ys - med_y), 90))
            med_dist = float(np.median([float(p["dist_m"]) for p in pts_c]))
            if not (std_w < 13.0 and r90_w < 19.0 and med_dist > 22.0):
                continue
            # 确认玩家自身在该时段存在明显位移 排除整队原地架枪误伤
            pxs = [
                track_points[int(p["fi"])].minimap_xy
                for p in pts_c
                if track_points[int(p["fi"])].minimap_xy is not None
            ]
            if len(pxs) < 2:
                continue
            p_disp = max(
                math.hypot(float(xy[0]) - float(pxs[0][0]), float(xy[1]) - float(pxs[0][1])) * span_m
                for xy in pxs[1:]
                if xy is not None and pxs[0] is not None
            )
            if p_disp < 22.0:
                continue
            if any(mate_states[int(p["fi"])][slot] == "knocked" for p in pts_c):
                continue
            med_wx, med_wy = med_x / span_m, med_y / span_m
            fm_ok = any(
                int(fm["seg"]) == seg
                and (t0 - 2.5) <= float(fm["t"]) <= (t1 + 2.5)
                and any(math.hypot(fx - med_wx, fy - med_wy) * span_m <= 28.0 for fx, fy in fm["xy"])
                for fm in fm_parsed
            )
            if fm_ok:
                continue
            # 仅短于四十五秒时允许进出过渡点豁免 超长驻留一律判为地图静态图标
            if (t1 - t0) < 45.0:
                has_trans = any(
                    ((t0 - 5.0) <= float(o["t"]) < t0 or t1 < float(o["t"]) <= (t1 + 5.0))
                    and 18.0 <= math.hypot(float(o["wx"]) - med_wx, float(o["wy"]) - med_wy) * span_m <= 55.0
                    for o in items
                )
                if has_trans:
                    continue
            bad_zones.setdefault((seg, slot), []).append((med_wx, med_wy))

    if not bad_zones:
        return
    for i in range(n):
        if not per_frame_obs[i]:
            continue
        seg = int(track_points[i].segment_id)
        kept: list[dict[str, Any]] = []
        for c in per_frame_obs[i]:
            zones = bad_zones.get((seg, int(c["slot"])))
            if zones and any(math.hypot(float(c["wx"]) - zx, float(c["wy"]) - zy) * span_m <= 20.0 for zx, zy in zones):
                continue
            kept.append(c)
        per_frame_obs[i] = kept


def _bridge_teammate_gps_tunnels(
    out_points: list[TeammateTrackPoint],
    track_points: Sequence[MapTrackPoint],
    mate_states: Sequence[tuple[str | None, str | None]],
    span_m: float,
    *,
    max_gap_sec: float = 16.0,
    max_speed_m_s: float = 14.0,
    allow_skydive_gap: bool = False,
) -> list[TeammateTrackPoint]:
    """对同段短时缺失队友执行双向锚定隧道平滑估算 显著抑制地图闪烁"""
    n = len(out_points)
    if n < 3:
        return out_points
    mates_by_frame: list[dict[int, TeammateSlotFix]] = [
        {m.slot: m for m in pt.mates} for pt in out_points
    ]
    oor_by_frame: list[dict[int, TeammateOorBearing]] = [
        {o.slot: o for o in pt.oor_slots} for pt in out_points
    ]
    changed = False
    for s in (0, 1):
        anchor_idxs = [
            i for i in range(n)
            if s in mates_by_frame[i] and mates_by_frame[i][s].state != "estimated"
        ]
        for k_pos in range(len(anchor_idxs) - 1):
            ia, ib = anchor_idxs[k_pos], anchor_idxs[k_pos + 1]
            if ib <= ia + 1:
                continue
            seg_a = int(out_points[ia].segment_id)
            if any(int(out_points[k].segment_id) != seg_a for k in range(ia + 1, ib + 1)):
                continue
            ta, tb = float(out_points[ia].t), float(out_points[ib].t)
            gap = tb - ta
            if gap <= 0.4 or gap > max_gap_sec:
                continue
            if any(mate_states[k][s] == "dead" for k in range(ia + 1, ib)):
                continue
            if not allow_skydive_gap and any(track_points[k].minimap_state in ("lost", "skydive") for k in range(ia + 1, ib)):
                continue
            xa, ya = mates_by_frame[ia][s].xy
            xb, yb = mates_by_frame[ib][s].xy
            dist_ab = math.hypot(xb - xa, yb - ya) * span_m
            if dist_ab / gap > max_speed_m_s:
                continue
            for k in range(ia + 1, ib):
                if s in mates_by_frame[k]:
                    continue
                u = (float(out_points[k].t) - ta) / gap
                ix = round(xa + (xb - xa) * u, 5)
                iy = round(ya + (yb - ya) * u, 5)
                pxy = track_points[k].minimap_xy
                dm = round(math.hypot(ix - float(pxy[0]), iy - float(pxy[1])) * span_m, 1) if pxy is not None else None
                st = "knocked" if mate_states[k][s] == "knocked" else "estimated"
                mates_by_frame[k][s] = TeammateSlotFix(slot=s, xy=(ix, iy), dist_m=dm, state=st, source="tunnel")
                oor_by_frame[k].pop(s, None)
                changed = True

    if not changed:
        return out_points
    rebuilt: list[TeammateTrackPoint] = []
    for i, old in enumerate(out_points):
        mates = [mates_by_frame[i][s] for s in sorted(mates_by_frame[i])]
        oors = [oor_by_frame[i][s] for s in sorted(oor_by_frame[i])]
        dists = [m.dist_m for m in mates if m.dist_m is not None]
        rebuilt.append(
            TeammateTrackPoint(
                t=old.t,
                segment_id=old.segment_id,
                nearest_mate_m=round(min(dists), 1) if dists else None,
                max_mate_m=round(max(dists), 1) if dists else None,
                tracked_mates=sum(1 for m in mates if m.state != "lost_hold"),
                out_of_range_count=len(oors),
                mates_xy=[m.xy for m in mates],
                mates=mates,
                oor_slots=oors,
                dead_slots=old.dead_slots,
            )
        )
    return rebuilt


def _hold_surviving_teammates(
    out_points: list[TeammateTrackPoint],
    mate_states: Sequence[tuple[str | None, str | None]],
    track_points: Sequence[MapTrackPoint] | None = None,
    *,
    max_hold_sec: float = 4.0,
) -> list[TeammateTrackPoint]:
    """对同段存活队友在四秒内保持最后已知位置 不污染距离与跟踪帧计数"""
    if not out_points:
        return out_points
    hold_cap_s = min(4.0, max(0.0, float(max_hold_sec)))
    mates_by_frame: list[dict[int, TeammateSlotFix]] = [
        {m.slot: m for m in pt.mates} for pt in out_points
    ]
    last_fix: dict[int, tuple[int, float, tuple[float, float]]] = {}
    changed = False
    for i, old in enumerate(out_points):
        seg = int(old.segment_id)
        t_cur = float(old.t)
        ms_i = mate_states[i] if i < len(mate_states) else (None, None)
        mm_blocked = bool(
            track_points is not None
            and i < len(track_points)
            and track_points[i].minimap_state in ("lost", "skydive")
        )
        # 队友阵亡立即清除保持 超出时长上限停止保持 丢锁时保留超距方位角且不计入距离
        for s in (0, 1):
            if ms_i[s] == "dead":
                last_fix.pop(s, None)
            elif s in mates_by_frame[i]:
                if mates_by_frame[i][s].state != "lost_hold":
                    last_fix[s] = (seg, t_cur, mates_by_frame[i][s].xy)
            elif s in last_fix and last_fix[s][0] == seg and not mm_blocked:
                gap_h = t_cur - last_fix[s][1]
                if 0.0 <= gap_h <= hold_cap_s:
                    mates_by_frame[i][s] = TeammateSlotFix(
                        slot=s,
                        xy=last_fix[s][2],
                        dist_m=None,
                        state="lost_hold",
                        source="hold",
                    )
                    changed = True
                elif gap_h > hold_cap_s:
                    last_fix.pop(s, None)
    if not changed:
        return out_points
    rebuilt: list[TeammateTrackPoint] = []
    for i, old in enumerate(out_points):
        mates = [mates_by_frame[i][s] for s in sorted(mates_by_frame[i])]
        oors = list(old.oor_slots)
        dists = [m.dist_m for m in mates if m.dist_m is not None]
        rebuilt.append(
            TeammateTrackPoint(
                t=old.t,
                segment_id=old.segment_id,
                nearest_mate_m=round(min(dists), 1) if dists else None,
                max_mate_m=round(max(dists), 1) if dists else None,
                tracked_mates=sum(1 for m in mates if m.state != "lost_hold"),
                out_of_range_count=len(oors),
                mates_xy=[m.xy for m in mates],
                mates=mates,
                oor_slots=oors,
                dead_slots=old.dead_slots,
            )
        )
    return rebuilt


def solve_teammate_tracks_atlas(
    frames_bgr_96: Sequence[np.ndarray | None],
    track_points: Sequence[MapTrackPoint],
    vo_steps: Sequence[VoStep],
    map_calib: dict[str, Any] | None = None,
    *,
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid | None = None,
    vitals_ticks: Sequence[SquadVitalsTick] | None = None,
    anchors: Sequence[MapAnchor] | None = None,
    fullmap_anchors: Sequence[Any] | None = None,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    mate_hues_deg: Sequence[float | None] | None = None,
    frames_crcb_48: Sequence[np.ndarray | None] | None = None,
    frames_bgr_160: Sequence[np.ndarray | None] | None = None,
    dart160_inferencer: TeammateDart160Inferencer | bool | None = None,
    dart160_model_dir: str | Path | None = None,
    dart160_model_path: str | Path | None = None,
    heatmap_inferencer: TeammateHeatmapInferencer | bool | None = None,
    heatmap_model_dir: str | Path | None = None,
    heatmap_model_path: str | Path | None = None,
    hold_surviving: bool = True,
) -> tuple[list[TeammateTrackPoint], list[float | None]]:
    """按无底图燕尾标 残差热图与纯视觉三级回退联合大地图锚点和卡尔曼滤波重建队友轨迹"""
    frame_len = len(frames_bgr_96) if len(frames_bgr_96) else (len(frames_bgr_160) if frames_bgr_160 is not None else 0)
    n = min(frame_len, len(track_points), len(vo_steps))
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
    pyr = MapAtlasPyramid.from_image(map_atlas_bgr) if map_atlas_bgr is not None else None

    slot_hues: list[float | None] = [None, None]
    if mate_hues_deg:
        for s in range(min(2, len(mate_hues_deg))):
            if mate_hues_deg[s] is not None:
                slot_hues[s] = float(mate_hues_deg[s])
    elif vitals_ticks:
        slot_hues[0] = _circular_hue_median_deg([float(tk.mate1_hue) for tk in vitals_ticks if tk.mate1_hue is not None])
        slot_hues[1] = _circular_hue_median_deg([float(tk.mate2_hue) for tk in vitals_ticks if tk.mate2_hue is not None])
    eff_hues = [float(slot_hues[s]) % 360.0 for s in (0, 1) if slot_hues[s] is not None and math.isfinite(float(slot_hues[s]))]

    has_frames_160 = bool(frames_bgr_160 is not None and any(f is not None for f in frames_bgr_160[:n]))
    dart_inf: TeammateDart160Inferencer | None = None
    if dart160_inferencer is False:
        dart_inf = None
    elif isinstance(dart160_inferencer, TeammateDart160Inferencer):
        dart_inf = dart160_inferencer if dart160_inferencer.available else None
    elif eff_hues and has_frames_160:
        dart_inf = load_teammate_dart160_inferencer(model_path=dart160_model_path, model_dir=dart160_model_dir)
    use_dart160 = bool(dart_inf is not None and dart_inf.available and has_frames_160 and eff_hues)

    hm_inf: TeammateHeatmapInferencer | None = None
    if not use_dart160 and pyr is not None:
        if heatmap_inferencer is False:
            hm_inf = None
        elif isinstance(heatmap_inferencer, TeammateHeatmapInferencer):
            hm_inf = heatmap_inferencer if heatmap_inferencer.available else None
        elif eff_hues:
            hm_inf = load_teammate_heatmap_inferencer(model_path=heatmap_model_path, model_dir=heatmap_model_dir)
    use_heatmap = bool(not use_dart160 and pyr is not None and hm_inf is not None and hm_inf.available and eff_hues)
    if not use_dart160 and pyr is None:
        return [], slot_hues

    use_neural = use_dart160 or use_heatmap
    # 神经推理前校验队友色相并拦截导播异常色相
    if use_neural and (slot_hues[0] is not None or slot_hues[1] is not None):
        raw_h0, raw_h1 = slot_hues[0], slot_hues[1]
        val_hues, fell_back, hue_reason = validate_or_fallback_teammate_hues(
            raw_h0, raw_h1, default=(176.0, 38.0)
        )
        if raw_h0 is not None and raw_h1 is not None:
            if fell_back:
                EVO_LOGW(
                    "replay_teammates",
                    f"队友色相异常回退默认先验 原因 {hue_reason} 原始 {raw_h0} {raw_h1} 回退 {val_hues[0]} {val_hues[1]}",
                )
            slot_hues = [val_hues[0], val_hues[1]]
        elif hue_reason != "partial_missing_hue":
            EVO_LOGW(
                "replay_teammates",
                f"单槽队友色相异常回退默认先验 原因 {hue_reason} 原始 {raw_h0} {raw_h1} 回退 {val_hues[0]} {val_hues[1]}",
            )
            slot_hues = [
                val_hues[0] if raw_h0 is not None else None,
                val_hues[1] if raw_h1 is not None else None,
            ]
        else:
            slot_hues = [
                (float(raw_h0) % 360.0) if raw_h0 is not None else None,
                (float(raw_h1) % 360.0) if raw_h1 is not None else None,
            ]
    else:
        slot_hues = [
            (float(h) % 360.0) if (h is not None and math.isfinite(float(h))) else None
            for h in slot_hues
        ]
    eff_hues = [float(slot_hues[s]) for s in (0, 1) if slot_hues[s] is not None]
    eff_origins = [s for s in (0, 1) if slot_hues[s] is not None]
    neural_src = "dart160_v2" if use_dart160 else "heatmap_p2"
    # 燕尾标 v2 将中心诞生守卫半径收紧至三点六像素 对应一百六十画布六像素自箭头区
    ctr_guard_r = 3.6 if use_dart160 else 6.5
    hm_thr = dict(DEFAULT_DART160_THRESHOLDS if use_dart160 else DEFAULT_HEATMAP_THRESHOLDS)
    if use_dart160 and dart_inf is not None:
        hm_thr.update(dart_inf.thresholds)
    elif use_heatmap and hm_inf is not None:
        hm_thr.update(hm_inf.thresholds)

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
    frame_npp: list[float] = [(default_sz4k / 4096.0) / 96.0] * n
    t_birth = float(hm_thr["t_birth"])
    t_birth_2f = float(hm_thr["t_birth_2f"])
    t_keep = float(hm_thr["t_keep"])
    ctr_margin = float(hm_thr["ctr_birth_margin"])

    def _get_bgr_96(idx: int, mm160: np.ndarray | None) -> tuple[np.ndarray | None, bool]:
        crcb = frames_crcb_48[idx] if (frames_crcb_48 is not None and idx < len(frames_crcb_48)) else None
        raw_f = frames_bgr_96[idx] if idx < len(frames_bgr_96) else None
        if raw_f is not None:
            used_cb = bool(crcb is not None and np.asarray(raw_f).ndim == 2)
            return reconstruct_bgr_96_from_y_crcb(raw_f, crcb), used_cb
        if mm160 is not None:
            return cv2.resize(mm160, (96, 96), interpolation=cv2.INTER_AREA), False
        return None, False

    use_dart_batch = bool(
        use_dart160
        and dart_inf is not None
        and hasattr(dart_inf, "predict_batch")
        and getattr(dart_inf, "_net", None) is not None
        and type(dart_inf).predict_frame is TeammateDart160Inferencer.predict_frame
    )
    dart_peaks_by_idx: dict[int, dict[int, list[dict[str, Any]]]] = {}
    if use_dart_batch and dart_inf is not None:
        batch_idxs: list[int] = []
        batch_frames: list[np.ndarray | None] = []
        batch_rot: list[bool] = []
        batch_hdgs: list[float | None] = []
        batch_dead: list[tuple[int, ...]] = []
        for i in range(n):
            pt = track_points[i]
            hdg = eff_headings[i] if use_rot else None
            if pt.minimap_xy is None or pt.minimap_state in ("lost", "skydive") or (use_rot and hdg is None):
                continue
            mm_160 = frames_bgr_160[i] if (frames_bgr_160 is not None and i < len(frames_bgr_160)) else None
            if mm_160 is None:
                continue
            batch_idxs.append(i)
            batch_frames.append(mm_160)
            batch_rot.append(use_rot)
            batch_hdgs.append(hdg)
            batch_dead.append(tuple(s for s in (0, 1) if mate_states[i][s] == "dead"))
        if batch_idxs:
            batch_out = dart_inf.predict_batch(
                batch_frames,
                slot_hues[0],
                slot_hues[1],
                is_rot_list=batch_rot,
                headings_deg=batch_hdgs,
                dead_slots_list=batch_dead,
                min_prob=t_keep,
                max_k=5,
                min_valid_bright_frac=0.45,
                batch_size=16,
            )
            for idx_b, peaks_b in zip(batch_idxs, batch_out):
                dart_peaks_by_idx[idx_b] = peaks_b

    for i in range(n):
        pt = track_points[i]
        hdg = eff_headings[i] if use_rot else None
        if pt.minimap_xy is None or pt.minimap_state in ("lost", "skydive") or (use_rot and hdg is None):
            continue
        sz4k = float(np.interp(pt.t, anc_t, anc_sz)) if len(anc_t) else default_sz4k
        npp = (sz4k / 4096.0) / 96.0
        frame_npp[i] = npp
        px, py = float(pt.minimap_xy[0]), float(pt.minimap_xy[1])
        dead_slots = tuple(s for s in (0, 1) if mate_states[i][s] == "dead")

        if use_dart160 and dart_inf is not None:
            mm_160 = frames_bgr_160[i] if (frames_bgr_160 is not None and i < len(frames_bgr_160)) else None
            if mm_160 is not None:
                peaks_by_slot = (
                    dart_peaks_by_idx.get(i)
                    if use_dart_batch
                    else dart_inf.predict_frame(
                        mm_160,
                        slot_hues[0],
                        slot_hues[1],
                        is_rot=use_rot,
                        heading_deg=hdg,
                        min_prob=t_keep,
                        dead_slots=dead_slots,
                        max_k=5,
                    )
                )
                if peaks_by_slot:
                    for s in (0, 1):
                        if slot_hues[s] is None:
                            continue
                        for pk in peaks_by_slot.get(s, ()):
                            dx_p, dy_p = float(pk["dx"]), float(pk["dy"])
                            wx, wy = px + dx_p * npp, py + dy_p * npp
                            if 0.0 <= wx <= 1.0 and 0.0 <= wy <= 1.0:
                                raw_obs[i].append(
                                    {
                                        "slot": s,
                                        "dx": round(dx_p, 3),
                                        "dy": round(dy_p, 3),
                                        "r_px": float(pk.get("r_px", math.hypot(dx_p, dy_p))),
                                        "prob": float(pk["prob"]),
                                        "fi": i,
                                        "t": float(pt.t),
                                        "wx": wx,
                                        "wy": wy,
                                        "dist_m": math.hypot(wx - px, wy - py) * span_m,
                                    }
                                )
            # 仅当存在未被高置信度燕尾标检出的存活槽位时才回退提取边框方位角
            surviving_slots = [s for s in (0, 1) if slot_hues[s] is not None and s not in dead_slots]
            need_border = bool(surviving_slots) and any(
                not any(int(obs["slot"]) == s and float(obs["prob"]) >= t_birth for obs in raw_obs[i])
                for s in surviving_slots
            )
            if pyr is not None and need_border:
                mm_bgr, used_crcb = _get_bgr_96(i, mm_160)
                if mm_bgr is not None:
                    aligned_mm, _, atlas_bgr = align_minimap_and_atlas_96(
                        mm_bgr, pyr, px, py, sz4k, is_rot=use_rot, heading_deg=hdg, need_bgr=True,
                    )
                    if aligned_mm is not None and atlas_bgr is not None:
                        _, clmp = extract_teammate_candidates_atlas_96(
                            aligned_mm,
                            atlas_bgr,
                            eff_hues=eff_hues,
                            eff_hue_origins=eff_origins,
                            is_rot=use_rot,
                            heading_deg=hdg,
                            dead_slots=dead_slots,
                            already_aligned=True,
                            from_crcb=used_crcb,
                            border_only=True,
                        )
                        clamped_all[i] = clmp
            continue

        mm_160 = frames_bgr_160[i] if (frames_bgr_160 is not None and i < len(frames_bgr_160)) else None
        mm_bgr, used_crcb = _get_bgr_96(i, mm_160)
        if mm_bgr is None or pyr is None:
            continue
        aligned_mm, _, atlas_bgr = align_minimap_and_atlas_96(
            mm_bgr, pyr, px, py, sz4k, is_rot=use_rot, heading_deg=hdg, need_bgr=True,
        )
        if aligned_mm is None or atlas_bgr is None:
            continue
        if use_heatmap and hm_inf is not None:
            peaks_by_slot = hm_inf.predict_frame(
                aligned_mm,
                atlas_bgr,
                slot_hues[0],
                slot_hues[1],
                is_rot=use_rot,
                min_prob=hm_thr["t_keep"],
                dead_slots=dead_slots,
                max_k=3,
            )
            if peaks_by_slot:
                for s in (0, 1):
                    if slot_hues[s] is None:
                        continue
                    for pk in peaks_by_slot.get(s, ()):
                        dx_p, dy_p = float(pk["dx"]), float(pk["dy"])
                        wx, wy = px + dx_p * npp, py + dy_p * npp
                        if 0.0 <= wx <= 1.0 and 0.0 <= wy <= 1.0:
                            raw_obs[i].append(
                                {
                                    "slot": s,
                                    "dx": round(dx_p, 3),
                                    "dy": round(dy_p, 3),
                                    "r_px": float(pk.get("r_px", math.hypot(dx_p, dy_p))),
                                    "prob": float(pk["prob"]),
                                    "fi": i,
                                    "t": float(pt.t),
                                    "wx": wx,
                                    "wy": wy,
                                    "dist_m": math.hypot(wx - px, wy - py) * span_m,
                                }
                            )
            # 热图模式仅对边框环带提取夹紧方位角 兼顾超距方向提示与零额外开销
            _, clmp = extract_teammate_candidates_atlas_96(
                aligned_mm,
                atlas_bgr,
                eff_hues=eff_hues,
                eff_hue_origins=eff_origins,
                is_rot=use_rot,
                heading_deg=hdg,
                dead_slots=dead_slots,
                already_aligned=True,
                from_crcb=used_crcb,
                border_only=True,
            )
            clamped_all[i] = clmp
        else:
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

    _filter_static_screen_watermarks(raw_obs, track_points, span_m)
    # 神经检测模式统一启用静态世界图标剔除 压制收割机等固定误锁
    if use_neural:
        _filter_static_world_icons(raw_obs, track_points, mate_states, fm_parsed, span_m)
    pos_dts = [float(track_points[k].t - track_points[k - 1].t) for k in range(1, n) if (track_points[k].t - track_points[k - 1].t) > 0.05]
    accepted = (
        [{} for _ in range(n)]
        if use_neural
        else _filter_tracklets(raw_obs, track_points, mate_states, fm_parsed, has_hues=bool(eff_hues), span_m=span_m, median_dt=float(np.median(pos_dts)) if pos_dts else 1.0)
    )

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
    pending_birth: list[dict[str, Any] | None] = [None, None]
    prev_seg: int | None = None
    out_points: list[TeammateTrackPoint] = []

    for i in range(n):
        pt = track_points[i]
        t_cur, seg = float(pt.t), int(pt.segment_id)
        if prev_seg is not None and seg != prev_seg:
            kfs[0].reset()
            kfs[1].reset()
            pending_birth = [None, None]
        prev_seg = seg
        dts = [max(0.0, t_cur - kfs[s].last_step_t) if kfs[s].initialized else 0.0 for s in (0, 1)]
        for s in (0, 1):
            if mate_states[i][s] == "dead":
                kfs[s].reset()
                pending_birth[s] = None
            else:
                kfs[s].predict(t_cur)
        fm_match = _match_fullmap(fm_parsed, t_cur, seg, slot_hues, kfs, span_m)
        mates: list[TeammateSlotFix] = []
        oor_slots: list[TeammateOorBearing] = []
        for s in (0, 1):
            m_state = mate_states[i][s]
            if m_state == "dead":
                continue
            kf, fm_xy = kfs[s], fm_match.get(s)
            emit_xy: tuple[float, float] | None = None
            emit_st, emit_src = "", ""
            if fm_xy is not None:
                kf.update(fm_xy[0], fm_xy[1], t_cur, kf.r_fm, prob=1.0) if kf.initialized else kf.init_pos(fm_xy[0], fm_xy[1], t_cur, kf.r_fm, prob=1.0)
                pending_birth[s] = None
                emit_xy, emit_st, emit_src = kf.xy(), ("knocked" if m_state == "knocked" else "live"), "fullmap"
            if use_neural:
                cands_s = [c for c in raw_obs[i] if int(c["slot"]) == s]
                if cands_s:
                    cands_s.sort(key=lambda item: float(item["prob"]), reverse=True)
                    gap_prev = (t_cur - kf.last_meas_t) if kf.initialized else 1e9
                    if kf.initialized and gap_prev <= 4.0:
                        # 已跟踪槽位沿门控距离用续接阈值平滑跟踪 保护贴身移动不丢锁
                        gate_m = min(48.0, 14.0 + 11.0 * max(0.1, gap_prev))
                        pkx, pky = kf.xy()
                        in_gate = [
                            c for c in cands_s
                            if float(c["prob"]) >= t_keep and math.hypot(float(c["wx"]) - pkx, float(c["wy"]) - pky) * span_m <= gate_m
                        ]
                        if in_gate:
                            pick = in_gate[0]
                            top_c = cands_s[0]
                            # 门内候选较弱且门外出现远强于门内的新生主峰时跳出伪锁
                            req_escape = max(
                                t_birth + (ctr_margin if float(top_c["r_px"]) < ctr_guard_r else 0.0),
                                float(pick["prob"]) + 0.22,
                            )
                            if top_c is not pick and float(pick["prob"]) < 0.30 and float(top_c["prob"]) >= req_escape:
                                kf.init_pos(float(top_c["wx"]), float(top_c["wy"]), t_cur, kf.r_mm, prob=float(top_c["prob"]))
                            else:
                                kf.update(float(pick["wx"]), float(pick["wy"]), t_cur, kf.r_mm, prob=float(pick["prob"]))
                            pending_birth[s] = None
                            emit_xy, emit_st = kf.xy(), ("knocked" if m_state == "knocked" else "live")
                            emit_src = emit_src or neural_src
                        else:
                            top_c = cands_s[0]
                            ctr_add = ctr_margin if float(top_c["r_px"]) < ctr_guard_r else 0.0
                            req_jump = t_birth + ctr_add
                            # 按隐含速度分档拦截物理不可能瞬移跳变
                            req_tp, _ = _jump_tp_req(kf, top_c, gap_prev, span_m, req_jump)
                            req_jump = max(req_jump, req_tp)
                            if float(top_c["prob"]) >= req_jump and (gap_prev > 2.2 or float(top_c["prob"]) >= 0.65):
                                kf.init_pos(float(top_c["wx"]), float(top_c["wy"]), t_cur, kf.r_mm, prob=float(top_c["prob"]))
                                pending_birth[s] = None
                                emit_xy, emit_st = kf.xy(), ("knocked" if m_state == "knocked" else "live")
                                emit_src = emit_src or neural_src
                    else:
                        # 未跟踪槽位执行双门限滞回与物理中心诞生守卫 抑制中心自箭头假峰
                        top_c = cands_s[0]
                        p_top = float(top_c["prob"])
                        ctr_add = ctr_margin if float(top_c["r_px"]) < ctr_guard_r else 0.0
                        req_1f = t_birth + ctr_add
                        req_tp, v_imp = (
                            _jump_tp_req(kf, top_c, gap_prev, span_m, req_1f)
                            if kf.initialized
                            else (0.0, 0.0)
                        )
                        # 失锁重起轨隐含速度超四十五米每秒时要求双帧一致或高置信度
                        reacq_fast = kf.initialized and v_imp > 45.0
                        req_1f_eff = max(req_1f, req_tp if (4.0 < gap_prev <= 12.0 or reacq_fast) else 0.0, 0.58 if reacq_fast else 0.0)
                        if p_top >= req_1f_eff:
                            kf.init_pos(float(top_c["wx"]), float(top_c["wy"]), t_cur, kf.r_mm, prob=p_top)
                            pending_birth[s] = None
                            emit_xy, emit_st = kf.xy(), ("knocked" if m_state == "knocked" else "live")
                            emit_src = emit_src or neural_src
                        elif p_top >= (t_birth_2f + ctr_add):
                            pb = pending_birth[s]
                            disp_2f_m = (
                                math.hypot(float(top_c["wx"]) - float(pb["wx"]), float(top_c["wy"]) - float(pb["wy"])) * span_m
                                if pb is not None
                                else 1e9
                            )
                            max_disp_2f = 25.0 if reacq_fast else 30.0
                            if (
                                pb is not None
                                and int(pb["seg"]) == seg
                                and 0.05 <= (t_cur - float(pb["t"])) <= 3.0
                                and disp_2f_m <= max_disp_2f
                            ):
                                # 拦截边缘静态假峰两帧低置信诞生 放宽位移容差覆盖收割机抖动
                                is_edge_static = (float(top_c["r_px"]) >= 33.0 or float(top_c.get("dist_m", 0.0)) >= 160.0) and disp_2f_m < 9.0
                                pb_max = max(p_top, float(pb["prob"]))
                                edge_block = is_edge_static and pb_max < req_1f
                                tp_block = (
                                    kf.initialized
                                    and not reacq_fast
                                    and 4.0 < gap_prev <= 12.0
                                    and v_imp > 16.0
                                    and pb_max < req_tp
                                )
                                if edge_block or tp_block:
                                    pending_birth[s] = {"t": t_cur, "seg": seg, "wx": float(top_c["wx"]), "wy": float(top_c["wy"]), "prob": p_top}
                                else:
                                    kf.init_pos(float(top_c["wx"]), float(top_c["wy"]), t_cur, kf.r_mm, prob=pb_max)
                                    kf.meas_count = 2
                                    pending_birth[s] = None
                                    emit_xy, emit_st = kf.xy(), ("knocked" if m_state == "knocked" else "live")
                                    emit_src = emit_src or neural_src
                            else:
                                pending_birth[s] = {"t": t_cur, "seg": seg, "wx": float(top_c["wx"]), "wy": float(top_c["wy"]), "prob": p_top}
            else:
                meas = accepted[i].get(s)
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
                elif use_neural:
                    # 神经检测模式卡尔曼防漂守卫 仅高置信已稳锁且预测点仍在视野内域时短时滑行
                    if kf.meas_count >= 4 and kf.max_prob >= 0.45 and pt.minimap_xy is not None and pt.minimap_state not in ("lost", "skydive"):
                        pkx, pky = kf.xy()
                        npp_i = max(frame_npp[i], 1e-6)
                        pdx = (pkx - float(pt.minimap_xy[0])) / npp_i
                        pdy = (pky - float(pt.minimap_xy[1])) / npp_i
                        pr_px = math.hypot(pdx, pdy)
                        in_dom = (pr_px < 35.5) if use_rot else (abs(pdx) < 40.5 and abs(pdy) < 40.5)
                        max_coast = 2.2 if pr_px < 9.0 else 1.0
                        if in_dom and gap <= max_coast:
                            kf.x[2] *= 0.82 ** dts[s]
                            kf.x[3] *= 0.82 ** dts[s]
                            emit_xy, emit_st, emit_src = kf.xy(), "estimated", "kalman"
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
        dead_slots_i = tuple(s for s in (0, 1) if mate_states[i][s] == "dead")
        dists = [m.dist_m for m in mates if m.dist_m is not None]
        out_points.append(TeammateTrackPoint(
            t=round(t_cur, 3), segment_id=seg,
            nearest_mate_m=round(min(dists), 1) if dists else None,
            max_mate_m=round(max(dists), 1) if dists else None,
            tracked_mates=len(mates), out_of_range_count=len(oor_slots),
            mates_xy=[m.xy for m in mates], mates=mates, oor_slots=oor_slots,
            dead_slots=dead_slots_i,
        ))
    if use_neural:
        out_points = _bridge_teammate_gps_tunnels(out_points, track_points, mate_states, span_m)
    # 两条路径统一执行存活队友最后位置保持
    if hold_surviving:
        out_points = _hold_surviving_teammates(out_points, mate_states, track_points)
    return out_points, slot_hues
