"""赛后复盘分析核心：统一构建 v3.1 .replay.json、离线录像回扫与双视角协同诊断。

单点收口所有赛后时间轴组装逻辑，供以下两条路径共用：
1. match_replay_buffer.SealedMatchBuffer（局内黑盒轻量切片 -> 终局 <0.5s 原子封存，无录像也可用）
2. analyze_video_to_replay（已封装 MP4 录像经 evo-ffmpeg 离线单次硬解回扫）

严格遵守原则 1（零注入、零游戏内浮层）、原则 2（仅赛后后台运行）与原则 4（读不出填 null 不填 0）。
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

import hud as hud_mod
import layout
import minimap_vo
import recorder
import replay_audio_events
import replay_pressure
from crnn_runtime import (
    CrnnInferencer,
    DamageStreamTracker,
    FightSegmenter,
    get_canonical_hud_cropper,
    load_hot_inferencer,
    parse_clock_seconds,
    read_game_priors,
)
from paths import CONFIG_DIR, DATA_DIR

SCHEMA_VERSION = 1
ANALYSIS_REVISION = 3
REPLAY_SUFFIX = ".replay.json"
REPLAYS_DIR_NAME = "replays"
LATEST_INDEX_NAME = "latest.json"
MAX_REPLAY_FILES = 200

_MINIMAP_LAYOUT_PATH = CONFIG_DIR / "crnn_hud" / "minimap_layout.json"
_MINIMAP_CFG = json.loads(_MINIMAP_LAYOUT_PATH.read_text(encoding="utf-8")) if _MINIMAP_LAYOUT_PATH.is_file() else {}
_MINIMAP_BASE = tuple(_MINIMAP_CFG.get("base_resolution", (1920, 1080)))
_MINIMAP_REGIONS = _MINIMAP_CFG.get("regions") or {}

_WEAPONS_CFG_PATH = CONFIG_DIR / "weapons.json"
_WEAPON_LABELS: dict[str, str] = {}
if _WEAPONS_CFG_PATH.is_file():
    try:
        _w_raw = json.loads(_WEAPONS_CFG_PATH.read_text(encoding="utf-8")).get("weapons") or {}
        _WEAPON_LABELS = {k: str(v.get("zh") or k) for k, v in _w_raw.items() if isinstance(v, dict)}
    except (OSError, ValueError):
        _WEAPON_LABELS = {}

_MAP_ALIASES: dict[str, tuple[str, str]] = {
    "mp_rr_tropic_island_mu2_landscape": ("storm_point", "风暴点"),
    "mp_rr_tropic_island_mu2_hopscotch": ("storm_point__hopscotch", "风暴点"),
    "mp_rr_tropic_island": ("storm_point", "风暴点"),
    "storm point": ("storm_point", "风暴点"),
    "storm_point": ("storm_point", "风暴点"),
    "storm_point__hopscotch": ("storm_point__hopscotch", "风暴点"),
    "风暴点": ("storm_point", "风暴点"),
    "mp_rr_desertlands_mu5": ("worlds_edge", "世界尽头"),
    "mp_rr_desertlands_holiday": ("worlds_edge__holiday", "世界尽头"),
    "mp_rr_desertlands": ("worlds_edge", "世界尽头"),
    "world's edge": ("worlds_edge", "世界尽头"),
    "worlds_edge": ("worlds_edge", "世界尽头"),
    "worlds_edge__holiday": ("worlds_edge__holiday", "世界尽头"),
    "世界尽头": ("worlds_edge", "世界尽头"),
    "mp_rr_olympus_mu3": ("olympus", "奥林匹斯"),
    "mp_rr_olympus_mu3_uh_winter": ("olympus__uh_winter", "奥林匹斯"),
    "mp_rr_olympus": ("olympus", "奥林匹斯"),
    "olympus": ("olympus", "奥林匹斯"),
    "olympus__uh_winter": ("olympus__uh_winter", "奥林匹斯"),
    "奥林匹斯": ("olympus", "奥林匹斯"),
    "mp_rr_divided_moon_mu1": ("broken_moon", "残月"),
    "mp_rr_divided_moon_mu1_uh": ("broken_moon__uh", "残月"),
    "mp_rr_divided_moon": ("broken_moon", "残月"),
    "broken moon": ("broken_moon", "残月"),
    "broken_moon": ("broken_moon", "残月"),
    "broken_moon__uh": ("broken_moon__uh", "残月"),
    "残月": ("broken_moon", "残月"),
    "mp_rr_district_mu1": ("e_district", "电力区域"),
    "mp_rr_district_mu1_night": ("e_district__night", "电力区域"),
    "mp_rr_district_mu1_uh": ("e_district__uh", "电力区域"),
    "mp_rr_district": ("e_district", "电力区域"),
    "e-district": ("e_district", "电力区域"),
    "e_district": ("e_district", "电力区域"),
    "e_district__night": ("e_district__night", "电力区域"),
    "e_district__uh": ("e_district__uh", "电力区域"),
    "电力区域": ("e_district", "电力区域"),
    "mp_rr_canyonlands_hu_avt": ("kings_canyon", "诸王峡谷"),
    "mp_rr_canyonlands_mu4": ("kings_canyon", "诸王峡谷"),
    "mp_rr_canyonlands": ("kings_canyon", "诸王峡谷"),
    "kings canyon": ("kings_canyon", "诸王峡谷"),
    "kings_canyon": ("kings_canyon", "诸王峡谷"),
    "诸王峡谷": ("kings_canyon", "诸王峡谷"),
}

_FULLMAP_DETECTOR_OVERRIDE: Callable[..., bool] | None = None
_MAP_REGISTER_OVERRIDE: Any = False  # False=未覆盖 None=强制禁用 module=覆盖模块
_MAP_REGISTER_CACHE: Any = False
_MICRO_HUD_CACHE: Any = False

FULLMAP_SIZE = 512
FULLMAP_JPEG_QUALITY = 88
FULLMAP_MIN_INTERVAL_SEC = 5.0
MAX_FULLMAP_FRAMES = 16
MINIMAP_BGR_INTERVAL_SEC = 8.0  # 兼容旧名：平稳帧差窗口 [6.5s, 10.0s] 采 96x96 BGR 关键帧
MINIMAP_BGR_MIN_INTERVAL_SEC = 6.5
MINIMAP_BGR_MAX_INTERVAL_SEC = 10.0
VITALS_SWATCH_INTERVAL_SEC = 15.0  # 每 15s 采一次左下角队友色标纯色相
BY_MATCH_DIR_NAME = "by_match"
MAIN_MAP_SLUGS: tuple[str, ...] = (
    "worlds_edge",
    "olympus",
    "storm_point",
    "broken_moon",
    "e_district",
    "kings_canyon",
)
CRNN_INFER_WIDTH = 128  # 避免 4 位缩圈时钟（MM:SS）在 width=96 下被横向挤压
RING_PHASE_SAMPLE_INTERVAL_SEC = 15.0  # 等待期每 15 秒采 1 次圈号（0.09ms，零显存）

RING_PHASE_TEMPLATES_PATH = CONFIG_DIR / "crnn_hud" / "ring_phase_templates.npz"
_RING_BADGE_YY, _RING_BADGE_XX = np.ogrid[:25, :25]
_RING_BADGE_RR = np.hypot(_RING_BADGE_XX - 12.0, _RING_BADGE_YY - 12.0)
_RING_BADGE_RING_MASK = (_RING_BADGE_RR >= 9.4) & (_RING_BADGE_RR <= 11.8)
_RING_BADGE_MOAT_MASK = (_RING_BADGE_RR >= 5.2) & (_RING_BADGE_RR <= 8.8)
_RING_BADGE_CORE_MASK = _RING_BADGE_RR <= 5.2
_RING_BADGE_TPL = np.zeros((25, 25), dtype=np.float32)
_RING_BADGE_TPL[_RING_BADGE_RING_MASK] = 1.0
_RING_BADGE_TPL[_RING_BADGE_MOAT_MASK] = -float(_RING_BADGE_RING_MASK.sum()) / float(_RING_BADGE_MOAT_MASK.sum())
_RING_PHASE_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def resolve_map_info(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    match = payload.get("match") if isinstance(payload.get("match"), dict) else {}
    meta = payload.get("model_meta") if isinstance(payload.get("model_meta"), dict) else {}
    for cand in (match.get("map_code"), match.get("map"), meta.get("map_code"), meta.get("map_name"), payload.get("map_name")):
        if isinstance(cand, str) and cand.strip():
            key = cand.strip().lower()
            if key in _MAP_ALIASES:
                return _MAP_ALIASES[key]
            return None, cand.strip()
    return None, None


def _build_ring_decisions(
    samples: list[dict[str, Any]],
    fullmap_anchors: list[dict[str, Any]],
    fights: list[dict[str, Any]],
    map_span_meters: float | None,
) -> list[dict[str, Any]]:
    """按轮次汇总客观大圈/小圈进圈节奏（仅统计实际观测到安全区的轮次，未观测轮次诚实标注原因）。"""
    phase_windows: dict[int, dict[str, Any]] = {}
    for s in samples:
        if not isinstance(s, dict):
            continue
        rp = s.get("ring_phase")
        if not isinstance(rp, int) or not (1 <= rp <= 6):
            continue
        t = float(s.get("t") or 0.0)
        rc = bool(s.get("ring_closing"))
        pw = phase_windows.get(rp)
        if pw is None:
            phase_windows[rp] = {"t_start": t, "t_end": t, "t_close": t if rc else None}
        else:
            if t < pw["t_start"]:
                pw["t_start"] = t
            if t > pw["t_end"]:
                pw["t_end"] = t
            if rc and pw["t_close"] is None:
                pw["t_close"] = t

    def _nearest_phase_for_t(t_val: float) -> int | None:
        best_p: int | None = None
        best_dt = 15.0
        for s in samples:
            if not isinstance(s, dict):
                continue
            rp = s.get("ring_phase")
            if not isinstance(rp, int) or not (1 <= rp <= 6):
                continue
            dt = abs(float(s.get("t") or 0.0) - t_val)
            if dt < best_dt:
                best_dt = dt
                best_p = rp
        return best_p

    observed_zones: dict[int, dict[str, Any]] = {}

    def _consider_zone(rnd: int, sz: dict[str, Any], t_val: float, src_hint: str | None) -> None:
        try:
            cx, cy, r = float(sz["cx"]), float(sz["cy"]), float(sz["r"])
        except (KeyError, TypeError, ValueError):
            return
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r) and r >= 0.0):
            return
        src = str(sz.get("source") or src_hint or "fullmap")
        prio = 2 if ("fullmap" in src or src == "liveapi") else 1
        conf = float(sz.get("conf") or (0.95 if prio == 2 else 0.7))
        cur = observed_zones.get(rnd)
        if cur is None or (prio, conf, t_val) >= (cur["_prio"], cur["_conf"], cur["t"]):
            observed_zones[rnd] = {
                "cx": round(cx, 5),
                "cy": round(cy, 5),
                "r": round(r, 5),
                "source": src,
                "t": round(t_val, 3),
                "_prio": prio,
                "_conf": conf,
            }

    for anc in fullmap_anchors:
        if not isinstance(anc, dict):
            continue
        sz = anc.get("safe_zone")
        if not isinstance(sz, dict):
            continue
        t_a = float(anc.get("t") or 0.0)
        rnd = sz.get("round")
        if not isinstance(rnd, int) or not (1 <= rnd <= 6):
            rnd = _nearest_phase_for_t(t_a)
        if rnd is not None:
            src_h = anc.get("source") or ("fullmap" if anc.get("player_xy") is not None else "minimap")
            _consider_zone(rnd, sz, t_a, str(src_h))

    for s in samples:
        if not isinstance(s, dict):
            continue
        sz = s.get("safe_zone")
        if not isinstance(sz, dict):
            continue
        rnd = sz.get("round") if isinstance(sz.get("round"), int) else s.get("ring_phase")
        if isinstance(rnd, int) and 1 <= rnd <= 6:
            _consider_zone(rnd, sz, float(s.get("t") or 0.0), sz.get("source"))

    all_rounds = sorted(set(phase_windows.keys()) | set(observed_zones.keys()))
    if not all_rounds:
        return []

    usable_pts: list[tuple[float, float, float]] = []
    for s in samples:
        if not isinstance(s, dict):
            continue
        xy = s.get("minimap_xy")
        if (
            isinstance(xy, (list, tuple))
            and len(xy) == 2
            and s.get("minimap_state") not in ("lost", "skydive")
        ):
            try:
                usable_pts.append((float(s.get("t") or 0.0), float(xy[0]), float(xy[1])))
            except (TypeError, ValueError):
                pass

    decisions: list[dict[str, Any]] = []
    for rnd in all_rounds:
        tier = "macro" if rnd <= 2 else "micro"
        tier_label = "大圈" if rnd <= 2 else "小圈"
        pw = phase_windows.get(rnd)
        zone = observed_zones.get(rnd)
        t_start = round(float(pw["t_start"]), 3) if pw else (zone["t"] if zone else 0.0)
        t_end = round(float(pw["t_end"]), 3) if pw else t_start
        t_close = round(float(pw["t_close"]), 3) if (pw and pw["t_close"] is not None) else None

        if zone is None:
            decisions.append(
                {
                    "round": rnd,
                    "tier": tier,
                    "tier_label": tier_label,
                    "observed": False,
                    "t_start": t_start,
                    "t_end": t_end,
                    "t_close": t_close,
                    "safe_zone": None,
                    "reason": "未观测到安全区（缺少大地图或圈边画面）",
                }
            )
            continue

        cx, cy, r = zone["cx"], zone["cy"], zone["r"]
        pts_r = [(t, x, y) for (t, x, y) in usable_pts if t_start <= t <= t_end]
        edge_norms = [r - math.hypot(x - cx, y - cy) for (_, x, y) in pts_r]
        inside_ratio: float | None = None
        median_edge_m: float | None = None
        enter_t: float | None = None
        timing_key: str | None = None
        timing_label: str | None = None

        if edge_norms:
            inside_n = sum(1 for d in edge_norms if d >= 0.0)
            inside_ratio = round(inside_n / len(edge_norms), 3)
            if map_span_meters and map_span_meters > 0:
                median_edge_m = round(float(np.median(edge_norms)) * float(map_span_meters), 1)
            for (pt_t, _, _), d in zip(pts_r, edge_norms):
                if d >= 0.0:
                    enter_t = round(pt_t, 2)
                    break
            started_inside = edge_norms[0] >= 0.0
            if inside_ratio >= 0.70 and (started_inside or (enter_t is not None and enter_t - t_start <= 20.0)):
                timing_key, timing_label = "early_hold", "提前占位"
            elif enter_t is not None and (t_close is None or enter_t <= t_close + 5.0):
                timing_key, timing_label = "wait_rotate", "等待期进圈"
            elif enter_t is not None:
                timing_key, timing_label = "edge_rotate", "缩圈贴边"
            else:
                timing_key, timing_label = "outside_play", "圈外拉扯"

        fights_in = 0
        fights_out = 0
        for fw in fights:
            if not isinstance(fw, dict):
                continue
            ft0 = float(fw.get("t_start") or 0.0)
            ft1 = max(ft0, float(fw.get("t_last") or ft0))
            if not (t_start - 2.0 <= ft0 <= t_end + 2.0):
                continue
            fpts = [(x, y) for (t, x, y) in usable_pts if ft0 - 2.0 <= t <= ft1 + 2.0]
            if not fpts:
                continue
            mx = sum(p[0] for p in fpts) / len(fpts)
            my = sum(p[1] for p in fpts) / len(fpts)
            if math.hypot(mx - cx, my - cy) <= r:
                fights_in += 1
            else:
                fights_out += 1

        decisions.append(
            {
                "round": rnd,
                "tier": tier,
                "tier_label": tier_label,
                "observed": True,
                "t_start": t_start,
                "t_end": t_end,
                "t_close": t_close,
                "safe_zone": {"cx": cx, "cy": cy, "r": r, "source": zone["source"]},
                "inside_ratio": inside_ratio,
                "median_edge_m": median_edge_m,
                "enter_t": enter_t,
                "enter_timing_key": timing_key,
                "enter_timing": timing_label,
                "fights_inside": fights_in,
                "fights_outside": fights_out,
            }
        )
    return decisions


def _attach_fight_formations(
    fights: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    squad_spread: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """结合自身位置/朝向与小地图队友估算坐标，为每波交火附加客观阵型标签（无实测队友点不伪造）。"""
    if not fights or not isinstance(squad_spread, dict):
        return fights
    sp_pts = squad_spread.get("points")
    if not isinstance(sp_pts, list) or not sp_pts:
        return fights

    pose_by_t: list[tuple[float, int, float, float, float | None]] = []
    for s in samples:
        if not isinstance(s, dict):
            continue
        xy = s.get("minimap_xy")
        if isinstance(xy, (list, tuple)) and len(xy) == 2 and s.get("minimap_state") not in ("lost", "skydive"):
            hdg = s.get("heading_deg")
            pose_by_t.append(
                (
                    float(s.get("t") or 0.0),
                    int(s.get("segment_id") or 0),
                    float(xy[0]),
                    float(xy[1]),
                    float(hdg) if isinstance(hdg, (int, float)) else None,
                )
            )

    out_fights: list[dict[str, Any]] = []
    for fw in fights:
        if not isinstance(fw, dict):
            out_fights.append(fw)
            continue
        item = dict(fw)
        t0 = float(item.get("t_start") or 0.0)
        t1 = max(t0, float(item.get("t_last") or t0))
        f_seg = item.get("segment_id")
        win_pts = [
            p
            for p in sp_pts
            if isinstance(p, dict)
            and (t0 - 3.0) <= float(p.get("t") or -999.0) <= (t1 + 3.0)
            and (f_seg is None or p.get("segment_id") is None or int(p["segment_id"]) == int(f_seg))
        ]
        tracked = [p for p in win_pts if int(p.get("tracked_mates") or 0) > 0 and p.get("nearest_mate_m") is not None]
        oor_only = [p for p in win_pts if int(p.get("out_of_range_count") or 0) > 0 and int(p.get("tracked_mates") or 0) == 0]
        if not tracked and not oor_only:
            out_fights.append(item)
            continue
        if not tracked:
            item["formation"] = {
                "kind": "spread",
                "label": "阵型脱节",
                "nearest_m": None,
                "max_m": None,
                "mates_seen": 0,
                "out_of_range": True,
            }
            out_fights.append(item)
            continue

        med_near = round(float(np.median([float(p["nearest_mate_m"]) for p in tracked])), 1)
        med_max = round(
            float(np.median([float(p.get("max_mate_m") or p["nearest_mate_m"]) for p in tracked])),
            1,
        )
        mates_seen = max(int(p.get("tracked_mates") or 0) for p in tracked)
        flank_angles: list[float] = []
        pair_angles: list[float] = []
        for p in tracked:
            mxy = p.get("mates_xy")
            if not isinstance(mxy, list) or not mxy or not pose_by_t:
                continue
            tp = float(p.get("t") or 0.0)
            nearest_pose = min(pose_by_t, key=lambda r: abs(r[0] - tp))
            if abs(nearest_pose[0] - tp) > 2.5:
                continue
            _, _, px, py, hdg = nearest_pose
            vecs: list[tuple[float, float]] = []
            for m in mxy:
                if isinstance(m, (list, tuple)) and len(m) == 2:
                    dx, dy = float(m[0]) - px, float(m[1]) - py
                    dist = math.hypot(dx, dy)
                    if dist > 1e-5:
                        vecs.append((dx / dist, dy / dist))
            if hdg is not None and vecs:
                rad = math.radians(hdg)
                fx, fy = math.sin(rad), -math.cos(rad)
                for ux, uy in vecs:
                    dot = min(1.0, max(0.0, abs(ux * fx + uy * fy)))
                    flank_angles.append(math.degrees(math.acos(dot)))
            if len(vecs) >= 2:
                dot2 = min(1.0, max(-1.0, vecs[0][0] * vecs[1][0] + vecs[0][1] * vecs[1][1]))
                pair_angles.append(math.degrees(math.acos(dot2)))

        if med_max <= 35.0:
            kind, label = "tight", "紧密抱团"
        elif med_near > 85.0:
            kind, label = "spread", "阵型分散"
        elif (flank_angles and float(np.median(flank_angles)) >= 38.0) or (pair_angles and float(np.median(pair_angles)) >= 45.0):
            kind, label = "flank", "侧翼展开"
        else:
            kind, label = "inline", "前后纵深"

        item["formation"] = {
            "kind": kind,
            "label": label,
            "nearest_m": med_near,
            "max_m": med_max,
            "mates_seen": mates_seen,
            "out_of_range": bool(oor_only),
        }
        out_fights.append(item)
    return out_fights


def _fmt_ring_clock_str(sec: int) -> str:
    s = max(0, int(sec))
    return f"{s // 60:02d}:{s % 60:02d}"


def _stabilize_continuous_telemetry(samples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """按物理连续规律补全圈号 缩圈态 倒计时 剩余队人数 累计伤害与朝向 消除回放闪烁"""
    rows: list[dict[str, Any]] = [dict(s) for s in samples if isinstance(s, dict) and isinstance(s.get("t"), (int, float))]
    n = len(rows)
    if n < 2:
        return rows
    rows.sort(key=lambda r: float(r["t"]))

    # 1 清除开局跳伞落地点之前的误报缩圈态与孤立时钟毛刺
    first_ground_idx = next(
        (i for i, r in enumerate(rows) if int(r.get("segment_id") or 0) == 0 and r.get("minimap_state") not in ("skydive", None)),
        None,
    )
    if first_ground_idx is not None and first_ground_idx > 0:
        for i in range(first_ground_idx):
            if rows[i].get("minimap_state") == "skydive" and rows[i].get("ring_closing"):
                rows[i]["ring_phase"] = None
                rows[i]["ring_closing"] = False
                rows[i]["ring_clock_sec"] = None
                rows[i]["ring_clock"] = None

    # 2 圈号单调清洗与缺失桥接 排除单帧跳变毛刺后用前后一致圈号补齐空洞
    raw_ph = [int(r["ring_phase"]) if isinstance(r.get("ring_phase"), (int, float)) and 1 <= int(r["ring_phase"]) <= 6 else None for r in rows]
    clean_ph = list(raw_ph)
    for i in range(n):
        v = clean_ph[i]
        if v is None:
            continue
        prev_v = next((clean_ph[k] for k in range(i - 1, -1, -1) if clean_ph[k] is not None), None)
        next_v = next((clean_ph[k] for k in range(i + 1, n) if clean_ph[k] is not None), None)
        if prev_v is not None and next_v is not None and prev_v == next_v and v != prev_v:
            clean_ph[i] = prev_v
        elif prev_v is not None and v < prev_v:
            clean_ph[i] = prev_v

    # 圈号前后桥接 相同圈号之间全填 不同圈号交界按上一圈延续至下一圈首帧
    valid_ph_idx = [i for i, v in enumerate(clean_ph) if v is not None]
    if valid_ph_idx:
        for a_pos, b_pos in zip(valid_ph_idx, valid_ph_idx[1:]):
            va, vb = clean_ph[a_pos], clean_ph[b_pos]
            for k in range(a_pos + 1, b_pos):
                clean_ph[k] = va
        # 落地后首个已知圈号为第一圈时向落地首帧自然回补第一圈
        first_i = valid_ph_idx[0]
        if clean_ph[first_i] == 1 and first_ground_idx is not None and first_ground_idx < first_i:
            if (float(rows[first_i]["t"]) - float(rows[first_ground_idx]["t"])) <= 220.0:
                for k in range(first_ground_idx, first_i):
                    clean_ph[k] = 1
        # 末帧向后保持最后已知圈号
        last_i = valid_ph_idx[-1]
        for k in range(last_i + 1, n):
            clean_ph[k] = clean_ph[last_i]
    for i in range(n):
        rows[i]["ring_phase"] = clean_ph[i]

    # 3 缩圈状态去抖与短空洞桥接 去除两秒内孤立误触 桥接同圈内八秒以内的短暂丢失
    cls_arr = [bool(r.get("ring_closing")) for r in rows]
    i = 0
    while i < n:
        if not cls_arr[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and cls_arr[j + 1] and clean_ph[j + 1] == clean_ph[i]:
            j += 1
        span_t = float(rows[j]["t"]) - float(rows[i]["t"])
        if span_t < 1.8 and (j - i + 1) <= 2:
            # 确认前后两秒内无同圈缩圈支持则视为孤立误触
            near_prev = any(cls_arr[k] and clean_ph[k] == clean_ph[i] and (float(rows[i]["t"]) - float(rows[k]["t"])) <= 4.0 for k in range(max(0, i - 8), i))
            near_next = any(cls_arr[k] and clean_ph[k] == clean_ph[i] and (float(rows[k]["t"]) - float(rows[j]["t"])) <= 4.0 for k in range(j + 1, min(n, j + 9)))
            if not near_prev and not near_next:
                for k in range(i, j + 1):
                    cls_arr[k] = False
        i = j + 1

    i = 0
    while i < n:
        if cls_arr[i]:
            j = i + 1
            while j < n and not cls_arr[j] and clean_ph[j] == clean_ph[i] and (float(rows[j]["t"]) - float(rows[i]["t"])) <= 8.0:
                j += 1
            if j < n and cls_arr[j] and clean_ph[j] == clean_ph[i]:
                for k in range(i + 1, j):
                    cls_arr[k] = True
                i = j
                continue
        i += 1
    for i in range(n):
        rows[i]["ring_closing"] = cls_arr[i]

    # 4 缩圈倒计时按负一秒每秒精确锁相 按圈号与缩圈态连续段拟合零点时刻并补齐缺失帧
    i = 0
    while i < n:
        ph = clean_ph[i]
        if ph is None:
            i += 1
            continue
        is_c = cls_arr[i]
        j = i
        while j + 1 < n and clean_ph[j + 1] == ph and cls_arr[j + 1] == is_c:
            j += 1
        max_sec = 299 if is_c else 240
        anchors: list[tuple[float, float]] = []
        for k in range(i, j + 1):
            sc = rows[k].get("ring_clock_sec")
            if isinstance(sc, (int, float)) and 0 <= float(sc) <= max_sec:
                anchors.append((float(rows[k]["t"]), float(sc)))
        if anchors:
            t_zeros = [t_a + s_a for t_a, s_a in anchors]
            best_inliers: list[float] = []
            for tz in t_zeros:
                inl = [tz2 for tz2 in t_zeros if abs(tz2 - tz) <= 2.5]
                if len(inl) > len(best_inliers):
                    best_inliers = inl
            if len(best_inliers) >= 2 or (len(best_inliers) == 1 and (float(rows[j]["t"]) - float(rows[i]["t"])) <= 20.0):
                t_zero_lock = float(np.median(best_inliers))
                for k in range(i, j + 1):
                    tk = float(rows[k]["t"])
                    rem = t_zero_lock - tk
                    if -0.4 <= rem <= max_sec + 1.0:
                        sec_i = max(0, min(max_sec, int(round(rem))))
                        rows[k]["ring_clock_sec"] = sec_i
                        rows[k]["ring_clock"] = _fmt_ring_clock_str(sec_i)
        i = j + 1

    # 5 剩余队伍与人数单调护栏与空洞保持 消除跳帧闪烁
    last_sq: int | None = None
    last_pl: int | None = None
    for i in range(n):
        sq_raw = rows[i].get("squads_left")
        pl_raw = rows[i].get("players_left")
        sq = int(sq_raw) if isinstance(sq_raw, (int, float)) and 1 <= int(sq_raw) <= 30 else None
        pl = int(pl_raw) if isinstance(pl_raw, (int, float)) and 1 <= int(pl_raw) <= 65 else None
        if sq is not None:
            if last_sq is not None and sq > last_sq:
                # 若后续三帧内回落至原值以下则视为单帧上跳毛刺
                reverts = any(
                    isinstance(rows[k].get("squads_left"), (int, float)) and int(rows[k]["squads_left"]) <= last_sq
                    for k in range(i + 1, min(n, i + 5))
                )
                if reverts:
                    sq = last_sq
            last_sq = sq
        elif last_sq is not None:
            sq = last_sq

        if pl is not None:
            if sq is not None and not (sq <= pl <= sq * 3):
                pl = last_pl if (last_pl is not None and sq <= last_pl <= sq * 3) else None
            if pl is not None:
                last_pl = pl
        elif last_pl is not None:
            if sq is None or (sq <= last_pl <= sq * 3):
                pl = last_pl
            elif sq is not None:
                pl = min(last_pl, sq * 3)
                last_pl = pl
        rows[i]["squads_left"] = sq
        rows[i]["players_left"] = pl

    # 6 累计伤害 击杀 助攻单调前向保持 以及同段四秒内朝向圆弧插值
    last_dmg: int | None = None
    last_k: int | None = None
    last_a: int | None = None
    for i in range(n):
        d = rows[i].get("damage")
        if isinstance(d, (int, float)) and (last_dmg is None or int(d) >= last_dmg):
            last_dmg = int(d)
        elif last_dmg is not None:
            rows[i]["damage"] = last_dmg
        kv = rows[i].get("kills")
        if isinstance(kv, (int, float)) and (last_k is None or int(kv) >= last_k):
            last_k = int(kv)
        elif last_k is not None:
            rows[i]["kills"] = last_k
        av = rows[i].get("assists")
        if isinstance(av, (int, float)) and (last_a is None or int(av) >= last_a):
            last_a = int(av)
        elif last_a is not None:
            rows[i]["assists"] = last_a

    prev_h_idx: int | None = None
    for i in range(n):
        hv = rows[i].get("heading_deg")
        if isinstance(hv, (int, float)):
            if prev_h_idx is not None and i > prev_h_idx + 1:
                if rows[i].get("segment_id") == rows[prev_h_idx].get("segment_id"):
                    dt_h = float(rows[i]["t"]) - float(rows[prev_h_idx]["t"])
                    if 0.0 < dt_h <= 4.0:
                        ha = float(rows[prev_h_idx]["heading_deg"])
                        hb = float(hv)
                        diff = ((hb - ha + 540.0) % 360.0) - 180.0
                        t0 = float(rows[prev_h_idx]["t"])
                        for k in range(prev_h_idx + 1, i):
                            u = (float(rows[k]["t"]) - t0) / dt_h
                            rows[k]["heading_deg"] = round((ha + diff * u + 360.0) % 360.0, 1)
            prev_h_idx = i
    return rows


def normalize_replay_payload(data: dict[str, Any]) -> dict[str, Any]:
    """补齐外部或 LiveAPI .replay.json 缺省的派生摘要与地图元数据 保证前后端契约一致"""
    out = dict(data)
    samples = out.get("samples") if isinstance(out.get("samples"), list) else []
    if samples:
        samples = _stabilize_continuous_telemetry(samples)
        out["samples"] = samples
    segments = out.get("segments") if isinstance(out.get("segments"), list) else []
    fights = out.get("fights") if isinstance(out.get("fights"), list) else []
    events = out.get("events") if isinstance(out.get("events"), list) else []
    anchors = out.get("fullmap_anchors") if isinstance(out.get("fullmap_anchors"), list) else []

    if events:
        norm_ev: list[dict[str, Any]] = []
        for e in events:
            if not isinstance(e, dict):
                continue
            row = dict(e)
            if not row.get("type") and row.get("kind"):
                row["type"] = str(row["kind"])
            norm_ev.append(row)
        events = norm_ev
        out["events"] = norm_ev

    if not out.get("duration"):
        t_cands = [float(s.get("t") or 0.0) for s in samples if isinstance(s, dict)]
        t_cands.extend(float(seg.get("t_end") or 0.0) for seg in segments if isinstance(seg, dict))
        t_cands.extend(float(e.get("t") or 0.0) for e in events if isinstance(e, dict))
        out["duration"] = round(max(t_cands, default=0.0), 3)

    has_xy = any(
        isinstance(s, dict) and isinstance(s.get("minimap_xy"), (list, tuple)) and len(s["minimap_xy"]) == 2
        for s in samples
    )
    has_vo = any(
        isinstance(s, dict) and s.get("vo_cum_x_px") is not None and s.get("vo_cum_y_px") is not None
        for s in samples
    )
    has_anchors = bool(anchors)

    summary = dict(out.get("summary") or {}) if isinstance(out.get("summary"), dict) else {}
    if samples:
        last_dmg = next((s["damage"] for s in reversed(samples) if isinstance(s, dict) and s.get("damage") is not None), None)
        last_kills = next((s["kills"] for s in reversed(samples) if isinstance(s, dict) and s.get("kills") is not None), None)
        last_assists = next((s["assists"] for s in reversed(samples) if isinstance(s, dict) and s.get("assists") is not None), None)
        summary.setdefault("final_damage", last_dmg)
        summary.setdefault("final_kills", last_kills)
        summary.setdefault("final_assists", last_assists)
    summary.setdefault("fights_count", len(fights))
    summary.setdefault("max_fight_damage", max((int(f.get("total_damage") or 0) for f in fights if isinstance(f, dict)), default=0))
    summary.setdefault("peak_dps_3s", round(max((float(f.get("peak_dps_3s") or 0.0) for f in fights if isinstance(f, dict)), default=0.0), 2))
    fight_dmgs = [int(f.get("total_damage") or 0) for f in fights if isinstance(f, dict)]
    summary["avg_fight_damage"] = int(round(sum(fight_dmgs) / len(fight_dmgs))) if fight_dmgs else None
    taken_list = [int(f.get("damage_taken")) for f in fights if isinstance(f, dict) and isinstance(f.get("damage_taken"), (int, float)) and f.get("damage_taken") >= 0]
    if taken_list and sum(taken_list) > 0:
        tot_taken = sum(taken_list)
        dealt_with_taken = sum(
            int(f.get("total_damage") or 0)
            for f in fights
            if isinstance(f, dict) and isinstance(f.get("damage_taken"), (int, float)) and f.get("damage_taken") >= 0
        )
        summary["total_damage_taken"] = tot_taken
        summary["overall_trade_ratio"] = round(dealt_with_taken / tot_taken, 2)
    else:
        summary.setdefault("total_damage_taken", None)
        summary.setdefault("overall_trade_ratio", None)
    audio_events = out.get("audio_events") if isinstance(out.get("audio_events"), list) else []
    summary["enemy_shield_cracks"] = sum(
        1 for ae in audio_events if isinstance(ae, dict) and ae.get("type") == "shield_crack"
    )
    vitals = out.get("vitals_summary") if isinstance(out.get("vitals_summary"), dict) else None
    sb_list = vitals.get("self_shield_breaks") if (vitals and isinstance(vitals.get("self_shield_breaks"), list)) else []
    summary["self_shield_breaks"] = len(sb_list) if vitals is not None else None
    knocks_ev = [e for e in events if isinstance(e, dict) and e.get("type") == "knock"]
    summary["knocks_count"] = len(knocks_ev)
    prod_fights = 0
    for f in fights:
        if not isinstance(f, dict):
            continue
        t0, t1 = float(f.get("t_start") or 0.0), float(f.get("t_last") or 0.0)
        has_kill = int(f.get("kills_gained") or 0) > 0
        has_knock = any(t0 - 2.0 <= float(e.get("t", -99)) <= t1 + 3.0 for e in knocks_ev)
        if has_kill or has_knock:
            prod_fights += 1
    summary["productive_fights"] = prod_fights
    summary["segments_count"] = len(segments)
    summary["has_trajectory"] = bool(has_xy or has_vo or has_anchors)
    summary["trajectory_mode"] = "world_xy" if has_xy else ("vo_relative" if has_vo else ("anchors_only" if has_anchors else "none"))
    out["summary"] = summary

    map_slug, map_label = resolve_map_info(out)
    if map_slug and not out.get("map_slug"):
        out["map_slug"] = map_slug
    elif out.get("map_slug") and not map_label:
        _, map_label = resolve_map_info({"match": {"map": out["map_slug"]}})
    if map_label and not out.get("map_label"):
        out["map_label"] = map_label
    span_m = out.get("map_span_meters")
    if not isinstance(span_m, (int, float)) or span_m <= 0:
        calib_entry = load_map_calibration(out.get("map_slug")) if out.get("map_slug") else None
        if isinstance(calib_entry, dict) and isinstance(calib_entry.get("span_meters"), (int, float)):
            span_m = round(float(calib_entry["span_meters"]), 2)
            out["map_span_meters"] = span_m
        else:
            span_m = None
    if "combat_tags" not in out:
        out["combat_tags"] = _build_combat_tags(fights, events)
    if "vitals_summary" not in out:
        out["vitals_summary"] = None
    if "squad_spread" not in out:
        out["squad_spread"] = None
    if "death_diagnosis" not in out or not isinstance(out.get("death_diagnosis"), list):
        out["death_diagnosis"] = []
    if fights and isinstance(out.get("squad_spread"), dict):
        out["fights"] = _attach_fight_formations(fights, samples, out["squad_spread"])
        fights = out["fights"]
    if "ring_decisions" not in out or not isinstance(out.get("ring_decisions"), list):
        out["ring_decisions"] = _build_ring_decisions(samples, anchors, fights, float(span_m) if span_m else None)
    if not isinstance(out.get("pressure"), dict):
        out["pressure"] = replay_pressure.solve_pressure_analytics(
            samples=samples,
            fights=fights,
            events=events,
            audio_events=audio_events,
            squad_spread=out.get("squad_spread"),
            ring_decisions=out.get("ring_decisions") or (),
            map_span_meters=float(span_m) if span_m else None,
            duration=out.get("duration"),
        )
    if fights and isinstance(out.get("pressure"), dict):
        out["fights"] = replay_pressure.attach_pressure_to_fights(fights, out["pressure"])
    return out


def dev_fixtures_dir() -> Path | None:
    raw = (os.environ.get("EVO_REPLAY_FIXTURES_DIR") or "").strip().strip('"')
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def list_dev_fixtures() -> list[dict[str, Any]]:
    root = dev_fixtures_dir()
    if root is None:
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(root.glob(f"*{REPLAY_SUFFIX}")):
        if not p.is_file():
            continue
        data = load_replay_file(p)
        if data is None:
            continue
        s = data.get("summary") or {}
        out.append(
            {
                "name": p.name,
                "stem": p.name[: -len(REPLAY_SUFFIX)],
                "map_label": data.get("map_label") or "未知地图",
                "duration": data.get("duration") or 0,
                "segments_count": s.get("segments_count") or 0,
                "fights_count": s.get("fights_count") or 0,
                "final_damage": s.get("final_damage"),
                "final_kills": s.get("final_kills"),
            }
        )
    return out


def load_dev_fixture(name: str) -> dict[str, Any] | None:
    root = dev_fixtures_dir()
    if root is None or not isinstance(name, str):
        return None
    clean = name.strip()
    if not clean or not clean.endswith(REPLAY_SUFFIX) or "/" in clean or "\\" in clean or ".." in clean:
        return None
    target = (root / clean).resolve()
    if target.parent != root.resolve():
        return None
    return load_replay_file(target)


def find_map_backdrop(map_slug: str, base_dir: Path | None = None) -> Path | None:
    if not isinstance(map_slug, str) or not map_slug or not all(c.isalnum() or c == "_" for c in map_slug):
        return None
    maps_dir = (Path(base_dir) if base_dir is not None else DATA_DIR) / "maps"
    if not maps_dir.is_dir():
        return None
    root = maps_dir.resolve()
    for ext in (".webp", ".png", ".jpg"):
        cand = (maps_dir / f"{map_slug}{ext}").resolve()
        if cand.parent == root and cand.is_file():
            return cand
    return None


def list_available_map_backdrops(base_dir: Path | None = None) -> dict[str, Path]:
    """扫描 DATA_DIR/maps/ 返回所有已安装的主图底图（供跨 6 图盲认）。"""
    out: dict[str, Path] = {}
    for slug in MAIN_MAP_SLUGS:
        p = find_map_backdrop(slug, base_dir=base_dir)
        if p is not None:
            out[slug] = p
    return out


def list_map_variants(base_slug: str, base_dir: Path | None = None) -> dict[str, Path]:
    """返回某主图及其本地已安装的季节/夜间变体底图集合（如 worlds_edge + worlds_edge__holiday）。"""
    clean_base = base_slug.split("__", 1)[0] if "__" in base_slug else base_slug
    maps_dir = (Path(base_dir) if base_dir is not None else DATA_DIR) / "maps"
    out: dict[str, Path] = {}
    p_base = find_map_backdrop(clean_base, base_dir=base_dir)
    if p_base is not None:
        out[clean_base] = p_base
    if not maps_dir.is_dir():
        return out
    prefix = f"{clean_base}__"
    for p in sorted(maps_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".webp", ".png", ".jpg"):
            continue
        stem = p.stem
        if stem.startswith(prefix) and all(c.isalnum() or c == "_" for c in stem):
            out.setdefault(stem, p)
    return out


def replays_root(base_dir: Path | None = None) -> Path:
    return (Path(base_dir) if base_dir is not None else DATA_DIR) / REPLAYS_DIR_NAME


def by_match_dir(base_dir: Path | None = None) -> Path:
    return replays_root(base_dir) / BY_MATCH_DIR_NAME


def link_replay_to_match(
    match_id: int,
    replay_path: Path | str,
    *,
    base_dir: Path | None = None,
    summary: dict[str, Any] | None = None,
    match_meta: dict[str, Any] | None = None,
) -> Path | None:
    """零数据库 Schema 改动：在 DATA_DIR/replays/by_match/<match_id>.json 写入已封存复盘轻量指针。"""
    try:
        mid = int(match_id)
    except (TypeError, ValueError):
        return None
    if mid <= 0:
        return None
    rp = Path(replay_path)
    if not rp.name.endswith(REPLAY_SUFFIX):
        return None
    root = replays_root(base_dir).resolve()
    try:
        rel_name = rp.resolve().relative_to(root).as_posix()
    except ValueError:
        rel_name = rp.name
    if "/" in rel_name or "\\" in rel_name or ".." in rel_name:
        return None
    idx_path = by_match_dir(base_dir) / f"{mid}.json"
    return atomic_write_json(
        idx_path,
        {
            "schema_version": SCHEMA_VERSION,
            "sealed": True,
            "match_id": mid,
            "file": rel_name,
            "linked_at": datetime.now().isoformat(timespec="seconds"),
            "match": match_meta or {},
            "summary": summary or {},
        },
    )


def load_replay_by_match_id(match_id: int, *, base_dir: Path | None = None) -> dict[str, Any] | None:
    """按战绩 match_id 读取对应的已封存赛后全景复盘（无录像对局也能直达）。"""
    try:
        mid = int(match_id)
    except (TypeError, ValueError):
        return None
    if mid <= 0:
        return None
    root = replays_root(base_dir)
    idx_path = by_match_dir(base_dir) / f"{mid}.json"
    if not idx_path.is_file():
        return None
    try:
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rel = idx.get("file") if isinstance(idx, dict) else None
    if not isinstance(rel, str) or not rel or "/" in rel or "\\" in rel or ".." in rel:
        return None
    target = (root / rel).resolve()
    if target.parent != root.resolve():
        return None
    return load_replay_file(target)


def match_replay_links(match_ids: Sequence[int] | Any, *, base_dir: Path | None = None) -> dict[int, bool]:
    """批量检查一批战绩 ID 是否已有已封存复盘索引（零 DB 改动）。"""
    idx_dir = by_match_dir(base_dir)
    if not idx_dir.is_dir():
        return {}
    wanted: set[int] = set()
    for item in match_ids or ():
        try:
            v = int(item["match_id"] if isinstance(item, dict) else item)
            if v > 0:
                wanted.add(v)
        except (TypeError, ValueError, KeyError):
            continue
    if not wanted:
        return {}
    root = replays_root(base_dir)
    out: dict[int, bool] = {}
    for mid in wanted:
        p = idx_dir / f"{mid}.json"
        if not p.is_file():
            continue
        try:
            idx = json.loads(p.read_text(encoding="utf-8"))
            rel = idx.get("file") if isinstance(idx, dict) else None
            if isinstance(rel, str) and rel and "/" not in rel and "\\" not in rel and ".." not in rel:
                if (root / rel).is_file():
                    out[mid] = True
        except (OSError, ValueError):
            continue
    return out


def replay_path_for_video(video_path: str | Path) -> Path:
    p = Path(video_path)
    return p.with_name(p.stem + REPLAY_SUFFIX)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    """先写 .part 再原子替换 杜绝面板读到半成品。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    part.write_text(data, encoding="utf-8")
    os.replace(part, path)
    return path


def load_replay_file(path: str | Path) -> dict[str, Any] | None:
    """仅读取明确已封存 sealed=True 的有效复盘文件 忽略 .part 临时文件。"""
    p = Path(path)
    if p.name.endswith(".part") or not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("sealed") is not True:
        return None
    if data.get("schema_version") != SCHEMA_VERSION:
        return None
    return normalize_replay_payload(data)


def load_latest_replay(base_dir: Path | None = None) -> dict[str, Any] | None:
    root = replays_root(base_dir)
    index_path = root / LATEST_INDEX_NAME
    if not index_path.is_file():
        return None
    try:
        idx = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rel = idx.get("file") if isinstance(idx, dict) else None
    if not isinstance(rel, str) or not rel or "/" in rel or "\\" in rel or ".." in rel:
        return None
    return load_replay_file(root / rel)


def prune_old_replays(root: Path, keep: int = MAX_REPLAY_FILES) -> None:
    if not root.is_dir():
        return
    files = sorted(
        (p for p in root.glob(f"*{REPLAY_SUFFIX}") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for stale in files[keep:]:
        try:
            stale.unlink()
        except OSError:
            pass


def extract_hud_field_crops(hud: hud_mod.Hud, snip: hud_mod.Snip) -> dict[str, np.ndarray]:
    """优先走 585x120 6 图标梯度锚点裁剪（与 EVO-CRNN 分布一致） 缺失配置时回退 Hud 锚点。"""
    cropper = get_canonical_hud_cropper()
    if cropper is not None and snip is not None and snip.img.size and not getattr(snip, "custom", False):
        return cropper.crop_strip(snip.img)

    top = hud.cfg["top_right"]
    crops: dict[str, np.ndarray] = {}

    for name, spec in top["fields"].items():
        if name == "rp_delta" and getattr(snip, "custom", False):
            continue
        piece = snip.region(spec["roi"]).crop(spec["roi"], upscale=1, gray=False)
        if piece.size:
            crops[name] = piece

    if hud._icon_outline is not None:
        d = top["damage"]
        cell = d["cell"]
        d_snip = snip.region(cell)
        score, x, _ = hud_mod._best_match_region(d_snip.gray(cell), hud._icon_outline)
        if score >= d["min_similarity"]:
            left = cell[0] + x + d["template_box"][2] + 1
            right = cell[0] + cell[2]
            if right - left >= hud_mod.MIN_DIGIT_WIDTH:
                piece = d_snip.crop([left, cell[1], right - left, cell[3]], upscale=1, gray=False)
                if piece.size:
                    crops["damage"] = piece

    row = top["kp_row"]
    icons = hud._kp_icons(snip, row)
    if "kills" in icons or "assists" in icons:
        y, h = row["digits"]
        area_right = row["area"][0] + row["area"][2]
        r_snip = snip.region(row["area"])
        for name in hud_mod.KP_ROW:
            if name not in icons:
                continue
            left = icons[name][1] + 1
            right = min(left + row["digit_width"], area_right)
            later = [icons[k][0] for k in hud_mod.KP_ROW[hud_mod.KP_ROW.index(name) + 1 :] if k in icons]
            if later:
                right = min(right, later[0] - row["gap_before_next"])
            if right - left >= hud_mod.MIN_DIGIT_WIDTH:
                piece = r_snip.crop([left, y, right - left, h], upscale=1, gray=False)
                if piece.size:
                    crops[name] = piece
    return crops


def _crop_region_from_layout(
    frame: np.ndarray,
    region_key: str,
    *,
    game_ratio: float | None = None,
) -> np.ndarray | None:
    spec = _MINIMAP_REGIONS.get(region_key)
    if not spec or frame is None or frame.size == 0:
        return None
    anchor = tuple(spec["anchor"])
    roi = tuple(spec["roi"])
    prev_aspect = layout.game_aspect()
    try:
        if game_ratio is not None:
            layout.set_game_aspect(float(game_ratio))
        mapping = layout.Mapping(frame.shape, _MINIMAP_BASE, anchor)
        x0, y0, x1, y1 = mapping.box(roi)
        sx, sy = float(mapping.sx), float(mapping.sy)
    finally:
        if game_ratio is not None:
            layout.set_game_aspect(prev_aspect)
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, min(fw, x0)), max(0, min(fh, y0))
    x1, y1 = max(x0, min(fw, x1)), max(y0, min(fh, y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    sub = frame[y0:y1, x0:x1].copy()
    if spec.get("unsqueeze_to_base_aspect") and sx > 1e-6 and sy > 1e-6:
        stretch = sx / sy
        if abs(stretch - 1.0) >= 0.05:
            target_w = max(8, int(round(sub.shape[1] / stretch)))
            if target_w != sub.shape[1]:
                interp = cv2.INTER_AREA if target_w < sub.shape[1] else cv2.INTER_LINEAR
                sub = cv2.resize(sub, (target_w, sub.shape[0]), interpolation=interp)
    return sub


def detect_ring_closing(frame: np.ndarray, *, game_ratio: float | None = None) -> bool:
    """对齐 inmatch_cropper.detect_ring_closing_bar：白框贯通边界 OR 左端暖橙跑长双条件。"""
    bar = _crop_region_from_layout(frame, "ring_closing_bar", game_ratio=game_ratio)
    if bar is None or bar.size == 0 or bar.ndim != 3 or bar.shape[0] < 6 or bar.shape[1] < 40:
        return False
    spec = _MINIMAP_REGIONS.get("ring_closing_bar") or {}
    h, w = bar.shape[:2]
    g = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ix0, ix1 = int(w * 0.04), int(w * 0.88)
    top_band = g[: max(2, h // 3), ix0:ix1]
    bot_band = g[h - max(2, h // 3) :, ix0:ix1]
    mid_band = g[max(1, h // 3) : max(2, h - h // 3), ix0:ix1]
    mid_med = np.median(mid_band, axis=0)
    top_edge = float((top_band.max(axis=0) >= mid_med + 18.0).mean())
    bot_edge = float((bot_band.max(axis=0) >= mid_med + 18.0).mean())
    border_ok = min(top_edge, bot_edge) >= float(spec.get("border_continuity_min", 0.68))

    band = bar[max(0, int(h * 0.20)) : max(1, int(h * 0.80)), :]
    b = band[:, :, 0].astype(np.int16)
    g_ch = band[:, :, 1].astype(np.int16)
    r = band[:, :, 2].astype(np.int16)
    warm = (r >= 120) & ((r - b) >= 40) & ((r - g_ch) >= 12)
    col_hit = warm.mean(axis=0) >= 0.30
    left_edge_hit = float(col_hit[: max(1, w // 6)].mean())
    best_run = cur_run = 0
    for hit in col_hit:
        if hit:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0
    warm_ok = (best_run / max(1, w)) >= float(spec.get("warm_run_ratio_min", 0.18)) and left_edge_hit >= 0.60
    return bool(border_ok or warm_ok)


def extract_clock_crop(
    frame: np.ndarray,
    *,
    game_ratio: float | None = None,
    closing: bool | None = None,
) -> tuple[np.ndarray | None, bool]:
    """按 7 画幅实测 minimap_layout.json 裁出缩圈时钟 返回 (crop_bgr, is_closing)。"""
    is_closing = detect_ring_closing(frame, game_ratio=game_ratio) if closing is None else bool(closing)
    key = "ring_clock_close" if is_closing else "ring_clock_wait"
    return _crop_region_from_layout(frame, key, game_ratio=game_ratio), is_closing


def _load_ring_phase_templates() -> tuple[np.ndarray, np.ndarray] | None:
    """加载并归一化 6 套 13x11 纯数字内核模板（仅 1,140 B）。"""
    global _RING_PHASE_CACHE
    if _RING_PHASE_CACHE is not None:
        return _RING_PHASE_CACHE
    if not RING_PHASE_TEMPLATES_PATH.is_file():
        return None
    z = np.load(RING_PHASE_TEMPLATES_PATH, allow_pickle=False)
    tpl_u8 = z["templates_u8"].astype(np.float32) / 255.0
    rounds = z["rounds"].astype(np.int32)
    zm = tpl_u8 - tpl_u8.mean(axis=(1, 2), keepdims=True)
    flat = zm.reshape(len(rounds), -1)
    norms = np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-6)
    _RING_PHASE_CACHE = (flat / norms, rounds)
    return _RING_PHASE_CACHE


def read_ring_phase_badge_crop(
    badge_img: np.ndarray,
    *,
    min_ring_ncc: float = 0.48,
    min_digit_ncc: float = 0.72,
    min_margin: float = 0.035,
) -> tuple[int | None, float]:
    """同步自 inmatch_cropper：先白环圆心对齐再 13x11 内核 6 模板匹配，识别圈号 1..6（~0.09 ms）。"""
    if badge_img is None or badge_img.size == 0 or badge_img.shape[0] < 12 or badge_img.shape[1] < 12:
        return None, 0.0
    loaded = _load_ring_phase_templates()
    if loaded is None:
        return None, 0.0
    tpl_flat, rounds = loaded

    g = cv2.cvtColor(badge_img, cv2.COLOR_BGR2GRAY) if badge_img.ndim == 3 else badge_img
    if g.shape != (32, 32):
        interp = cv2.INTER_AREA if g.shape[0] > 32 else cv2.INTER_LINEAR
        g32 = cv2.resize(g, (32, 32), interpolation=interp)
    else:
        g32 = g

    gf = g32.astype(np.float32)
    if float(gf.std()) < 12.0:
        return None, 0.0

    gpad = cv2.copyMakeBorder(gf, 2, 4, 2, 2, cv2.BORDER_REPLICATE)
    res = cv2.matchTemplate(gpad, _RING_BADGE_TPL, cv2.TM_CCOEFF_NORMED)
    _, mv, _, ml = cv2.minMaxLoc(res)
    if not np.isfinite(mv) or float(mv) < min_ring_ncc or ml[0] < 0 or ml[1] < 0:
        return None, 0.0

    patch = gpad[ml[1] : ml[1] + 25, ml[0] : ml[0] + 25]
    r_val = float(patch[_RING_BADGE_RING_MASK].mean())
    m_val = float(patch[_RING_BADGE_MOAT_MASK].mean())
    c_vals = patch[_RING_BADGE_CORE_MASK]
    c_span = float(c_vals.max() - c_vals.min())
    if r_val < 135.0 or (r_val - m_val) < 60.0 or c_span < 55.0:
        return None, 0.0

    cx = int(ml[0]) + 10
    cy = int(ml[1]) + 10
    if not (6 <= cx <= 25 and 6 <= cy <= 26):
        return None, 0.0

    dpad = cv2.copyMakeBorder(gf, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    y0, x0 = cy + 2, cx + 3
    patches = np.stack(
        [dpad[y0 + dy : y0 + 13 + dy, x0 + dx : x0 + 11 + dx].reshape(-1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
        axis=0,
    )
    patches -= patches.mean(axis=1, keepdims=True)
    p_norms = np.linalg.norm(patches, axis=1, keepdims=True)
    if float(p_norms.max()) < 1e-3:
        return None, 0.0
    sim = (patches / np.maximum(p_norms, 1e-6)) @ tpl_flat.T
    scores = sim.max(axis=0)
    order = np.argsort(scores)[::-1]
    best_i = int(order[0])
    best_s = float(scores[best_i])
    margin = best_s - float(scores[int(order[1])])
    if best_s >= min_digit_ncc and margin >= min_margin:
        return int(rounds[best_i]), round(best_s, 4)
    return None, round(best_s, 4)


def read_ring_phase_badge(
    frame: np.ndarray,
    *,
    game_ratio: float | None = None,
    ring_closing: bool | None = None,
) -> tuple[int | None, float]:
    """在缩圈等待期读取圈号 1..6；缩圈态（ring_closing=True）0ms 短路。"""
    if ring_closing is True or frame is None or frame.size == 0:
        return None, 0.0
    if ring_closing is None and detect_ring_closing(frame, game_ratio=game_ratio):
        return None, 0.0
    badge = _crop_region_from_layout(frame, "ring_phase_badge", game_ratio=game_ratio)
    if badge is None or badge.size == 0:
        return None, 0.0
    return read_ring_phase_badge_crop(badge)


def extract_compass_heading_crop(frame: np.ndarray, *, game_ratio: float | None = None) -> np.ndarray | None:
    """裁出顶部指南针中心方位角数字格 附内带前景跨度门控过滤无指南针/过曝帧。"""
    sub = _crop_region_from_layout(frame, "compass_heading", game_ratio=game_ratio)
    if sub is None or sub.size == 0:
        return None
    spec = _MINIMAP_REGIONS.get("compass_heading") or {}
    min_span = float(spec.get("min_fg_inner_span", 20.0))
    h, w = sub.shape[:2]
    inner = sub[max(1, h // 6) : max(2, h - h // 6), max(1, w // 8) : max(2, w - w // 8)]
    if inner.size:
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY) if inner.ndim == 3 else inner
        span = float(np.percentile(gray, 98) - np.percentile(gray, 2))
        if span < min_span:
            return None
    return sub


def extract_minimap_96_gray(frame: np.ndarray, *, game_ratio: float | None = None) -> np.ndarray | None:
    """裁出小地图并反拉伸为 96x96 uint8 灰度图（9 KB/帧，与 BGR 里程计逐比特一致）。"""
    sub = _crop_region_from_layout(frame, "minimap", game_ratio=game_ratio)
    if sub is None or sub.size == 0:
        return None
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
    if gray.shape != (96, 96):
        gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    return gray.astype(np.uint8, copy=False)


def extract_minimap_96_bgr(frame: np.ndarray, *, game_ratio: float | None = None) -> np.ndarray | None:
    """裁出小地图并反拉伸为 96x96x3 uint8 彩色关键帧（27 KB/帧，供 map_register 旋转小地图高精度配准）。"""
    sub = _crop_region_from_layout(frame, "minimap", game_ratio=game_ratio)
    if sub is None or sub.size == 0:
        return None
    bgr = cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR) if sub.ndim == 2 else sub[:, :, :3]
    if bgr.shape[:2] != (96, 96):
        bgr = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    return bgr.astype(np.uint8, copy=False)


def set_fullmap_detector(fn: Callable[..., bool] | None) -> None:
    """热插拔覆盖 M 键大地图判定函数（供外部 map_register 或单测注入）。"""
    global _FULLMAP_DETECTOR_OVERRIDE
    _FULLMAP_DETECTOR_OVERRIDE = fn


def set_map_register_module(mod: Any) -> None:
    """热插拔覆盖全局配准模块（传 False 恢复自动发现 map_register）。"""
    global _MAP_REGISTER_OVERRIDE
    _MAP_REGISTER_OVERRIDE = mod


def try_load_map_register() -> Any:
    """按需发现并缓存纯 NumPy/OpenCV map_register 模块（未就绪时返回 None）。"""
    global _MAP_REGISTER_CACHE
    if _MAP_REGISTER_OVERRIDE is not False:
        return _MAP_REGISTER_OVERRIDE
    if _MAP_REGISTER_CACHE is not False:
        return _MAP_REGISTER_CACHE
    try:
        _MAP_REGISTER_CACHE = importlib.import_module("map_register")
    except ImportError:
        _MAP_REGISTER_CACHE = None
    return _MAP_REGISTER_CACHE


def try_load_micro_hud() -> Any:
    """按需发现并缓存纯 NumPy/OpenCV inmatch_micro_hud 模块（血甲 1D / 队友阵型 / 3 秒死因速诊）。"""
    global _MICRO_HUD_CACHE
    if _MICRO_HUD_CACHE is not False:
        return _MICRO_HUD_CACHE
    try:
        _MICRO_HUD_CACHE = importlib.import_module("inmatch_micro_hud")
    except ImportError:
        _MICRO_HUD_CACHE = None
    return _MICRO_HUD_CACHE


def is_minimap_steady(prev_gray_96: np.ndarray | None, curr_gray_96: np.ndarray | None) -> bool:
    """平稳帧差门控（~0.008ms）：用于 [6.5s, 10s] 窗口择优捕获非甩枪 BGR 关键帧。"""
    mod = try_load_map_register()
    fn = getattr(mod, "is_minimap_steady_96", None) if mod is not None else None
    if callable(fn):
        ok, _ = fn(prev_gray_96, curr_gray_96)
        return bool(ok)
    return True


def has_minimap_frame(
    frame: np.ndarray,
    *,
    game_ratio: float | None = None,
    min_tb: float | None = None,
    min_right: float | None = None,
) -> bool:
    """对齐 inmatch_cropper.has_minimap_frame：校验小地图上下亮边与右边框（~0.1ms），区分正常对局与跳伞/大地图。"""
    spec = _MINIMAP_REGIONS.get("minimap") or {}
    if not spec or frame is None or frame.size == 0:
        return False
    gate = spec.get("border_gate") or {}
    tb_thr = float(gate.get("min_top_bottom_continuity", 0.42) if min_tb is None else min_tb)
    rt_thr = float(gate.get("min_right_tick_continuity", 0.25) if min_right is None else min_right)

    prev_aspect = layout.game_aspect()
    try:
        if game_ratio is not None:
            layout.set_game_aspect(float(game_ratio))
        mapping = layout.Mapping(frame.shape, _MINIMAP_BASE, tuple(spec["anchor"]))
        x0, y0, x1, y1 = mapping.box(tuple(spec["roi"]))
    finally:
        if game_ratio is not None:
            layout.set_game_aspect(prev_aspect)

    h, w = frame.shape[:2]
    if x1 - x0 < 60 or y1 - y0 < 60 or y0 < 5 or y1 >= h - 5 or x0 < 5 or x1 >= w - 5:
        return False
    patch = frame[y0 - 5 : y1 + 6, x0 - 5 : x1 + 6]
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
    return bool(min(t_row, b_row) >= tb_thr and r_col >= rt_thr)


def is_fullmap_open(
    frame_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: Any = "auto",
    game_ratio: float | None = None,
) -> bool:
    """轻量判定 M 键全屏大地图（<0.2ms）：联合“左上小地图消失 + 底部深黑按键栏 + 顶部无背包标签栏”。"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return False
    if _FULLMAP_DETECTOR_OVERRIDE is not None:
        return bool(_FULLMAP_DETECTOR_OVERRIDE(frame_bgr, aspect=aspect, bars=bars))
    mod = try_load_map_register()
    if mod is not None and callable(getattr(mod, "is_fullmap_open", None)):
        return bool(mod.is_fullmap_open(frame_bgr, aspect=aspect, bars=bars))

    eff_ratio = game_ratio
    if eff_ratio is None and isinstance(aspect, (int, float)):
        eff_ratio = float(aspect)
    if has_minimap_frame(frame_bgr, game_ratio=eff_ratio):
        return False

    h, w = frame_bgr.shape[:2]
    if h < 160 or w < 160:
        return False
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr

    # 条件 2：底部 y in [0.935*H, H] 纯黑按键提示栏
    bot_y0 = max(0, min(h - 4, int(round(h * 0.935))))
    bot_band = gray[bot_y0:h, int(w * 0.10) : int(w * 0.90)]
    if bot_band.size == 0:
        return False
    if float(np.median(bot_band)) > 38.0 or float(np.percentile(bot_band, 85)) > 75.0:
        return False

    # 居中地图方框 y in [0, 0.935*H], 宽 0.935*H 必须有真实地形纹理（排除纯黑过场）
    side = max(16, min(w, bot_y0))
    sq_x0 = max(0, (w - side) // 2)
    sq_x1 = min(w, sq_x0 + side)
    center_sq = gray[int(bot_y0 * 0.10) : int(bot_y0 * 0.90), sq_x0 + int(side * 0.10) : sq_x1 - int(side * 0.10)]
    if center_sq.size == 0 or float(np.std(center_sq)) < 12.0:
        return False

    # 条件 3：排除 Tab 背包（顶部物品栏标签条高对比亮块，或宽屏左右黑边外存在装备面板）
    top_strip = gray[int(h * 0.015) : int(h * 0.080), int(w * 0.28) : int(w * 0.72)]
    if top_strip.size > 0:
        bright_ratio = float((top_strip >= 165).mean())
        if bright_ratio >= 0.12 and float(np.percentile(top_strip, 90) - np.percentile(top_strip, 20)) >= 95.0:
            return False

    if sq_x0 >= 24 and (w - sq_x1) >= 24:
        left_wing = gray[int(h * 0.18) : int(h * 0.84), 4 : sq_x0 - 4]
        right_wing = gray[int(h * 0.18) : int(h * 0.84), sq_x1 + 4 : w - 4]
        if left_wing.size > 0 and right_wing.size > 0:
            if float(np.percentile(left_wing, 75)) > 65.0 or float(np.percentile(right_wing, 75)) > 65.0:
                return False
    return True


def extract_fullmap_512_jpeg(
    frame_bgr: np.ndarray,
    *,
    quality: int = FULLMAP_JPEG_QUALITY,
    game_ratio: float | None = None,
    bars: Any = "auto",
) -> bytes | None:
    """按契约裁出居中地图方框（y in [0, 0.935*H], 宽 0.935*H）-> 512x512 BGR 内存 JPEG Q88（约 25-35 KB）。"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return None
    mod = try_load_map_register()
    crop_fn = getattr(mod, "crop_fullmap_512", None) if mod is not None else None
    if callable(crop_fn):
        resized = crop_fn(frame_bgr, aspect=game_ratio, bars=bars, out_size=FULLMAP_SIZE)
        if resized is None or resized.size == 0:
            return None
        if resized.ndim == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
    else:
        h, w = frame_bgr.shape[:2]
        map_h = max(16, min(h, int(round(h * 0.935))))
        side = min(w, map_h)
        x0 = max(0, (w - side) // 2)
        crop = frame_bgr[0:map_h, x0 : x0 + side]
        if crop.size == 0:
            return None
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        interp = cv2.INTER_AREA if (crop.shape[0] > FULLMAP_SIZE or crop.shape[1] > FULLMAP_SIZE) else cv2.INTER_LINEAR
        resized = cv2.resize(crop, (FULLMAP_SIZE, FULLMAP_SIZE), interpolation=interp)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


def load_map_calibration(map_slug: str | None = None, base_dir: Path | None = None) -> dict[str, Any] | None:
    """读取统一地图标定表 map_calibration.json（优先级：EVO_MAP_CALIBRATION_PATH -> DATA_DIR/maps -> config）。"""
    cands: list[Path] = []
    env_p = (os.environ.get("EVO_MAP_CALIBRATION_PATH") or "").strip().strip('"')
    if env_p:
        cands.append(Path(env_p))
    cands.append((Path(base_dir) if base_dir is not None else DATA_DIR) / "maps" / "map_calibration.json")
    cands.append(CONFIG_DIR / "crnn_hud" / "map_calibration.json")

    raw_data: dict[str, Any] | None = None
    for p in cands:
        if p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw_data = loaded
                    break
            except (OSError, ValueError):
                continue
    if raw_data is None:
        return None
    if map_slug is None:
        return raw_data
    mod = try_load_map_register()
    res_fn = getattr(mod, "resolve_map_calib", None) if mod is not None else None
    if callable(res_fn):
        entry = res_fn(raw_data, map_slug)
        return dict(entry) if isinstance(entry, dict) and entry else None
    maps_tbl = raw_data.get("maps")
    if isinstance(maps_tbl, dict):
        entry = maps_tbl.get(map_slug)
        if isinstance(entry, dict):
            return dict(entry)
        base_slug = map_slug.split("__", 1)[0]
        entry2 = maps_tbl.get(base_slug)
        return dict(entry2) if isinstance(entry2, dict) else None
    return None


def _obj_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _serialize_anchor(anchor: Any) -> dict[str, Any] | None:
    to_dict = getattr(anchor, "to_replay_dict", None)
    if callable(to_dict):
        res = to_dict()
        if isinstance(res, dict):
            return res
    t = _obj_field(anchor, "t")
    if t is None:
        t = _obj_field(anchor, "t_sec")
    if t is None:
        return None
    xy = _obj_field(anchor, "player_xy")
    if xy is None:
        xy = _obj_field(anchor, "xy")
    safe_zone = _obj_field(anchor, "safe_zone")
    if safe_zone is not None and not isinstance(safe_zone, dict):
        safe_zone = {
            "cx": float(_obj_field(safe_zone, "cx")),
            "cy": float(_obj_field(safe_zone, "cy")),
            "r": float(_obj_field(safe_zone, "r")),
        }
    out: dict[str, Any] = {
        "t": round(float(t), 3),
        "segment_id": int(_obj_field(anchor, "segment_id", 0) or 0),
        "player_xy": [round(float(xy[0]), 5), round(float(xy[1]), 5)] if xy is not None and len(xy) >= 2 else None,
        "safe_zone": safe_zone,  # 未观测到毒圈边缘时诚实保留 None
    }
    teammates = _obj_field(anchor, "teammates_xy")
    if isinstance(teammates, (list, tuple)) and teammates:
        out["teammates_xy"] = [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in teammates if p is not None and len(p) >= 2]
    zoomed = _obj_field(anchor, "zoomed")
    if zoomed is not None:
        out["zoomed"] = bool(zoomed)
    conf = _obj_field(anchor, "conf")
    if conf is not None:
        out["conf"] = round(float(conf), 4)
    return out


def _find_nearby_minimap_for_fullmap(
    t_fm: float,
    seg_id: int,
    frames_96: Sequence[np.ndarray | bytes],
    vo_steps: Sequence[minimap_vo.VoStep],
    *,
    skydive_mask: Sequence[bool] | None = None,
    headings_deg: Sequence[float | None] | None = None,
    max_dt: float = 6.0,
) -> tuple[np.ndarray | bytes | None, float | None]:
    """为 M 帧查找同段 ±6s 内最邻近的有效 96x96 小地图帧与朝向，供自中心核验根除队友误认。"""
    n = min(len(frames_96), len(vo_steps))
    best_dt = max_dt + 1e-6
    best_idx: int | None = None
    for i in range(n):
        if int(vo_steps[i].segment_id) != int(seg_id):
            continue
        if skydive_mask is not None and i < len(skydive_mask) and skydive_mask[i]:
            continue
        if frames_96[i] is None:
            continue
        dt = abs(float(vo_steps[i].t) - float(t_fm))
        if dt <= best_dt:
            best_dt = dt
            best_idx = i
    if best_idx is None:
        return None, None
    hdg = None
    if headings_deg is not None and best_idx < len(headings_deg) and headings_deg[best_idx] is not None:
        hdg = float(headings_deg[best_idx])
    elif vo_steps[best_idx].heading_deg is not None:
        hdg = float(vo_steps[best_idx].heading_deg)
    return frames_96[best_idx], hdg


def _classify_true_skydive_mask(
    vo_steps: Sequence[minimap_vo.VoStep],
    raw_mask: Sequence[bool] | None,
    *,
    min_mid_skydive_sec: float = 6.0,
) -> list[bool] | None:
    """区分真正的跳伞阶段与局内短时小地图遮挡（开背包/舔盒/按M/闪白）。

    仅保留：
    1) 每个存活段段首首次落地前的连续无小地图帧（真正开局/复活跳伞）；
    2) 落地后持续 >= min_mid_skydive_sec 的连续无小地图段（跳塔起飞/末段过场）。
    落地后 0.5–5.9 秒的短时遮挡不再标为 skydive，交由后续 GPS 隧道估算平滑衔接。
    """
    if raw_mask is None or len(raw_mask) != len(vo_steps):
        return list(raw_mask) if raw_mask is not None else None
    n = len(vo_steps)
    out = [False] * n
    i = 0
    while i < n:
        seg = int(vo_steps[i].segment_id)
        seg_start = i
        while i < n and int(vo_steps[i].segment_id) == seg:
            i += 1
        seg_end = i
        first_visible = next((k for k in range(seg_start, seg_end) if not raw_mask[k]), None)
        if first_visible is None:
            for k in range(seg_start, seg_end):
                out[k] = True
            continue
        # 段首落地前：真正跳伞
        for k in range(seg_start, first_visible):
            out[k] = True
        # 落地之后 仅中途起飞且后续重新落地才标为跳伞 末尾掉线或报错过场留作 lost
        k = first_visible
        while k < seg_end:
            if not raw_mask[k]:
                k += 1
                continue
            r_start = k
            while k < seg_end and raw_mask[k]:
                k += 1
            r_end = k
            if r_end >= seg_end:
                continue
            t0 = float(vo_steps[r_start - 1].t) if r_start > seg_start else float(vo_steps[r_start].t)
            t1 = float(vo_steps[r_end].t)
            if (t1 - t0) >= min_mid_skydive_sec:
                for m in range(r_start, r_end):
                    out[m] = True
    return out


def _bridge_gps_tunnel_estimates(
    track_points: list[dict[str, Any]],
    *,
    max_gap_sec: float = 15.0,
    max_speed_norm_per_sec: float = 0.018,
    stationary_occlusion_max_dist: float = 0.016,
    stationary_occlusion_max_sec: float = 25.0,
) -> list[dict[str, Any]]:
    """同存活段短断档估算 并纠偏落地后站桩开背包或舔盒被误标跳伞的片段"""
    n = len(track_points)
    if n < 3:
        return track_points
    i = 0
    while i < n:
        seg = int(track_points[i].get("segment_id", 0))
        seg_start = i
        while i < n and int(track_points[i].get("segment_id", 0)) == seg:
            i += 1
        seg_end = i
        valid_idxs = [
            k
            for k in range(seg_start, seg_end)
            if isinstance(track_points[k].get("minimap_xy"), (list, tuple))
            and len(track_points[k]["minimap_xy"]) == 2
            and track_points[k].get("minimap_state") not in ("lost", "skydive")
        ]
        for a, b in zip(valid_idxs, valid_idxs[1:]):
            if b <= a + 1:
                continue
            ta = float(track_points[a]["t"])
            tb = float(track_points[b]["t"])
            dt = tb - ta
            if dt <= 0.0:
                continue
            xa, ya = float(track_points[a]["minimap_xy"][0]), float(track_points[a]["minimap_xy"][1])
            xb, yb = float(track_points[b]["minimap_xy"][0]), float(track_points[b]["minimap_xy"][1])
            dist = math.hypot(xb - xa, yb - ya)
            has_skydive = any(track_points[k].get("minimap_state") == "skydive" for k in range(a + 1, b))
            if has_skydive:
                # 落地后中途无小地图且前后几乎原地未动 判定为开背包或舔盒遮挡 否则保留真实跳塔跳伞
                if dt > stationary_occlusion_max_sec or dist > stationary_occlusion_max_dist:
                    continue
            else:
                if dt > max_gap_sec or dist / max(dt, 0.25) > max_speed_norm_per_sec:
                    continue
            for k in range(a + 1, b):
                tk = float(track_points[k]["t"])
                u = max(0.0, min(1.0, (tk - ta) / dt))
                track_points[k]["minimap_xy"] = [round(xa + (xb - xa) * u, 5), round(ya + (yb - ya) * u, 5)]
                track_points[k]["minimap_state"] = "estimated"
                track_points[k]["minimap_conf"] = 0.25
    return track_points


def register_sealed_trajectory(
    *,
    frames_96: Sequence[np.ndarray | bytes],
    vo_steps: Sequence[minimap_vo.VoStep],
    fullmap_frames: Sequence[dict[str, Any]] = (),
    skydive_mask: Sequence[bool] | None = None,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    ring_t_secs: Sequence[float] | None = None,
    ring_clock_secs: Sequence[int | None] | None = None,
    ring_closings: Sequence[bool] | None = None,
    ring_phases: Sequence[int | None] | None = None,
    map_slug: str | None = None,
    base_dir: Path | None = None,
    out_meta: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """热插拔桥接 code/map_register.py：跨 6 图盲认与变体择优 + M 锚点硬种子 + 小地图配准 + 零 M 键安全区重建。"""
    mod = try_load_map_register()
    if mod is None:
        return [], []

    # 绝不把 None 强转为 False：未显式提供时直接继承 VO 自动判别的旋转模式
    eff_rotate: bool | None = minimap_rotate
    if eff_rotate is None:
        eff_rotate = next((st.minimap_rotate for st in vo_steps if getattr(st, "minimap_rotate", None) is not None), None)

    # P1-1：缺失 map_slug 时跨 6 图自动盲认；已有主图（含中文图名）先规范化为英文 slug 再择优变体底图
    eff_slug = map_slug
    if eff_slug and "__" not in str(eff_slug):
        norm_s, _ = resolve_map_info({"match": {"map": str(eff_slug)}})
        if norm_s:
            eff_slug = norm_s
    id_fn = getattr(mod, "identify_map_from_minimap", None)
    raw_calib_all: dict[str, Any] | None = None
    if callable(id_fn) and frames_96 and vo_steps:
        load_all_fn = getattr(mod, "load_map_calibration", None)
        if callable(load_all_fn):
            try:
                raw_calib_all = load_all_fn()
            except Exception:
                raw_calib_all = None
        if not eff_slug:
            cands = list_available_map_backdrops(base_dir=base_dir)
            if len(cands) >= 1:
                best_s, best_sc = id_fn(
                    frames_96,
                    vo_steps,
                    cands,
                    raw_calib_all,
                    headings_deg=headings_deg,
                    minimap_rotate=eff_rotate,
                )
                if best_s:
                    eff_slug = str(best_s)
                    if out_meta is not None:
                        out_meta["map_id_score"] = float(best_sc)
        if eff_slug:
            var_cands = list_map_variants(eff_slug, base_dir=base_dir)
            if len(var_cands) >= 2:
                best_v, best_vsc = id_fn(
                    frames_96,
                    vo_steps,
                    var_cands,
                    raw_calib_all,
                    headings_deg=headings_deg,
                    minimap_rotate=eff_rotate,
                    is_variant_check=True,
                )
                if best_v:
                    eff_slug = str(best_v)
                    if out_meta is not None:
                        out_meta["variant_id_score"] = float(best_vsc)

    if not eff_slug:
        return [], []
    map_calib = load_map_calibration(eff_slug, base_dir=base_dir)
    atlas_path = find_map_backdrop(eff_slug, base_dir=base_dir)
    if atlas_path is None and "__" in eff_slug:
        atlas_path = find_map_backdrop(eff_slug.split("__", 1)[0], base_dir=base_dir)
    if map_calib is None or atlas_path is None:
        return [], []

    pyr_cls = getattr(mod, "MapAtlasPyramid", None)
    if pyr_cls is not None and callable(getattr(pyr_cls, "from_image", None)):
        try:
            atlas_ref: Any = pyr_cls.from_image(atlas_path)
        except Exception:
            return [], []
    else:
        try:
            raw_a = Path(atlas_path).read_bytes()
        except OSError:
            raw_a = b""
        atlas_ref = cv2.imdecode(np.frombuffer(raw_a, dtype=np.uint8), cv2.IMREAD_COLOR) if raw_a else None
        if atlas_ref is None or atlas_ref.size == 0:
            return [], []

    if out_meta is not None:
        out_meta["resolved_map_slug"] = eff_slug
        out_meta["atlas_ref"] = atlas_ref
        out_meta["map_calib"] = map_calib

    # 先按可用缩圈时钟与圈号划分安全区轮次窗口，仅纳入 ring_closing 非空的真实局内观测帧（绝不把 None 伪造成等待态 False）
    ring_windows: list[Any] = []
    infer_win_fn = getattr(mod, "infer_ring_windows_from_clock", None)
    if (
        callable(infer_win_fn)
        and ring_t_secs is not None
        and ring_clock_secs is not None
        and ring_closings is not None
        and len(ring_t_secs) >= 2
    ):
        obs_t: list[float] = []
        obs_clk: list[int | None] = []
        obs_cls: list[bool] = []
        obs_ph: list[int | None] = []
        n_r = min(len(ring_t_secs), len(ring_clock_secs), len(ring_closings))
        for ri in range(n_r):
            rc_val = ring_closings[ri]
            if rc_val is None:
                continue
            obs_t.append(float(ring_t_secs[ri]))
            obs_clk.append(ring_clock_secs[ri])
            obs_cls.append(bool(rc_val))
            obs_ph.append(ring_phases[ri] if (ring_phases is not None and ri < len(ring_phases)) else None)
        if len(obs_t) >= 2:
            ring_windows = list(
                infer_win_fn(
                    obs_t,
                    obs_clk,
                    obs_cls,
                    ring_phases=obs_ph,
                )
                or []
            )

    def _round_for_t(t_val: float) -> int | None:
        for rw in ring_windows:
            if float(rw.t_start) <= t_val <= float(rw.t_end):
                return int(rw.round_idx)
        return None

    raw_anchors: list[Any] = []
    serialized_anchors: list[dict[str, Any]] = []
    extract_fn = getattr(mod, "extract_fullmap_anchor", None)
    if callable(extract_fn):
        try:
            ext_params = inspect.signature(extract_fn).parameters
        except (TypeError, ValueError):
            ext_params = {}
        for fm in fullmap_frames:
            img_data = fm.get("jpeg") if isinstance(fm, dict) else None
            if not img_data:
                continue
            t_fm = float(fm["t"])
            seg_fm = int(fm.get("segment_id", 0))
            ext_kwargs: dict[str, Any] = {}
            if "nearby_minimap_96" in ext_params:
                nb_mm, nb_hdg = _find_nearby_minimap_for_fullmap(
                    t_fm,
                    seg_fm,
                    frames_96,
                    vo_steps,
                    skydive_mask=skydive_mask,
                    headings_deg=headings_deg,
                    max_dt=6.0,
                )
                if nb_mm is not None:
                    ext_kwargs["nearby_minimap_96"] = nb_mm
                if "nearby_heading_deg" in ext_params and nb_hdg is not None:
                    ext_kwargs["nearby_heading_deg"] = nb_hdg
            if "minimap_rotate" in ext_params and eff_rotate is not None:
                ext_kwargs["minimap_rotate"] = bool(eff_rotate)
            if "ring_phase" in ext_params:
                rp_fm = _round_for_t(t_fm)
                # 若落在轮次切换边界 ±8s 内（新圈已切出而 wait_streak 尚未满 6 帧），交由 extract_fullmap_anchor 凭实测半径自动吸附精确圈号
                near_boundary = any(abs(t_fm - float(rw.t_end)) <= 8.0 for rw in ring_windows)
                if rp_fm is not None and not near_boundary:
                    ext_kwargs["ring_phase"] = rp_fm
            anc = extract_fn(img_data, t_fm, seg_fm, atlas_ref, map_calib, **ext_kwargs)
            if anc is not None:
                raw_anchors.append(anc)
                s_anc = _serialize_anchor(anc)
                if s_anc is not None:
                    if isinstance(s_anc.get("safe_zone"), dict):
                        if "ring_phase" in ext_kwargs:
                            s_anc["safe_zone"].setdefault("round", int(ext_kwargs["ring_phase"]))
                        else:
                            radii_fn = getattr(mod, "get_known_ring_radii_norm", None)
                            if callable(radii_fn) and s_anc["safe_zone"].get("r") is not None:
                                r_obs = float(s_anc["safe_zone"]["r"])
                                known_r = radii_fn(map_calib)
                                if known_r:
                                    best_rk, best_rv = min(known_r.items(), key=lambda kv: abs(kv[1] - r_obs))
                                    if abs(best_rv - r_obs) / max(best_rv, 1e-6) <= 0.12:
                                        s_anc["safe_zone"].setdefault("round", int(best_rk))
                    serialized_anchors.append(s_anc)

    # 始终将已有 M 锚点作为 seed_anchors 传入小地图配准，防止开局按两次 M 后半场长达十余分钟失锁
    mosaic_fn = getattr(mod, "register_vo_mosaic_to_map", None)
    mosaic_anchors: list[Any] = []
    all_anchors: list[Any] = list(raw_anchors)
    if frames_96 and vo_steps and callable(mosaic_fn):
        mosaic_kwargs: dict[str, Any] = {"max_anchors": 16}
        try:
            params = inspect.signature(mosaic_fn).parameters
            if "headings_deg" in params and headings_deg is not None:
                mosaic_kwargs["headings_deg"] = headings_deg
            if "minimap_rotate" in params:
                mosaic_kwargs["minimap_rotate"] = eff_rotate
            if "seed_anchors" in params and raw_anchors:
                mosaic_kwargs["seed_anchors"] = raw_anchors
        except (TypeError, ValueError):
            pass
        mosaic_anchors = list(mosaic_fn(frames_96, vo_steps, atlas_ref, map_calib, **mosaic_kwargs) or [])
        all_anchors.extend(mosaic_anchors)

    fuse_fn = getattr(mod, "fuse_vo_and_anchors", None)
    track_points: list[dict[str, Any]] = []
    eff_skydive_mask = _classify_true_skydive_mask(vo_steps, skydive_mask)
    if vo_steps and callable(fuse_fn):
        fused = list(fuse_fn(vo_steps, all_anchors, map_calib, skydive_mask=eff_skydive_mask) or [])

        # 零 M 键确定性安全区重建：仅在存在验证通过的视觉证据时补齐无 M 键轮次，绝不覆盖已有 M 真圈
        recon_fn = getattr(mod, "reconstruct_safe_zones_from_minimap", None)
        attach_fn = getattr(mod, "attach_safe_zones_to_track", None)
        if (
            fused
            and ring_windows
            and frames_96
            and callable(recon_fn)
            and hasattr(fused[0], "minimap_xy")
        ):
            fm_objs = [a for a in raw_anchors if hasattr(a, "viewport_norm")]
            ma_objs = [a for a in mosaic_anchors if hasattr(a, "sz4k")]
            reconstructed = list(
                recon_fn(
                    frames_96,
                    fused,
                    vo_steps,
                    atlas_ref,
                    map_calib,
                    ring_windows=ring_windows,
                    anchors=ma_objs,
                    fullmap_anchors=fm_objs,
                    headings_deg=headings_deg,
                    minimap_rotate=eff_rotate,
                )
                or []
            )
            if reconstructed:
                if callable(attach_fn):
                    fused = list(attach_fn(fused, reconstructed, overwrite_existing=False) or fused)
                for sz in reconstructed:
                    # 若本轮尚无 M 键安全区锚点，将重建真圈写入 fullmap_anchors（player_xy=None 防画伪 M 菱形）
                    has_existing = any(
                        a.get("safe_zone") is not None
                        and float(sz.t_start) <= float(a.get("t", -1.0)) <= float(sz.t_end)
                        for a in serialized_anchors
                    )
                    if not has_existing:
                        seg_match = next(
                            (int(st.segment_id) for st in vo_steps if float(sz.t_start) <= float(st.t) <= float(sz.t_end)),
                            int(vo_steps[0].segment_id),
                        )
                        serialized_anchors.append(
                            {
                                "t": round(float(sz.t_start), 3),
                                "segment_id": seg_match,
                                "player_xy": None,
                                "safe_zone": sz.to_safe_zone_dict(),
                                "source": str(sz.source),
                            }
                        )
                serialized_anchors.sort(key=lambda a: float(a.get("t") or 0.0))

        if out_meta is not None:
            out_meta["fused_objs"] = fused
            out_meta["anchors_objs"] = [a for a in mosaic_anchors if hasattr(a, "sz4k")]

        for idx, pt in enumerate(fused):
            xy = _obj_field(pt, "minimap_xy")
            if xy is None:
                xy = _obj_field(pt, "xy")
            st = _obj_field(pt, "minimap_state") or _obj_field(pt, "state") or ("locked" if xy is not None else "lost")
            t_val = _obj_field(pt, "t")
            if t_val is None and idx < len(vo_steps):
                t_val = vo_steps[idx].t
            seg_val = _obj_field(pt, "segment_id")
            if seg_val is None and idx < len(vo_steps):
                seg_val = vo_steps[idx].segment_id
            conf_val = _obj_field(pt, "minimap_conf")
            if conf_val is None:
                conf_val = _obj_field(pt, "conf")
            t_num = float(t_val or 0.0)
            track_points.append(
                {
                    "t": t_num,
                    "segment_id": int(seg_val or 0),
                    "minimap_xy": [round(float(xy[0]), 5), round(float(xy[1]), 5)] if xy is not None and len(xy) >= 2 and st not in ("lost", "skydive") else None,
                    "minimap_conf": round(float(conf_val), 4) if conf_val is not None else None,
                    "minimap_state": str(st),
                    "safe_zone": _obj_field(pt, "safe_zone"),
                    "ring_phase": _round_for_t(t_num),
                }
            )
        _bridge_gps_tunnel_estimates(track_points)
    return track_points, serialized_anchors


def synthesize_micro_hud_analytics(
    *,
    vitals_ticks: Sequence[Any] = (),
    blobs_per_frame: Sequence[Sequence[Any]] = (),
    fights: Sequence[dict[str, Any]] = (),
    fused_objs: Sequence[Any] = (),
    vo_steps: Sequence[minimap_vo.VoStep] = (),
    anchors_objs: Sequence[Any] = (),
    atlas_ref: Any = None,
    map_calib: dict[str, Any] | None = None,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    events: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """赛后汇总 M7-2 血甲换血、M7-3 队友阵型距离与 M7-4 三秒客观死因速诊标签（零猜测，无观测返回 None/[]）。"""
    mh = try_load_micro_hud()
    if mh is None:
        return {"vitals_summary": None, "squad_spread": None, "death_diagnosis": [], "fight_vitals_by_id": {}}

    vitals_summary: dict[str, Any] | None = None
    fight_vitals_objs: list[Any] = []
    fight_vitals_by_id: dict[int, dict[str, Any]] = {}
    valid_vitals = [t for t in vitals_ticks if getattr(t, "valid", False)]
    if valid_vitals:
        solved_v, break_times, fv_list = mh.solve_vitals_timeline(vitals_ticks, fights)
        fight_vitals_objs = list(fv_list)
        hps = [s.self_hp for s in solved_v if s.self_hp is not None]
        shields = [s.self_shield for s in solved_v if s.self_shield is not None]
        for fv in fv_list:
            row = {
                "fight_id": int(fv.fight_id),
                "entry_hp": fv.entry_hp,
                "entry_shield": fv.entry_shield,
                "damage_taken": int(fv.damage_taken),
                "trade_ratio": fv.trade_ratio,
                "self_shield_breaks": int(fv.self_shield_breaks),
            }
            fight_vitals_by_id[int(fv.fight_id)] = row
        vitals_summary = {
            "samples_count": len(vitals_ticks),
            "valid_count": len(valid_vitals),
            "min_hp": min(hps) if hps else None,
            "max_shield": max(shields) if shields else None,
            "self_shield_breaks": [round(float(x), 2) for x in break_times],
            "fight_vitals": list(fight_vitals_by_id.values()),
        }

    spread_objs: list[Any] = []
    squad_spread: dict[str, Any] | None = None
    if blobs_per_frame and fused_objs and vo_steps and hasattr(fused_objs[0], "minimap_xy"):
        try:
            spread_objs = list(
                mh.solve_teammate_spread_timeline(
                    blobs_per_frame,
                    fused_objs,
                    vo_steps,
                    map_calib,
                    vitals_ticks=vitals_ticks if valid_vitals else None,
                    anchors=anchors_objs or None,
                    map_atlas_bgr=atlas_ref,
                    headings_deg=headings_deg,
                    minimap_rotate=minimap_rotate,
                )
                or []
            )
        except Exception:
            spread_objs = []
        if spread_objs:
            near_ds = [float(p.nearest_mate_m) for p in spread_objs if p.nearest_mate_m is not None]
            oor_n = sum(1 for p in spread_objs if p.out_of_range_count > 0 and p.tracked_mates == 0)
            pts_compact = [
                {
                    "t": round(float(p.t), 2),
                    "segment_id": int(p.segment_id),
                    "nearest_mate_m": p.nearest_mate_m,
                    "max_mate_m": p.max_mate_m,
                    "tracked_mates": int(p.tracked_mates),
                    "out_of_range_count": int(p.out_of_range_count),
                    "mates_xy": [[round(float(x), 5), round(float(y), 5)] for x, y in p.mates_xy],
                }
                for p in spread_objs
                if p.tracked_mates > 0 or p.out_of_range_count > 0
            ]
            if near_ds or oor_n > 0:
                squad_spread = {
                    "tracked_frames": len(near_ds),
                    "median_nearest_m": round(float(np.median(near_ds)), 1) if near_ds else None,
                    "p90_nearest_m": round(float(np.percentile(near_ds, 90)), 1) if near_ds else None,
                    "out_of_range_frames": int(oor_n),
                    "points": pts_compact,
                }

    # 确定倒地/成盒时间点供 3 秒死因速诊胶囊精准锚定跳转时刻
    death_t: float | None = None
    for ev in reversed(events or ()):
        if isinstance(ev, dict) and ev.get("type") in ("dead", "eliminated", "knocked") and isinstance(ev.get("t"), (int, float)):
            death_t = float(ev["t"])
            break
    if death_t is None and fights:
        death_t = float(fights[-1].get("t_last", 0.0))
    elif death_t is None and fused_objs:
        last_t_f = _obj_field(fused_objs[-1], "t")
        if isinstance(last_t_f, (int, float)):
            death_t = float(last_t_f)

    diag_objs = mh.build_death_diagnosis_tags(
        fights=fights,
        fight_vitals=fight_vitals_objs or None,
        spread_points=spread_objs or None,
        track_points=fused_objs if (fused_objs and hasattr(fused_objs[0], "minimap_xy")) else None,
        map_calib=map_calib,
        death_t=death_t,
    )
    jump_fight_t = float(fights[-1].get("t_start", death_t or 0.0)) if fights else float(death_t or 0.0)
    death_diagnosis: list[dict[str, Any]] = []
    for tag in diag_objs:
        d = tag.to_dict()
        d["t"] = round(jump_fight_t if tag.kind in ("final_trade", "low_entry_shield") else float(death_t or 0.0), 2)
        if fights and tag.kind in ("final_trade", "low_entry_shield"):
            d["fight_id"] = int(fights[-1].get("fight_id", 0))
        death_diagnosis.append(d)

    return {
        "vitals_summary": vitals_summary,
        "squad_spread": squad_spread,
        "death_diagnosis": death_diagnosis,
        "fight_vitals_by_id": fight_vitals_by_id,
    }


def _filter_ring_clocks(
    raw_points: list[tuple[float, int | None, bool | None]],
    *,
    max_closing_sec: int = 299,
) -> list[tuple[int | None, str | None, bool | None]]:
    """三层护栏过滤缩圈倒计时：拦截 S.CC 别名（mm>=5 与 -35~-90s/s 陡降）并按 -1 s/s 一致性校验。"""
    n = len(raw_points)
    out: list[tuple[int | None, str | None, bool | None]] = [(None, None, None)] * n
    parsed: list[int | None] = []
    for _, sec, closing in raw_points:
        if sec is not None and closing and sec > max_closing_sec:
            parsed.append(None)
        else:
            parsed.append(sec)

    valid_idx = [i for i, sec in enumerate(parsed) if sec is not None]
    if not valid_idx:
        return out

    # 护栏二 缩圈态连续 -35~-90 s/s 陡降且无 -1 s/s 邻点支持判定为 S.CC 别名并剔除
    minus1_ok: set[int] = set()
    for pos, i in enumerate(valid_idx):
        t_i, _, _ = raw_points[i]
        sec_i = parsed[i]
        assert sec_i is not None
        for dpos in (-3, -2, -1, 1, 2, 3):
            nb = pos + dpos
            if 0 <= nb < len(valid_idx):
                j = valid_idx[nb]
                t_j, _, _ = raw_points[j]
                sec_j = parsed[j]
                assert sec_j is not None
                dt = t_j - t_i
                if 0.15 <= abs(dt) <= 10.0 and abs(sec_j - (sec_i - dt)) <= 3.5:
                    minus1_ok.add(i)
                    break

    alias_drop: set[int] = set()
    for pos in range(1, len(valid_idx)):
        i1, i2 = valid_idx[pos - 1], valid_idx[pos]
        if raw_points[i1][2] and raw_points[i2][2]:
            dt = raw_points[i2][0] - raw_points[i1][0]
            s1, s2 = parsed[i1], parsed[i2]
            if s1 is not None and s2 is not None and 0.15 <= dt <= 6.0:
                slope = (float(s2) - float(s1)) / dt
                if -90.0 <= slope <= -35.0:
                    if i1 not in minus1_ok:
                        alias_drop.add(i1)
                    if i2 not in minus1_ok:
                        alias_drop.add(i2)

    for i in valid_idx:
        if i in alias_drop:
            continue
        sec_i = parsed[i]
        if sec_i is None:
            continue
        if i in minus1_ok or len(valid_idx) == 1:
            closing_i = raw_points[i][2]
            mm, ss = divmod(sec_i, 60)
            fmt = f"{mm}:{ss:02d}" if closing_i else f"{mm:02d}:{ss:02d}"
            out[i] = (sec_i, fmt, closing_i)
    return out


def _primary_weapon_for_window(
    t_start: float,
    t_last: float,
    weapon_holds: list[dict[str, Any]] | None,
) -> str | None:
    if not weapon_holds:
        return None
    totals: dict[str, float] = {}
    for item in weapon_holds:
        weapon = item.get("weapon")
        if not weapon:
            continue
        s0 = float(item.get("start_s", item.get("start", 0.0)))
        s1 = float(item.get("end_s", item.get("end", s0)))
        overlap = min(t_last + 1.0, s1) - max(t_start - 1.0, s0)
        if overlap > 0:
            totals[weapon] = totals.get(weapon, 0.0) + overlap
    if not totals:
        return None
    return max(totals.items(), key=lambda kv: kv[1])[0]


def _build_combat_tags(
    fights: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    tags: list[dict[str, Any]] = []
    for f in fights:
        t0, t1 = float(f["t_start"]), float(f["t_last"])
        dur = max(0.0, t1 - t0)
        dmg = int(f["total_damage"])
        knocks = sum(1 for e in events if e.get("type") == "knock" and t0 - 2.0 <= float(e.get("t", -99)) <= t1 + 3.0)
        kills = int(f.get("kills_gained") or 0)
        if dmg >= 350 and kills == 0 and knocks == 0:
            tags.append({"kind": "chip_damage", "label": "高消耗未击倒", "t": t0, "fight_id": f["fight_id"], "detail": f"造成 {dmg} 伤害但无击倒/击杀"})
        elif (dmg >= 180 and dur <= 8.0) or (dmg >= 220 and (kills > 0 or knocks > 0)):
            parts = [f"打出 {dmg} 伤害"]
            if kills > 0:
                parts.append(f"击杀 +{kills}")
            elif knocks > 0:
                parts.append(f"击倒 +{knocks}")
            tags.append({"kind": "high_burst", "label": "高爆发交火", "t": t0, "fight_id": f["fight_id"], "detail": " · ".join(parts)})
    return tags


def build_replay_payload(
    *,
    raw_ticks: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    events: list[dict[str, Any]] | None = None,
    weapon_holds: list[dict[str, Any]] | None = None,
    fullmap_anchors: list[dict[str, Any]] | None = None,
    audio_events: list[dict[str, Any]] | None = None,
    match_meta: dict[str, Any] | None = None,
    game_priors: dict[str, Any] | None = None,
    model_meta: dict[str, Any] | None = None,
    ended_at: str | None = None,
    source: str = "live_sealed",
    vitals_summary: dict[str, Any] | None = None,
    squad_spread: dict[str, Any] | None = None,
    death_diagnosis: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """将原始离散解码帧统一过单调棘轮、交火分段、缩圈滤波并封装成 v3.1 .replay.json。"""
    tracker = DamageStreamTracker()
    segmenter = FightSegmenter()
    clock_raw = [(float(r["t"]), r.get("ring_clock_sec"), r.get("ring_closing")) for r in raw_ticks]
    clock_filtered = _filter_ring_clocks(clock_raw)

    samples: list[dict[str, Any]] = []
    damage_hit_times: list[float] = []
    has_damage_obs = False
    last_squads: int | None = None
    last_players: int | None = None
    pending_squads: tuple[int, int] | None = None
    pending_players: tuple[int, int] | None = None
    last_t = 0.0
    last_seg = 0

    for idx, tick in enumerate(raw_ticks):
        t = round(float(tick["t"]), 3)
        seg_id = int(tick.get("segment_id", 0))
        last_t, last_seg = t, seg_id

        sq = tick.get("squads_left")
        if isinstance(sq, int) and 1 <= sq <= 30:
            if last_squads is None:
                last_squads = sq
                pending_squads = None
            elif sq <= last_squads:
                if last_squads - sq <= 4:
                    last_squads = sq
                    pending_squads = None
                elif pending_squads is not None and abs(pending_squads[0] - sq) <= 2:
                    last_squads = sq
                    pending_squads = None
                else:
                    pending_squads = (sq, 1)
        if last_players is not None and last_squads is not None and last_players < last_squads:
            last_players = None
            pending_players = None

        pl = tick.get("players_left")
        if isinstance(pl, int) and 1 <= pl <= 60:
            # BR 物理守卫：剩余人数不可能小于剩余小队数，也不可能超过小队数 × 3
            phys_ok = last_squads is None or (last_squads <= pl <= min(60, last_squads * 3))
            if phys_ok:
                if last_players is None:
                    last_players = pl
                    pending_players = None
                elif pl <= last_players + 3:
                    if last_players - pl <= 8:
                        last_players = pl
                        pending_players = None
                    elif pending_players is not None and abs(pending_players[0] - pl) <= 3:
                        last_players = pl
                        pending_players = None
                    else:
                        pending_players = (pl, 1)

        if tick.get("damage") is not None:
            has_damage_obs = True
        prev_pending = tracker._pending_dmg
        deltas = tracker.update(
            t,
            damage=tick.get("damage"),
            kills=tick.get("kills"),
            assists=tick.get("assists"),
            participation=tick.get("participation"),
        )
        if deltas["delta_damage"] > 0:
            # 若本次增量是由前序 pending 确认触发，真实命中时间取 pending 首现时刻，避免静默期误挂到 30 秒后的确认帧
            hit_t = float(prev_pending[0]) if prev_pending is not None else t
            damage_hit_times.append(hit_t)
        segmenter.ingest(
            t,
            segment_id=seg_id,
            delta_damage=deltas["delta_damage"],
            delta_kills=deltas["delta_kills"],
            delta_assists=deltas["delta_assists"],
        )
        clk_sec, clk_str, clk_closing = clock_filtered[idx]
        sample_row = {
            "t": t,
            "segment_id": seg_id,
            "damage": tracker.damage_committed if (tick.get("damage") is not None or tracker.damage_committed > 0) else None,
            "kills": tracker.kills_committed if (tick.get("kills") is not None or tracker.kills_committed > 0) else None,
            "assists": tracker.assists_committed if (tick.get("assists") is not None or tracker.assists_committed > 0) else None,
            "participation": tracker.participation_committed if (tick.get("participation") is not None or tracker.participation_committed > 0) else None,
            "dps_3s": segmenter.rolling_dps(t, 3.0),
            "squads_left": last_squads,
            "players_left": last_players,
            "ring_phase": tick.get("ring_phase"),
            "ring_clock": clk_str,
            "ring_clock_sec": clk_sec,
            "ring_closing": clk_closing,
            "heading_deg": tick.get("heading_deg"),
            "minimap_xy": tick.get("minimap_xy"),
            "minimap_conf": tick.get("minimap_conf"),
            "minimap_state": tick.get("minimap_state"),
        }
        for vo_key in ("vo_dx_px", "vo_dy_px", "vo_cum_x_px", "vo_cum_y_px", "vo_method"):
            if tick.get(vo_key) is not None:
                sample_row[vo_key] = tick[vo_key]
        samples.append(sample_row)

    tail_pending = tracker._pending_dmg
    flushed = tracker.flush()
    if flushed["delta_damage"] > 0:
        damage_hit_times.append(float(tail_pending[0]) if tail_pending is not None else last_t)
        segmenter.ingest(last_t, segment_id=last_seg, delta_damage=flushed["delta_damage"])
        if samples:
            samples[-1]["damage"] = tracker.damage_committed
            samples[-1]["dps_3s"] = segmenter.rolling_dps(last_t, 3.0)

    # 音画时间窗交叉校验：
    # 1) shield_crack 在 [-0.6s, +0.9s] 内有真实伤害增量则保留并标 verified=True / kind=enemy_shield_crack；
    # 2) ring_alert 在存在缩圈时钟切换窗时要求落在切换点 ±15s 内，过滤误报（无对应视觉轨时原样保留）。
    ring_transition_times: list[float] = []
    prev_closing: bool | None = None
    prev_clk_sec: int | None = None
    for s_row in samples:
        rc_sec = s_row.get("ring_clock_sec")
        rc_cls = s_row.get("ring_closing")
        t_s = float(s_row["t"])
        if rc_cls is not None and prev_closing is not None and bool(rc_cls) != bool(prev_closing):
            ring_transition_times.append(t_s)
        elif rc_sec is not None and prev_clk_sec is not None and (int(rc_sec) - int(prev_clk_sec) > 15 or int(rc_sec) <= 5):
            ring_transition_times.append(t_s)
        if rc_cls is not None:
            prev_closing = bool(rc_cls)
        if rc_sec is not None:
            prev_clk_sec = int(rc_sec)

    validated_audio: list[dict[str, Any]] = []
    for ae in audio_events or []:
        if not isinstance(ae, dict) or ae.get("t") is None:
            continue
        t_ae = float(ae["t"])
        a_type = ae.get("type")
        row = dict(ae)
        if a_type == "shield_crack" and has_damage_obs:
            if not any(-0.6 <= (t_d - t_ae) <= 0.9 for t_d in damage_hit_times):
                continue
            row["verified"] = True
            row.setdefault("kind", "enemy_shield_crack")
        elif a_type == "ring_alert" and ring_transition_times:
            if not any(abs(t_tr - t_ae) <= 15.0 for t_tr in ring_transition_times):
                continue
            row["verified"] = True
        validated_audio.append(row)

    fights: list[dict[str, Any]] = []
    for fw in segmenter.flush():
        item = fw.to_dict()
        w_code = _primary_weapon_for_window(fw.t_start, fw.t_last, weapon_holds)
        item["primary_weapon"] = w_code
        item["primary_weapon_label"] = _WEAPON_LABELS.get(w_code, w_code) if w_code else None
        fights.append(item)

    norm_events: list[dict[str, Any]] = []
    for e in events or []:
        if not isinstance(e, dict) or not isinstance(e.get("t"), (int, float)):
            continue
        row = dict(e)
        if not row.get("type") and row.get("kind"):
            row["type"] = str(row["kind"])
        norm_events.append(row)
    norm_events.sort(key=lambda e: float(e["t"]))
    peak_dps = max((float(f["peak_dps_3s"]) for f in fights), default=0.0)
    max_fight_dmg = max((int(f["total_damage"]) for f in fights), default=0)
    duration = round(max([last_t, *(float(s.get("t_end") or 0.0) for s in segments)], default=0.0), 3)

    return normalize_replay_payload({
        "schema_version": SCHEMA_VERSION,
        "analysis_revision": ANALYSIS_REVISION,
        "sealed": True,
        "source": source,
        "ended_at": ended_at or datetime.now().isoformat(timespec="seconds"),
        "duration": duration,
        "model_meta": model_meta or {},
        "game_priors": game_priors or {},
        "match": match_meta or {},
        "summary": {
            "final_damage": tracker.damage_committed if samples else None,
            "final_kills": tracker.kills_committed if samples else None,
            "final_assists": tracker.assists_committed if samples else None,
            "fights_count": len(fights),
            "max_fight_damage": max_fight_dmg,
            "peak_dps_3s": round(peak_dps, 2),
        },
        "segments": segments,
        "samples": samples,
        "fights": fights,
        "weapon_holds": list(weapon_holds or []),
        "fullmap_anchors": list(fullmap_anchors or []),
        "events": norm_events,
        "audio_events": validated_audio,
        "combat_tags": _build_combat_tags(fights, norm_events),
        "vitals_summary": vitals_summary,
        "squad_spread": squad_spread,
        "death_diagnosis": list(death_diagnosis or []),
    })


def _probe_video_dims(video_path: Path) -> tuple[int, int] | None:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h) if w > 0 and h > 0 else None
    finally:
        cap.release()


def _detect_video_aspect(
    video_path: Path,
    vw: int,
    vh: int,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> float | None:
    """在录像窗中段抽 3 帧试探常见比例（原比例 / 16:10 / 4:3） 选 6 图标锚点命中最多的一档。"""
    cropper = get_canonical_hud_cropper()
    if cropper is None:
        return None
    cap = cv2.VideoCapture(str(video_path))
    samples: list[np.ndarray] = []
    try:
        if not cap.isOpened():
            return None
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        if total_frames <= 10:
            return None
        lo_f = max(0, int(round((start_sec or 0.0) * src_fps)))
        hi_f = min(total_frames - 1, int(round(end_sec * src_fps))) if end_sec is not None else (total_frames - 1)
        if hi_f <= lo_f + 5:
            lo_f, hi_f = 0, total_frames - 1
        span_f = hi_f - lo_f
        for frac in (0.20, 0.35, 0.50, 0.65, 0.80):
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo_f + int(span_f * frac))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                samples.append(frame)
    finally:
        cap.release()
    if not samples:
        return None
    top_cfg = hud_mod.load_config(hud_mod.CONFIG_NAME)
    base = tuple(top_cfg["base_resolution"])
    top_box = top_cfg["top_right"]["box"]
    top_anchor = top_cfg["top_right"].get("anchor")
    prev_aspect = layout.game_aspect()
    best_ratio: float | None = None
    best_score = -1
    try:
        for cand in (None, 16.0 / 10.0, 4.0 / 3.0):
            mm_hits = sum(1 for f in samples if has_minimap_frame(f, game_ratio=cand))
            layout.set_game_aspect(cand)
            m = layout.Mapping((vh, vw), base, top_anchor)
            x0, y0, x1, y1 = m.box(top_box)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(vw, x1), min(vh, y1)
            top_hits = 0
            if x1 - x0 >= 60 and y1 - y0 >= 20:
                top_hits = sum(len(cropper.crop_strip(f[y0:y1, x0:x1])) for f in samples)
            score = mm_hits * 3 + top_hits
            if score > best_score:
                best_score = score
                best_ratio = cand
    finally:
        layout.set_game_aspect(prev_aspect)
    return best_ratio if best_score > 0 else None


def _extract_video_hud_strips(
    video_path: Path,
    *,
    fps: float = 2.0,
    game_ratio: float | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> tuple[list[tuple[float, np.ndarray, np.ndarray | None, bool | None]], tuple[int, int], float | None]:
    """使用 Evo 精简版 ffmpeg 单次按固定 fps 抽右上角条带 严格仅用白名单滤镜，支持按单局时间窗切片。"""
    dims = _probe_video_dims(video_path)
    if dims is None:
        raise RuntimeError(f"无法读取录像分辨率: {video_path}")
    vw, vh = dims
    eff_ratio = game_ratio if game_ratio is not None else _detect_video_aspect(
        video_path, vw, vh, start_sec=start_sec, end_sec=end_sec
    )
    top_cfg = hud_mod.load_config(hud_mod.CONFIG_NAME)
    base = tuple(top_cfg["base_resolution"])
    top_box = top_cfg["top_right"]["box"]
    top_anchor = top_cfg["top_right"].get("anchor")
    prev_aspect = layout.game_aspect()
    try:
        layout.set_game_aspect(eff_ratio)
        top_map = layout.Mapping((vh, vw), base, top_anchor)
        tx0, ty0, tx1, ty1 = top_map.box(top_box)
    finally:
        layout.set_game_aspect(prev_aspect)
    tx0, ty0 = max(0, (tx0 // 2) * 2), max(0, (ty0 // 2) * 2)
    tw = max(16, min(vw - tx0, ((tx1 - tx0 + 1) // 2) * 2))
    th = max(16, min(vh - ty0, ((ty1 - ty0 + 1) // 2) * 2))
    out_w, out_h = 585, 120

    ffmpeg = recorder.find_ffmpeg()
    if ffmpeg:
        vf = f"fps={fps:g}:start_time=0,crop={tw}:{th}:{tx0}:{ty0},scale={out_w}:{out_h}:flags=fast_bilinear"
        cmd = [str(ffmpeg), "-hide_banner", "-loglevel", "error"]
        if start_sec is not None and start_sec > 0:
            cmd.extend(["-ss", f"{float(start_sec):.3f}"])
        cmd.extend(["-i", str(video_path)])
        if end_sec is not None:
            clip_dur = float(end_sec) - float(start_sec or 0.0)
            if clip_dur > 0:
                cmd.extend(["-t", f"{clip_dur:.3f}"])
        cmd.extend(["-an", "-sn", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=creation)
        frame_bytes = out_w * out_h * 3
        frames: list[tuple[float, np.ndarray, np.ndarray | None, bool | None]] = []
        idx = 0
        try:
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                strip = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
                frames.append((idx / float(fps), strip, None, None))
                idx += 1
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait(timeout=15)
        if frames:
            return frames, (vw, vh), eff_ratio

    # 兜底方案 缺 ffmpeg 时用 OpenCV 跳帧读取
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        step = max(1, round(src_fps / max(fps, 0.25)))
        t0_win = float(start_sec or 0.0)
        if t0_win > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, t0_win * 1000.0)
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_abs = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0) if t0_win > 0 else (fidx / float(src_fps))
            if end_sec is not None and t_abs > float(end_sec):
                break
            if fidx % step == 0:
                strip = cv2.resize(frame[ty0 : ty0 + th, tx0 : tx0 + tw], (out_w, out_h), interpolation=cv2.INTER_AREA)
                clk, closing = extract_clock_crop(frame, game_ratio=eff_ratio)
                frames.append((max(0.0, t_abs - t0_win), strip, clk, closing))
            fidx += 1
    finally:
        cap.release()
    return frames, (vw, vh), eff_ratio


def _segments_from_events(events: Sequence[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    """离线录像有 dead/respawned 旁车事件时自动切出复活多段，剔除死亡观战期间跨图假连线。"""
    dur = max(0.0, float(duration))
    segs: list[dict[str, Any]] = []
    seg_id = 0
    cur_start = 0.0
    alive = True
    for ev in sorted(
        (e for e in (events or ()) if isinstance(e, dict) and isinstance(e.get("t"), (int, float))),
        key=lambda e: float(e["t"]),
    ):
        kind = str(ev.get("type") or ev.get("kind") or "")
        t_ev = max(0.0, min(dur, float(ev["t"])))
        if kind == "dead" and alive:
            if t_ev > cur_start:
                segs.append({"segment_id": seg_id, "state": "alive", "t_start": round(cur_start, 3), "t_end": round(t_ev, 3)})
            alive = False
        elif kind == "respawned" and not alive:
            seg_id += 1
            cur_start = t_ev
            alive = True
    if alive and dur >= cur_start:
        segs.append({"segment_id": seg_id, "state": "alive", "t_start": round(cur_start, 3), "t_end": round(dur, 3)})
    return segs or [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": round(dur, 3)}]


def _segment_for_time(t_val: float, segments: Sequence[dict[str, Any]]) -> int | None:
    """按存活段起止时间查 segment_id；落在死亡观战空窗期返回 None。"""
    if not segments:
        return 0
    for seg in segments:
        if float(seg["t_start"]) - 0.5 <= t_val <= float(seg["t_end"]) + 0.5:
            return int(seg["segment_id"])
    return None


def _scan_video_map_channel(
    video_path: Path,
    *,
    fps: float = 1.0,
    game_ratio: float | None = None,
    inferencer: CrnnInferencer | None = None,
    minimap_rotate: bool | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    segments: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """离线录像第二路扫描：抽取 96x96 小地图（平稳窗 BGR）、队友点列表、血甲 1D、缩圈时钟/圈号、指南针与 M 键锚点帧。"""
    cap = cv2.VideoCapture(str(video_path))
    mm_slots: list[dict[str, Any]] = []
    fullmap_frames: list[dict[str, Any]] = []
    vitals_ticks: list[Any] = []
    last_fm_t = -1e9
    last_bgr_t = -1e9
    last_phase_t = -1e9
    last_swatch_t = -1e9
    prev_mm_gray: np.ndarray | None = None
    prev_closing: bool | None = None
    mh = try_load_micro_hud()
    t0_win = float(start_sec or 0.0)
    try:
        if not cap.isOpened():
            return {"mm_slots": [], "vo_steps": [], "skydive_mask": [], "fullmap_frames": [], "blobs_per_frame": [], "vitals_ticks": []}
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        step = max(1, round(src_fps / max(float(fps), 0.25)))
        if t0_win > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, t0_win * 1000.0)
        fidx = 0
        while True:
            if fidx % step != 0:
                if not cap.grab():
                    break
                fidx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            t_abs = (cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0) if t0_win > 0 else (fidx / float(src_fps))
            if end_sec is not None and t_abs > float(end_sec):
                break
            if True:
                t_sec = max(0.0, t_abs - t0_win)
                seg_cur = _segment_for_time(t_sec, segments) if segments else 0
                if seg_cur is None:
                    # 死亡观战空窗期：不采队友小地图与 M 图，避免观战视角污染本人轨迹
                    prev_mm_gray = None
                    fidx += 1
                    continue
                if is_fullmap_open(frame, game_ratio=game_ratio):
                    if (t_sec - last_fm_t) >= FULLMAP_MIN_INTERVAL_SEC - 1e-6:
                        jpg = extract_fullmap_512_jpeg(frame, quality=FULLMAP_JPEG_QUALITY, game_ratio=game_ratio)
                        if jpg:
                            if len(fullmap_frames) >= MAX_FULLMAP_FRAMES:
                                fullmap_frames = fullmap_frames[::2]
                            fullmap_frames.append({"t": round(t_sec, 3), "segment_id": seg_cur, "jpeg": jpg})
                            last_fm_t = t_sec
                else:
                    has_mm = has_minimap_frame(frame, game_ratio=game_ratio)
                    clock_bgr: np.ndarray | None = None
                    ring_closing = False
                    ring_phase: int | None = None
                    mm_blobs: list[Any] = []
                    if has_mm:
                        mm_bgr = extract_minimap_96_bgr(frame, game_ratio=game_ratio)
                        if mm_bgr is not None:
                            if mh is not None:
                                mm_blobs = mh.extract_minimap_teammate_blobs_96(mm_bgr, is_rot=bool(minimap_rotate))
                            mm_gray = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2GRAY)
                            dt_bgr = t_sec - last_bgr_t
                            want_bgr = (dt_bgr >= MINIMAP_BGR_MAX_INTERVAL_SEC - 1e-6) or (
                                dt_bgr >= MINIMAP_BGR_MIN_INTERVAL_SEC - 1e-6 and is_minimap_steady(prev_mm_gray, mm_gray)
                            )
                            mm_frame = mm_bgr if want_bgr else mm_gray
                            if want_bgr:
                                last_bgr_t = t_sec
                            prev_mm_gray = mm_gray
                        else:
                            mm_frame = None
                        clock_bgr, ring_closing = extract_clock_crop(frame, game_ratio=game_ratio)
                        if not ring_closing and (
                            (t_sec - last_phase_t) >= RING_PHASE_SAMPLE_INTERVAL_SEC - 1e-6
                            or prev_closing is True
                        ):
                            rp, _ = read_ring_phase_badge(frame, game_ratio=game_ratio, ring_closing=False)
                            if rp is not None:
                                ring_phase = rp
                                last_phase_t = t_sec
                        prev_closing = ring_closing
                        if mh is not None:
                            want_sw = (t_sec - last_swatch_t) >= VITALS_SWATCH_INTERVAL_SEC - 1e-6
                            vt = mh.extract_squad_vitals_1d(
                                frame,
                                t_sec=t_sec,
                                segment_id=seg_cur,
                                aspect=game_ratio,
                                read_teammates=True,
                                sample_swatches=want_sw,
                            )
                            if vt.valid:
                                vitals_ticks.append(vt)
                                if want_sw and (vt.mate1_hue is not None or vt.mate2_hue is not None):
                                    last_swatch_t = t_sec
                    else:
                        mm_frame = None
                        prev_mm_gray = None
                    cmp_bgr = extract_compass_heading_crop(frame, game_ratio=game_ratio) if has_mm else None
                    mm_slots.append(
                        {
                            "t": round(t_sec, 3),
                            "segment_id": seg_cur,
                            "frame_96": mm_frame,
                            "has_minimap": bool(has_mm and mm_frame is not None),
                            "compass_bgr": cmp_bgr,
                            "clock_bgr": clock_bgr,
                            "ring_closing": ring_closing if has_mm else None,
                            "ring_phase": ring_phase,
                            "blobs": mm_blobs,
                        }
                    )
            fidx += 1
    finally:
        cap.release()

    if not mm_slots:
        return {"mm_slots": [], "vo_steps": [], "skydive_mask": [], "fullmap_frames": fullmap_frames, "blobs_per_frame": [], "vitals_ticks": vitals_ticks}

    valid_idx = [i for i, s in enumerate(mm_slots) if s["has_minimap"] and s["frame_96"] is not None]
    headings_valid: list[float | None] = [None] * len(valid_idx)
    clocks_valid: list[int | None] = [None] * len(valid_idx)
    if inferencer is not None and valid_idx:
        crops_batch: list[np.ndarray] = []
        fields_batch: list[str] = []
        refs_batch: list[tuple[int, str]] = []
        for pos, slot_i in enumerate(valid_idx):
            cb = mm_slots[slot_i].get("compass_bgr")
            if cb is not None and cb.size:
                crops_batch.append(cb)
                fields_batch.append("compass_heading")
                refs_batch.append((pos, "compass_heading"))
            ck = mm_slots[slot_i].get("clock_bgr")
            if ck is not None and ck.size:
                crops_batch.append(ck)
                fields_batch.append("ring_clock")
                refs_batch.append((pos, "ring_clock"))
        for start in range(0, len(crops_batch), 256):
            sub_c = crops_batch[start : start + 256]
            sub_f = fields_batch[start : start + 256]
            decs = inferencer.infer_crops(sub_c, fields=sub_f, width=CRNN_INFER_WIDTH)
            for (pos, fname), dec in zip(refs_batch[start : start + 256], decs):
                if dec.rejected:
                    continue
                if fname == "compass_heading":
                    try:
                        headings_valid[pos] = float(int(dec.text))
                    except ValueError:
                        pass
                elif fname == "ring_clock":
                    clocks_valid[pos] = parse_clock_seconds(dec.text)

    vo_valid = (
        minimap_vo.estimate_trajectory_odometry(
            [mm_slots[i]["frame_96"] for i in valid_idx],
            [mm_slots[i]["t"] for i in valid_idx],
            [mm_slots[i]["segment_id"] for i in valid_idx],
            headings_deg=headings_valid,
            minimap_rotate=minimap_rotate,
        )
        if valid_idx
        else []
    )
    vo_by_slot: dict[int, tuple[minimap_vo.VoStep, float | None, int | None]] = {
        slot_i: (st, hdg, ck) for slot_i, st, hdg, ck in zip(valid_idx, vo_valid, headings_valid, clocks_valid)
    }

    aligned_steps: list[minimap_vo.VoStep] = []
    aligned_frames: list[np.ndarray] = []
    aligned_headings: list[float | None] = []
    aligned_clocks_raw: list[tuple[float, int | None, bool | None]] = []
    aligned_phases: list[int | None] = []
    skydive_mask: list[bool] = []
    zero_frame = np.zeros((minimap_vo.VO_SIZE, minimap_vo.VO_SIZE), dtype=np.uint8)
    last_cum_x, last_cum_y = 0.0, 0.0
    last_seg_id: int | None = None
    for i, slot in enumerate(mm_slots):
        cur_seg = int(slot["segment_id"])
        if last_seg_id != cur_seg:
            last_cum_x, last_cum_y = 0.0, 0.0
            last_seg_id = cur_seg
        if i in vo_by_slot:
            st, hdg, ck = vo_by_slot[i]
            last_cum_x, last_cum_y = float(st.cum_x_px), float(st.cum_y_px)
            aligned_steps.append(st)
            aligned_frames.append(slot["frame_96"])
            aligned_headings.append(hdg if hdg is not None else st.heading_deg)
            aligned_clocks_raw.append((float(slot["t"]), ck, slot.get("ring_closing")))
            aligned_phases.append(slot.get("ring_phase"))
            skydive_mask.append(False)
        else:
            aligned_steps.append(
                minimap_vo.VoStep(
                    t=float(slot["t"]),
                    segment_id=cur_seg,
                    dx_px=None,
                    dy_px=None,
                    cum_x_px=last_cum_x,
                    cum_y_px=last_cum_y,
                    method="skydive",
                    state="skydive",
                    confidence=0.0,
                    inliers=0,
                    psr=0.0,
                    dt=0.0,
                )
            )
            aligned_frames.append(zero_frame)
            aligned_headings.append(None)
            aligned_clocks_raw.append((float(slot["t"]), None, None))
            aligned_phases.append(None)
            skydive_mask.append(True)

    clk_filtered = _filter_ring_clocks(aligned_clocks_raw)
    ring_t_secs = [float(s["t"]) for s in mm_slots]
    ring_clock_secs = [c[0] for c in clk_filtered]
    # 使用 RANSAC 时钟滤波确认后的 ring_closing（未确认闪烁帧保持 None），避免缩圈中途 2 帧条带掉检把 R1 误拆成两轮
    ring_closings = [c[2] for c in clk_filtered]

    return {
        "mm_slots": mm_slots,
        "frames_96": aligned_frames,
        "vo_steps": aligned_steps,
        "headings_deg": aligned_headings,
        "skydive_mask": skydive_mask,
        "fullmap_frames": fullmap_frames,
        "ring_t_secs": ring_t_secs,
        "ring_clock_secs": ring_clock_secs,
        "ring_closings": ring_closings,
        "ring_phases": aligned_phases,
        "blobs_per_frame": [s.get("blobs") or [] for s in mm_slots],
        "vitals_ticks": vitals_ticks,
    }


def analyze_video_to_replay(
    video_path: str | Path,
    *,
    inferencer: CrnnInferencer | None = None,
    fps: float = 2.0,
    game_ratio: float | None = None,
    weapon_holds: list[dict[str, Any]] | None = None,
    write_sidecar: bool = True,
    with_map_track: bool = False,
    map_fps: float = 1.0,
    map_slug: str | None = None,
    base_dir: Path | None = None,
    with_audio_events: bool = False,
    start_sec: float | None = None,
    end_sec: float | None = None,
    minimap_rotate: bool | None = None,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """对已封装完成的整局 MP4 执行赛后离线回扫 生成并原子写入 <video>.replay.json。"""
    def _report(stage: str, label: str, pct: int) -> None:
        if callable(progress_cb):
            try:
                progress_cb(stage, label, int(pct))
            except Exception:
                pass

    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(video)
    engine = inferencer or load_hot_inferencer()
    if engine is None:
        raise RuntimeError("未找到可用的识别模型（请检查模型目录配置）")

    _report("hud", "正在读取录像与识别伤害数据…", 8)
    sidecar_path = video.with_suffix(".json")
    sidecar = {}
    if sidecar_path.is_file():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            sidecar = {}

    strips, (vw, vh), detected_ratio = _extract_video_hud_strips(
        video, fps=fps, game_ratio=game_ratio, start_sec=start_sec, end_sec=end_sec
    )
    _report("hud", "正在识别伤害与交火时段…", 26)
    hud = hud_mod.Hud(engine=None)
    top_box = hud.cfg["top_right"]["box"]
    base = tuple(hud.cfg["base_resolution"])
    fake_shape = (int(base[1]), int(base[0]), 3)

    batch_crops: list[np.ndarray] = []
    batch_fields: list[str] = []
    batch_refs: list[tuple[int, str]] = []
    raw_ticks: list[dict[str, Any]] = []

    for idx, (t_sec, strip, clk, closing_i) in enumerate(strips):
        # 将标准化右上角条带还原成轻量 Snip 复用 Hud 锚点与图标定位
        snip = hud_mod.Snip.__new__(hud_mod.Snip)
        snip.map = layout.Mapping(fake_shape, base, hud.cfg["top_right"].get("anchor"))
        snip.custom = False
        snip.sx = 1.0
        snip.box, snip.base = top_box, base
        snip.x0, snip.y0 = int(top_box[0]), int(top_box[1])
        snip.img = strip
        snip.regions = {}
        snip._thumb = None

        field_crops = extract_hud_field_crops(hud, snip)
        tick_entry: dict[str, Any] = {
            "t": t_sec,
            "segment_id": 0,
            "ring_closing": closing_i,
        }
        raw_ticks.append(tick_entry)
        for fname, crop in field_crops.items():
            batch_crops.append(crop)
            batch_fields.append(fname)
            batch_refs.append((idx, fname))
        if clk is not None and clk.size:
            batch_crops.append(clk)
            batch_fields.append("ring_clock")
            batch_refs.append((idx, "ring_clock"))

    # 分批送入 ConvCTCv2（width=128 防止 4 位缩圈时钟被横向挤压）
    chunk_size = 256
    for start in range(0, len(batch_crops), chunk_size):
        sub_crops = batch_crops[start : start + chunk_size]
        sub_fields = batch_fields[start : start + chunk_size]
        sub_refs = batch_refs[start : start + chunk_size]
        decoded = engine.infer_crops(sub_crops, fields=sub_fields, width=CRNN_INFER_WIDTH)
        for (tick_idx, fname), dec in zip(sub_refs, decoded):
            if dec.rejected:
                continue
            if fname == "ring_clock":
                raw_ticks[tick_idx]["ring_clock_sec"] = parse_clock_seconds(dec.text)
            else:
                try:
                    raw_ticks[tick_idx][fname] = int(dec.text)
                except ValueError:
                    pass

    priors_all: dict[str, Any] = {
        **read_game_priors(),
        "video_resolution": [vw, vh],
        **({"detected_aspect_ratio": round(detected_ratio, 4)} if detected_ratio is not None else {}),
    }
    if start_sec is not None or end_sec is not None:
        priors_all["video_window"] = [start_sec, end_sec]
    match_meta = dict(sidecar.get("match") or {})
    if map_slug and not match_meta.get("map"):
        match_meta["map"] = map_slug
    norm_arg_slug = resolve_map_info({"match": {"map": str(map_slug)}})[0] if map_slug else None
    eff_slug = norm_arg_slug or resolve_map_info({"match": match_meta})[0]
    fullmap_anchors: list[dict[str, Any]] = []

    sidecar_events = sidecar.get("events") or []
    dur_est = float(
        (raw_ticks[-1]["t"] if raw_ticks else 0.0)
        if (start_sec is not None or end_sec is not None)
        else (sidecar.get("duration") or (raw_ticks[-1]["t"] if raw_ticks else 0.0))
    )
    segments = (
        [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": round(dur_est, 3)}]
        if (start_sec is not None or end_sec is not None)
        else _segments_from_events(sidecar_events, dur_est)
    )
    for rt in raw_ticks:
        seg_rt = _segment_for_time(float(rt["t"]), segments)
        if seg_rt is not None:
            rt["segment_id"] = seg_rt

    reg_meta: dict[str, Any] = {}
    scan_out: dict[str, Any] = {}

    if with_map_track:
        _report("map", "正在扫描小地图与重建移动轨迹…", 42)
        # 离线视频默认不强行套用本机 profile.cfg 的旋转设定，交由 minimap_vo 自动判别该录像真实旋转模式
        scan = _scan_video_map_channel(
            video,
            fps=map_fps,
            game_ratio=detected_ratio if detected_ratio is not None else game_ratio,
            inferencer=engine,
            minimap_rotate=minimap_rotate,
            start_sec=start_sec,
            end_sec=end_sec,
            segments=segments if len(segments) > 1 else None,
        )
        _report("map", "正在配准地图位置与安全区…", 72)
        scan_out = scan
        vo_steps: list[minimap_vo.VoStep] = scan["vo_steps"]
        headings_scan: list[float | None] = scan.get("headings_deg") or []
        fullmap_frames = scan.get("fullmap_frames") or []
        ring_t_scan: list[float] = scan.get("ring_t_secs") or []
        ring_clk_scan: list[int | None] = scan.get("ring_clock_secs") or []
        ring_cls_scan: list[bool] = scan.get("ring_closings") or []
        ring_ph_scan: list[int | None] = scan.get("ring_phases") or []
        priors_all["fullmap_frames_buffered"] = len(fullmap_frames)
        inferred_rot = next((st.minimap_rotate for st in vo_steps if st.minimap_rotate is not None), None)
        if inferred_rot is not None:
            priors_all["detected_minimap_rotate"] = bool(inferred_rot)

        fused_pts, fullmap_anchors = register_sealed_trajectory(
            frames_96=scan.get("frames_96") or [],
            vo_steps=vo_steps,
            fullmap_frames=fullmap_frames,
            skydive_mask=scan.get("skydive_mask"),
            headings_deg=headings_scan,
            minimap_rotate=minimap_rotate,
            ring_t_secs=ring_t_scan,
            ring_clock_secs=ring_clk_scan,
            ring_closings=ring_cls_scan,
            ring_phases=ring_ph_scan,
            map_slug=eff_slug,
            base_dir=base_dir,
            out_meta=reg_meta,
        )
        if reg_meta.get("resolved_map_slug"):
            eff_slug = str(reg_meta["resolved_map_slug"])
            match_meta.setdefault("map", eff_slug)
            priors_all["resolved_map_slug"] = eff_slug
        fused_by_t = [(float(p["t"]), p) for p in fused_pts]
        vo_by_t = [
            (
                float(st.t),
                st,
                headings_scan[i] if i < len(headings_scan) else None,
                ring_clk_scan[i] if i < len(ring_clk_scan) else None,
                ring_cls_scan[i] if i < len(ring_cls_scan) else None,
                ring_ph_scan[i] if i < len(ring_ph_scan) else None,
            )
            for i, st in enumerate(vo_steps)
        ]
        for rt in raw_ticks:
            t_rt = float(rt["t"])
            if vo_by_t:
                best_t_s, best_st, best_hdg, best_ck, best_cls, best_ph = min(
                    vo_by_t, key=lambda row: abs(row[0] - t_rt)
                )
                if abs(best_t_s - t_rt) <= 2.5:
                    rt["minimap_state"] = best_st.state
                    rt["minimap_conf"] = best_st.confidence
                    if best_st.state != "skydive":
                        rt["vo_dx_px"] = best_st.dx_px
                        rt["vo_dy_px"] = best_st.dy_px
                        rt["vo_cum_x_px"] = best_st.cum_x_px
                        rt["vo_cum_y_px"] = best_st.cum_y_px
                        rt["vo_method"] = best_st.method
                    if best_hdg is not None and rt.get("heading_deg") is None:
                        rt["heading_deg"] = best_hdg
                    if best_ck is not None and rt.get("ring_clock_sec") is None:
                        rt["ring_clock_sec"] = best_ck
                    if best_cls is not None and rt.get("ring_closing") is None:
                        rt["ring_closing"] = best_cls
                    if best_ph is not None and rt.get("ring_phase") is None:
                        rt["ring_phase"] = best_ph
            if fused_by_t:
                best_t_f, best_fp = min(fused_by_t, key=lambda row: abs(row[0] - t_rt))
                if abs(best_t_f - t_rt) <= 2.5:
                    rt["minimap_xy"] = best_fp["minimap_xy"]
                    rt["minimap_state"] = best_fp["minimap_state"]
                    if best_fp.get("minimap_conf") is not None:
                        rt["minimap_conf"] = best_fp["minimap_conf"]
                    if best_fp.get("ring_phase") is not None and rt.get("ring_phase") is None:
                        rt["ring_phase"] = best_fp["ring_phase"]

    if with_audio_events:
        _report("audio", "正在检测破甲与缩圈音效…", 84)
    audio_events = (
        replay_audio_events.detect_audio_events_from_video(video, base_dir=base_dir)
        if with_audio_events
        else []
    )
    _report("build", "正在汇总复盘数据…", 92)
    payload = build_replay_payload(
        raw_ticks=raw_ticks,
        segments=segments,
        events=sidecar_events,
        weapon_holds=weapon_holds,
        fullmap_anchors=fullmap_anchors,
        audio_events=audio_events,
        match_meta=match_meta,
        game_priors=priors_all,
        model_meta=engine.model_summary(),
        ended_at=sidecar.get("ended"),
        source="offline_video",
    )
    if with_map_track and (scan_out.get("vitals_ticks") or scan_out.get("blobs_per_frame") or reg_meta.get("fused_objs")):
        micro = synthesize_micro_hud_analytics(
            vitals_ticks=scan_out.get("vitals_ticks") or (),
            blobs_per_frame=scan_out.get("blobs_per_frame") or (),
            fights=payload.get("fights") or (),
            fused_objs=reg_meta.get("fused_objs") or (),
            vo_steps=scan_out.get("vo_steps") or (),
            anchors_objs=reg_meta.get("anchors_objs") or (),
            atlas_ref=reg_meta.get("atlas_ref"),
            map_calib=reg_meta.get("map_calib"),
            headings_deg=scan_out.get("headings_deg"),
            minimap_rotate=priors_all.get("detected_minimap_rotate"),
            events=payload.get("events") or (),
        )
        fv_map = micro.get("fight_vitals_by_id") or {}
        for fw in payload.get("fights") or ():
            fv_row = fv_map.get(int(fw.get("fight_id", 0)))
            if fv_row:
                fw["entry_hp"] = fv_row["entry_hp"]
                fw["entry_shield"] = fv_row["entry_shield"]
                fw["damage_taken"] = fv_row["damage_taken"]
                fw["trade_ratio"] = fv_row["trade_ratio"]
        payload["vitals_summary"] = micro.get("vitals_summary")
        payload["squad_spread"] = micro.get("squad_spread")
        payload["death_diagnosis"] = micro.get("death_diagnosis") or []
        payload = normalize_replay_payload(payload)
        payload["pressure"] = replay_pressure.solve_pressure_analytics(
            vitals_ticks=scan_out.get("vitals_ticks") or (),
            samples=payload.get("samples") or (),
            fights=payload.get("fights") or (),
            events=payload.get("events") or (),
            audio_events=payload.get("audio_events") or (),
            squad_spread=payload.get("squad_spread"),
            ring_decisions=payload.get("ring_decisions") or (),
            map_span_meters=payload.get("map_span_meters"),
            duration=payload.get("duration"),
        )
        payload["fights"] = replay_pressure.attach_pressure_to_fights(
            payload.get("fights") or [],
            payload["pressure"],
        )
    if eff_slug and not payload.get("map_slug"):
        payload["map_slug"] = eff_slug
    if write_sidecar:
        atomic_write_json(replay_path_for_video(video), payload)
    _report("done", "分析完成", 100)
    return payload


def compute_duo_synergy(
    replay_a: dict[str, Any],
    replay_b: dict[str, Any],
    *,
    offset_sec: float = 0.0,
) -> dict[str, Any]:
    """基于双方已封存复盘的 fights 窗口计算双排集火同步率与重叠区间。"""
    fights_a = replay_a.get("fights") or []
    fights_b = replay_b.get("fights") or []
    overlaps: list[dict[str, Any]] = []
    total_a = 0.0
    total_overlap = 0.0
    for fa in fights_a:
        a0, a1 = float(fa["t_start"]), max(float(fa["t_last"]), float(fa["t_start"]) + 1.0)
        total_a += a1 - a0
        for fb in fights_b:
            b0 = float(fb["t_start"]) + offset_sec
            b1 = max(float(fb["t_last"]), float(fb["t_start"]) + 1.0) + offset_sec
            lo, hi = max(a0, b0), min(a1, b1)
            if hi > lo:
                total_overlap += hi - lo
                overlaps.append(
                    {
                        "t_start": round(lo, 3),
                        "t_end": round(hi, 3),
                        "duration": round(hi - lo, 3),
                        "fight_a": fa.get("fight_id"),
                        "fight_b": fb.get("fight_id"),
                        "damage_a": fa.get("total_damage"),
                        "damage_b": fb.get("total_damage"),
                    }
                )
    sync_ratio = round(min(1.0, total_overlap / total_a), 3) if total_a > 0 else None
    return {
        "sync_ratio": sync_ratio,
        "overlap_seconds": round(total_overlap, 2),
        "overlaps": overlaps,
    }


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evo 赛后离线单视频复盘分析 CLI（零 PyTorch）")
    parser.add_argument("video", help="已封装的赛后 MP4 录像路径")
    parser.add_argument("--fps", type=float, default=2.0, help="HUD 抽帧帧率（默认 2.0）")
    parser.add_argument("--with-map-track", action="store_true", help="开启第二路小地图 VO / 跳伞掩码 / M 键大地图扫描")
    parser.add_argument("--with-audio-events", action="store_true", help="开启游戏分离音轨零模型频谱事件扫描（破甲/拉电/缩圈警报）")
    parser.add_argument("--map-fps", type=float, default=1.0, help="地图轨迹扫描帧率（默认 1.0）")
    parser.add_argument("--map", dest="map_slug", default=None, help="可选地图标识（如 worlds_edge / storm_point / kings_canyon）")
    parser.add_argument("--aspect", default=None, help="可选游戏画面比例（如 16:9 / 4:3 / 1.3333，默认自动检测）")
    parser.add_argument("--start", type=float, default=None, help="可选切片起始秒（用于多局合并录像单场验收）")
    parser.add_argument("--end", type=float, default=None, help="可选切片结束秒")
    parser.add_argument("--out", default=None, help="可选自定义 .replay.json 输出路径")
    parser.add_argument("--no-write", action="store_true", help="仅打印摘要不写盘")
    args = parser.parse_args(list(argv) if argv is not None else None)

    parsed_aspect: float | None = None
    if args.aspect:
        raw_a = str(args.aspect).strip()
        if ":" in raw_a:
            p0, p1 = raw_a.split(":", 1)
            parsed_aspect = float(p0) / float(p1)
        else:
            parsed_aspect = float(raw_a)

    t0 = time.perf_counter()
    payload = analyze_video_to_replay(
        args.video,
        fps=args.fps,
        game_ratio=parsed_aspect,
        write_sidecar=(not args.no_write and not args.out),
        with_map_track=args.with_map_track,
        map_fps=args.map_fps,
        map_slug=args.map_slug,
        with_audio_events=args.with_audio_events,
        start_sec=args.start,
        end_sec=args.end,
    )
    if args.out and not args.no_write:
        atomic_write_json(Path(args.out), payload)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    summary = payload.get("summary") or {}
    anchors = payload.get("fullmap_anchors") or []
    report = {
        "ok": True,
        "video": Path(args.video).name,
        "elapsed_ms": elapsed_ms,
        "duration": payload.get("duration"),
        "map_slug": payload.get("map_slug"),
        "detected_minimap_rotate": (payload.get("game_priors") or {}).get("detected_minimap_rotate"),
        "final_damage": summary.get("final_damage"),
        "final_kills": summary.get("final_kills"),
        "fights_count": summary.get("fights_count"),
        "trajectory_mode": summary.get("trajectory_mode"),
        "samples_count": len(payload.get("samples") or []),
        "fullmap_anchors_count": len(anchors),
        "safe_zone_rounds": sorted({int(a["safe_zone"]["round"]) for a in anchors if isinstance(a.get("safe_zone"), dict) and a["safe_zone"].get("round") is not None}),
        "fullmap_frames_buffered": (payload.get("game_priors") or {}).get("fullmap_frames_buffered", 0),
        "audio_events_count": len(payload.get("audio_events") or []),
        "vitals_valid_count": (payload.get("vitals_summary") or {}).get("valid_count", 0),
        "squad_spread_median_m": (payload.get("squad_spread") or {}).get("median_nearest_m"),
        "death_diagnosis_count": len(payload.get("death_diagnosis") or []),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
