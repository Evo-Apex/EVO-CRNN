"""赛后复盘遥测平滑 圈次决策 阵型归因与结构化载荷组装模块"""

from __future__ import annotations

from datetime import datetime
import json
import math
from typing import Any, Sequence

import numpy as np

import minimap_vo
import replay_pressure
from crnn_runtime import DamageStreamTracker, FightSegmenter
from paths import CONFIG_DIR
from replay_crops import load_map_calibration, try_load_micro_hud
from replay_io import SCHEMA_VERSION


def _obj_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)

ANALYSIS_REVISION = 6
CRNN_INFER_WIDTH = 128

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
    spectate_tracks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """按轮次汇总客观大圈与小圈进圈节奏 观战轮次切换小队视角且零个人交火归因"""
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
        if not isinstance(s, dict) or s.get("is_spectating"):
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

    spec_pts: list[tuple[float, float, float]] = []
    for trk in spectate_tracks or ():
        if not isinstance(trk, dict):
            continue
        for p in trk.get("points") or ():
            if not isinstance(p, dict) or p.get("state") in ("lost", "skydive"):
                continue
            xy = p.get("xy")
            if isinstance(xy, (list, tuple)) and len(xy) == 2:
                try:
                    spec_pts.append((float(p.get("t") or 0.0), float(xy[0]), float(xy[1])))
                except (TypeError, ValueError):
                    pass
    spec_pts.sort(key=lambda r: r[0])

    def _compute_zone_metrics(
        pts_win: list[tuple[float, float, float]],
        cx: float,
        cy: float,
        r: float,
        t_start: float,
        t_close: float | None,
    ) -> tuple[float | None, float | None, float | None, str | None, str | None]:
        edge_norms = [r - math.hypot(x - cx, y - cy) for (_, x, y) in pts_win]
        if not edge_norms:
            return None, None, None, None, None
        inside_n = sum(1 for d in edge_norms if d >= 0.0)
        inside_ratio = round(inside_n / len(edge_norms), 3)
        median_edge_m = (
            round(float(np.median(edge_norms)) * float(map_span_meters), 1)
            if (map_span_meters and map_span_meters > 0)
            else None
        )
        enter_t: float | None = None
        for (pt_t, _, _), d in zip(pts_win, edge_norms):
            if d >= 0.0:
                enter_t = round(pt_t, 2)
                break
        started_inside = edge_norms[0] >= 0.0
        if inside_ratio >= 0.70 and (started_inside or (enter_t is not None and enter_t - t_start <= 20.0)):
            return inside_ratio, median_edge_m, enter_t, "early_hold", "提前占位"
        if enter_t is not None and (t_close is None or enter_t <= t_close + 5.0):
            return inside_ratio, median_edge_m, enter_t, "wait_rotate", "等待期进圈"
        if enter_t is not None:
            return inside_ratio, median_edge_m, enter_t, "edge_rotate", "缩圈贴边"
        return inside_ratio, median_edge_m, enter_t, "outside_play", "圈外拉扯"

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
        spec_pts_r = [(t, x, y) for (t, x, y) in spec_pts if t_start <= t <= t_end]
        has_spec_in_round = any(
            isinstance(s, dict) and s.get("is_spectating") and t_start <= float(s.get("t") or 0.0) <= t_end
            for s in samples
        )

        if len(pts_r) >= 3 or (pts_r and not has_spec_in_round and len(spec_pts_r) < 3):
            inside_ratio, median_edge_m, enter_t, timing_key, timing_label = _compute_zone_metrics(
                pts_r, cx, cy, r, t_start, t_close
            )
            scope = "self"
            observer_label: str | None = None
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
        elif len(spec_pts_r) >= 3:
            inside_ratio, median_edge_m, enter_t, timing_key, timing_label = _compute_zone_metrics(
                spec_pts_r, cx, cy, r, t_start, t_close
            )
            scope = "squad_spectate"
            observer_label = "小队视角（观战中）"
            fights_in = 0
            fights_out = 0
        else:
            inside_ratio = None
            median_edge_m = None
            enter_t = None
            timing_key = "spectating"
            timing_label = "观战中（无定位）"
            scope = "spectating_no_pos"
            observer_label = "观战中（无定位）"
            fights_in = 0
            fights_out = 0

        decisions.append(
            {
                "round": rnd,
                "tier": tier,
                "tier_label": tier_label,
                "observed": True,
                "scope": scope,
                "observer_label": observer_label,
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


# 单锚点主时钟官方缩圈时长预设 实测与经典两套
_RING_PRESETS: dict[str, dict[int, tuple[int, int]]] = {
    "br_live": {
        1: (180, 264),
        2: (124, 101),
        3: (94, 47),
        4: (94, 52),
        5: (60, 40),
        6: (30, 60),
    },
    "br_ranked_s24": {
        1: (180, 160),
        2: (120, 100),
        3: (90, 60),
        4: (75, 40),
        5: (60, 40),
        6: (30, 60),
    },
    "br_classic": {
        1: (180, 180),
        2: (165, 120),
        3: (135, 90),
        4: (105, 60),
        5: (90, 45),
        6: (60, 60),
    },
}


def _fmt_ring_clock_str(sec: int) -> str:
    s = max(0, int(sec))
    return f"{s // 60:02d}:{s % 60:02d}"


def _build_master_ring_timeline(
    obs_runs: Sequence[tuple[int, bool, float, float, float, int]],
    max_t: float,
    *,
    match_tol: float = 3.5,
) -> list[dict[str, Any]]:
    """根据各段浮点和零点观测锁定单锚点主时钟 失配时回退观测段"""
    if not obs_runs:
        return []
    # 汇总各轮次与缩圈状态最大内点簇 作为主时钟锁定候选
    best_by_key: dict[tuple[int, bool], tuple[int, bool, float, float, float, int]] = {}
    for run in obs_runs:
        key = (run[0], run[1])
        prev = best_by_key.get(key)
        if prev is None or run[5] > prev[5]:
            best_by_key[key] = run

    # 剔除与同轮次另一状态零点几乎重合的误判小簇
    clean_obs: dict[tuple[int, bool], tuple[int, bool, float, float, float, int]] = {}
    rounds_seen = sorted({k[0] for k in best_by_key})
    for r in rounds_seen:
        w = best_by_key.get((r, False))
        c = best_by_key.get((r, True))
        if w is not None and c is not None and abs(c[4] - w[4]) <= 4.0:
            if c[5] >= w[5]:
                clean_obs[(r, True)] = c
            else:
                clean_obs[(r, False)] = w
        else:
            if w is not None:
                clean_obs[(r, False)] = w
            if c is not None:
                clean_obs[(r, True)] = c

    # 以第一圈为唯一主锚点校验其余观测段 偏差超限时回退观测段
    best_preset: tuple[float, float, list[dict[str, Any]]] | None = None
    r1_w = clean_obs.get((1, False))
    r1_c = clean_obs.get((1, True))
    if r1_w is not None or r1_c is not None:
        for preset in _RING_PRESETS.values():
            if r1_w is not None:
                t_r1_close_start = float(r1_w[4])
                anchor_key = (1, False)
            else:
                assert r1_c is not None
                t_r1_close_start = float(r1_c[4]) - float(preset[1][1])
                anchor_key = (1, True)

            pred_tz: dict[tuple[int, bool], float] = {}
            tl_cands: list[dict[str, Any]] = []
            cur_t = t_r1_close_start - float(preset[1][0])
            for r in sorted(preset):
                w_dur, c_dur = preset[r]
                w_start = cur_t
                w_zero = w_start + float(w_dur)
                c_start = w_zero
                c_zero = c_start + float(c_dur)
                pred_tz[(r, False)] = w_zero
                pred_tz[(r, True)] = c_zero
                if w_start <= max_t + 5.0:
                    tl_cands.append({
                        "round": int(r),
                        "closing": False,
                        "t_start": round(max(0.0, w_start), 2),
                        "t_zero": round(w_zero, 2),
                        "anchored": True,
                    })
                if c_start <= max_t + 5.0:
                    tl_cands.append({
                        "round": int(r),
                        "closing": True,
                        "t_start": round(max(0.0, c_start), 2),
                        "t_zero": round(c_zero, 2),
                        "anchored": True,
                    })
                cur_t = c_zero

            other_errs: list[float] = []
            for key, run in clean_obs.items():
                if key == anchor_key or key not in pred_tz:
                    continue
                other_errs.append(abs(float(run[4]) - pred_tz[key]))

            if not other_errs:
                continue
            max_err = max(other_errs)
            mean_err = sum(other_errs) / len(other_errs)
            if max_err <= match_tol:
                if best_preset is None or (max_err, mean_err) < (best_preset[0], best_preset[1]):
                    best_preset = (max_err, mean_err, tl_cands)

    if best_preset is not None:
        return best_preset[2]

    # 回退使用观测浮点和零点段 按零点排序并合并近邻误判段
    merged: list[tuple[int, bool, float, float, float, int]] = []
    for run in sorted(obs_runs, key=lambda x: (x[4], -x[5])):
        if merged and abs(run[4] - merged[-1][4]) <= 4.0:
            if run[5] > merged[-1][5]:
                prev = merged[-1]
                merged[-1] = (run[0], run[1], min(prev[2], run[2]), max(prev[3], run[3]), run[4], run[5])
            else:
                prev = merged[-1]
                merged[-1] = (prev[0], prev[1], min(prev[2], run[2]), max(prev[3], run[3]), prev[4], prev[5])
        else:
            merged.append(run)
    fallback_tl: list[dict[str, Any]] = []
    for idx_m, (r, is_c, t_lo, _t_hi, tz, _inl) in enumerate(merged):
        ts = float(t_lo) if idx_m == 0 else max(float(t_lo), float(merged[idx_m - 1][4]))
        if ts >= tz:
            ts = max(0.0, float(t_lo))
        fallback_tl.append({
            "round": int(r),
            "closing": bool(is_c),
            "t_start": round(ts, 2),
            "t_zero": round(float(tz), 2),
            "anchored": False,
        })
    return fallback_tl


def _stabilize_continuous_telemetry_with_ring(
    samples: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按物理连续规律补全圈号 缩圈态 倒计时 剩余队人数 累计伤害与朝向 并生成主时钟时间轴"""
    rows: list[dict[str, Any]] = [dict(s) for s in samples if isinstance(s, dict) and isinstance(s.get("t"), (int, float))]
    n = len(rows)
    if n < 2:
        return rows, []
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
            va = clean_ph[a_pos]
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

    # 4 缩圈倒计时按负一秒每秒精确锁相 并通过单锚点主时钟统一回写
    obs_runs: list[tuple[int, bool, float, float, float, int]] = []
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
                obs_runs.append((
                    int(ph),
                    bool(is_c),
                    float(rows[i]["t"]),
                    float(rows[j]["t"]),
                    t_zero_lock,
                    len(best_inliers),
                ))
                for k in range(i, j + 1):
                    tk = float(rows[k]["t"])
                    rem = t_zero_lock - tk
                    if -0.4 <= rem <= max_sec + 1.0:
                        sec_i = max(0, min(max_sec, int(round(rem))))
                        rows[k]["ring_clock_sec"] = sec_i
                        rows[k]["ring_clock"] = _fmt_ring_clock_str(sec_i)
        i = j + 1

    # 按主时钟或回退观测段统一回写圈号 缩圈状态与倒计时
    ring_timeline = _build_master_ring_timeline(obs_runs, float(rows[-1]["t"]))
    if ring_timeline:
        is_anchored = bool(ring_timeline[0].get("anchored"))
        for idx_r in range(n):
            tk = float(rows[idx_r]["t"])
            if (
                first_ground_idx is not None
                and idx_r < first_ground_idx
                and rows[idx_r].get("minimap_state") == "skydive"
                and rows[idx_r].get("ring_clock_sec") is None
            ):
                continue
            seg_hit: dict[str, Any] | None = None
            for seg_i, seg in enumerate(ring_timeline):
                ts_seg = float(seg["t_start"])
                tz_seg = float(seg["t_zero"])
                is_last = seg_i == len(ring_timeline) - 1
                if ts_seg - 1e-6 <= tk < tz_seg - 1e-6:
                    seg_hit = seg
                    break
                if is_last and tz_seg - 1e-6 <= tk <= tz_seg + 0.5:
                    seg_hit = seg
                    break
            if seg_hit is None:
                continue
            if not is_anchored and rows[idx_r].get("ring_clock_sec") is None and tk < float(seg_hit["t_start"]):
                continue
            rem_s = float(seg_hit["t_zero"]) - tk
            max_sec = 299 if seg_hit["closing"] else 240
            if -0.4 <= rem_s <= max_sec + 1.0:
                sec_i = max(0, min(max_sec, int(round(rem_s))))
                rows[idx_r]["ring_phase"] = int(seg_hit["round"])
                rows[idx_r]["ring_closing"] = bool(seg_hit["closing"])
                rows[idx_r]["ring_clock_sec"] = sec_i
                rows[idx_r]["ring_clock"] = _fmt_ring_clock_str(sec_i)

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

    # 6 累计伤害击杀助攻单调保持 观战帧严格清零且不回填
    last_dmg: int | None = None
    last_k: int | None = None
    last_a: int | None = None
    for i in range(n):
        if rows[i].get("is_spectating"):
            rows[i]["damage"] = None
            rows[i]["kills"] = None
            rows[i]["assists"] = None
            rows[i]["participation"] = None
            continue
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
        if rows[i].get("is_spectating"):
            prev_h_idx = None
            continue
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
    return rows, ring_timeline


def _stabilize_continuous_telemetry(samples: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """兼容旧调用签名 仅返回清洗后的采样序列"""
    rows, _ = _stabilize_continuous_telemetry_with_ring(samples)
    return rows


def _build_knocked_windows(
    events: Sequence[dict[str, Any]] | None,
    vitals_ticks: Sequence[Any] | None = None,
) -> list[tuple[float, float]]:
    """从事件流与血甲倒地状态构造自身倒地时间窗 并合并重叠区间"""
    raw_wins: list[tuple[float, float]] = []
    ev_sorted = sorted(
        (e for e in (events or ()) if isinstance(e, dict) and isinstance(e.get("t"), (int, float))),
        key=lambda e: float(e["t"]),
    )
    end_types = ("revived", "dead", "eliminated", "respawned")
    for idx, ev in enumerate(ev_sorted):
        ev_type = str(ev.get("type") or ev.get("kind") or "")
        if ev_type != "knocked":
            continue
        t_start = float(ev["t"])
        t_end = t_start + 25.0
        for nxt in ev_sorted[idx + 1 :]:
            nxt_type = str(nxt.get("type") or nxt.get("kind") or "")
            if nxt_type in end_types:
                t_end = min(t_end, float(nxt["t"]))
                break
        if t_end >= t_start:
            raw_wins.append((t_start, t_end))

    if vitals_ticks:
        vt_ts: list[float] = []
        for vt in vitals_ticks:
            st_v = vt.get("self_state") if isinstance(vt, dict) else getattr(vt, "self_state", None)
            if st_v != "knocked":
                continue
            tv_raw = vt.get("t") if isinstance(vt, dict) else getattr(vt, "t", None)
            if isinstance(tv_raw, (int, float)):
                vt_ts.append(float(tv_raw))
        vt_ts.sort()
        for tv in vt_ts:
            raw_wins.append((tv - 1.0, tv + 1.0))

    if not raw_wins:
        return []
    raw_wins.sort(key=lambda w: w[0])
    merged: list[tuple[float, float]] = [raw_wins[0]]
    for a, b in raw_wins[1:]:
        pa, pb = merged[-1]
        if a <= pb + 2.0:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _stabilize_knocked_self_positions(
    samples: list[dict[str, Any]],
    events: Sequence[dict[str, Any]] | None,
    vitals_ticks: Sequence[Any] | None = None,
    map_span_meters: float | None = None,
) -> list[dict[str, Any]]:
    """倒地红屏丢锁期间用同段邻近锁定坐标插值或保持 避免自身轨迹断开"""
    if not samples:
        return samples
    wins = _build_knocked_windows(events, vitals_ticks=vitals_ticks)
    if not wins:
        return samples
    span_m = float(map_span_meters) if isinstance(map_span_meters, (int, float)) and float(map_span_meters) > 0 else 2288.84
    dead_times = [
        float(e["t"])
        for e in (events or ())
        if isinstance(e, dict)
        and str(e.get("type") or e.get("kind") or "") in ("dead", "eliminated")
        and isinstance(e.get("t"), (int, float))
    ]
    spec_times = [
        float(s["t"])
        for s in samples
        if isinstance(s, dict) and s.get("is_spectating") and isinstance(s.get("t"), (int, float))
    ]

    def _in_knocked(t_val: float) -> bool:
        return any(a <= t_val <= b for a, b in wins)

    def _is_locked(s: dict[str, Any]) -> bool:
        if s.get("is_spectating"):
            return False
        xy = s.get("minimap_xy")
        return (
            isinstance(xy, (list, tuple))
            and len(xy) == 2
            and s.get("minimap_state") not in ("lost", "skydive", "estimated", None)
        )

    # 基于原始锁定状态计算填补值 防止估算点链式传播
    locked_mask = [_is_locked(s) if isinstance(s, dict) else False for s in samples]
    updates: list[tuple[int, list[float], str]] = []
    n = len(samples)
    for i, s in enumerate(samples):
        if not isinstance(s, dict) or s.get("is_spectating"):
            continue
        xy = s.get("minimap_xy")
        is_missing = not (isinstance(xy, (list, tuple)) and len(xy) == 2) or s.get("minimap_state") == "lost"
        if not is_missing:
            continue
        t_i = float(s.get("t") or 0.0)
        if not _in_knocked(t_i):
            continue
        seg_i = int(s.get("segment_id") or 0)
        prev_s: dict[str, Any] | None = None
        for j in range(i - 1, -1, -1):
            sj = samples[j]
            if not isinstance(sj, dict) or int(sj.get("segment_id") or 0) != seg_i:
                break
            dt_p = t_i - float(sj.get("t") or 0.0)
            if dt_p > 15.0:
                break
            if locked_mask[j]:
                prev_s = sj
                break
        next_s: dict[str, Any] | None = None
        for j in range(i + 1, n):
            sj = samples[j]
            if not isinstance(sj, dict) or int(sj.get("segment_id") or 0) != seg_i:
                break
            dt_n = float(sj.get("t") or 0.0) - t_i
            if dt_n > 15.0:
                break
            if locked_mask[j]:
                next_s = sj
                break
        if prev_s is not None and next_s is not None:
            px, py = float(prev_s["minimap_xy"][0]), float(prev_s["minimap_xy"][1])
            nx, ny = float(next_s["minimap_xy"][0]), float(next_s["minimap_xy"][1])
            if math.hypot(nx - px, ny - py) * span_m <= 25.0:
                t_p = float(prev_s["t"])
                t_n = float(next_s["t"])
                u = max(0.0, min(1.0, (t_i - t_p) / (t_n - t_p))) if t_n > t_p else 0.0
                updates.append((i, [round(px + (nx - px) * u, 5), round(py + (ny - py) * u, 5)], "estimated"))
                continue
        if prev_s is not None:
            boxed_soon = any(0.0 <= dt_x - t_i <= 15.0 for dt_x in dead_times) or any(
                0.0 <= st_x - t_i <= 15.0 for st_x in spec_times
            )
            if boxed_soon:
                px, py = float(prev_s["minimap_xy"][0]), float(prev_s["minimap_xy"][1])
                updates.append((i, [round(px, 5), round(py, 5)], "estimated"))

    for idx_u, xy_u, st_u in updates:
        samples[idx_u]["minimap_xy"] = xy_u
        samples[idx_u]["minimap_state"] = st_u
    return samples


def normalize_replay_payload(
    data: dict[str, Any],
    *,
    vitals_ticks: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """补齐外部或 LiveAPI .replay.json 缺省的派生摘要与地图元数据 保证前后端契约一致"""
    out = dict(data)
    samples = out.get("samples") if isinstance(out.get("samples"), list) else []
    if samples:
        samples, ring_timeline = _stabilize_continuous_telemetry_with_ring(samples)
        span_pre = out.get("map_span_meters")
        if not isinstance(span_pre, (int, float)) or span_pre <= 0:
            slug_pre = out.get("map_slug") or resolve_map_info(out)[0]
            calib_pre = load_map_calibration(slug_pre) if slug_pre else None
            if isinstance(calib_pre, dict) and isinstance(calib_pre.get("span_meters"), (int, float)):
                span_pre = float(calib_pre["span_meters"])
            else:
                span_pre = None
        events_pre = out.get("events") if isinstance(out.get("events"), list) else ()
        samples = _stabilize_knocked_self_positions(
            samples,
            events_pre,
            vitals_ticks=vitals_ticks,
            map_span_meters=span_pre,
        )
        out["samples"] = samples
        out["ring_timeline"] = ring_timeline
    elif "ring_timeline" not in out:
        out["ring_timeline"] = []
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
        out["ring_decisions"] = _build_ring_decisions(
            samples,
            anchors,
            fights,
            float(span_m) if span_m else None,
            spectate_tracks=out.get("spectate_tracks") if isinstance(out.get("spectate_tracks"), list) else None,
        )
    if vitals_ticks is not None or not isinstance(out.get("pressure"), dict):
        out["pressure"] = replay_pressure.solve_pressure_analytics(
            vitals_ticks=vitals_ticks if vitals_ticks is not None else (),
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
    frames_bgr_96: Sequence[Any] = (),
    frames_bgr_160: Sequence[Any] = (),
    frames_96: Sequence[Any] = (),
    frames_crcb_48: Sequence[Any] = (),
    fullmap_anchors: Sequence[dict[str, Any]] = (),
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
    slot_hues_deg: list[float | None] = []
    squad_spread: dict[str, Any] | None = None
    has_track_ctx = bool(fused_objs and vo_steps and hasattr(fused_objs[0], "minimap_xy"))
    has_bgr_frames = any(f is not None for f in frames_bgr_96)
    has_160_frames = any(f is not None for f in frames_bgr_160)
    has_crcb_frames = bool(frames_96) and any(c is not None for c in frames_crcb_48)
    if has_track_ctx:
        # 优先走三级队友定位 失败时回退旧版扩散统计
        if (atlas_ref is not None and (has_bgr_frames or has_crcb_frames)) or has_160_frames:
            try:
                import replay_teammates

                src_frames = frames_bgr_96 if has_bgr_frames else frames_96
                src_crcb = None if has_bgr_frames else frames_crcb_48
                solved_pts, solved_hues = replay_teammates.solve_teammate_tracks_atlas(
                    src_frames,
                    fused_objs,
                    vo_steps,
                    map_calib,
                    map_atlas_bgr=atlas_ref,
                    vitals_ticks=vitals_ticks if valid_vitals else None,
                    anchors=anchors_objs or None,
                    fullmap_anchors=fullmap_anchors or None,
                    headings_deg=headings_deg,
                    minimap_rotate=minimap_rotate,
                    frames_crcb_48=src_crcb,
                    frames_bgr_160=frames_bgr_160 if has_160_frames else None,
                )
                spread_objs = list(solved_pts or [])
                slot_hues_deg = list(solved_hues or [])
            except Exception:
                spread_objs = []
                slot_hues_deg = []
        if not spread_objs and blobs_per_frame:
            slot_hues_deg = []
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
            pts_compact: list[dict[str, Any]] = []
            for p in spread_objs:
                if not (
                    p.tracked_mates > 0
                    or p.out_of_range_count > 0
                    or bool(getattr(p, "mates", None))
                    or bool(getattr(p, "dead_slots", None))
                ):
                    continue
                row_p: dict[str, Any] = {
                    "t": round(float(p.t), 2),
                    "segment_id": int(p.segment_id),
                    "nearest_mate_m": p.nearest_mate_m,
                    "max_mate_m": p.max_mate_m,
                    "tracked_mates": int(p.tracked_mates),
                    "out_of_range_count": int(p.out_of_range_count),
                    "mates_xy": [[round(float(x), 5), round(float(y), 5)] for x, y in p.mates_xy],
                }
                dead_slots_p = getattr(p, "dead_slots", None)
                if dead_slots_p:
                    row_p["dead_slots"] = [int(s) for s in dead_slots_p]
                mates_detail = getattr(p, "mates", None)
                if mates_detail:
                    row_p["mates"] = [
                        {
                            "slot": int(m.slot),
                            "xy": [round(float(m.xy[0]), 5), round(float(m.xy[1]), 5)],
                            "dist_m": (round(float(m.dist_m), 1) if m.dist_m is not None else None),
                            "state": str(m.state),
                            "source": str(m.source),
                        }
                        for m in mates_detail
                    ]
                oor_detail = getattr(p, "oor_slots", None)
                if oor_detail:
                    row_p["oor_slots"] = [
                        {
                            "slot": int(o.slot),
                            "bearing_deg": round(float(o.bearing_deg), 1),
                        }
                        for o in oor_detail
                    ]
                pts_compact.append(row_p)
            if near_ds or oor_n > 0:
                mate_srcs = {
                    getattr(m, "source", "")
                    for p in spread_objs
                    for m in (getattr(p, "mates", None) or ())
                }
                if "dart160_v2" in mate_srcs:
                    det_name = "dart160_v2"
                elif "heatmap_p2" in mate_srcs:
                    det_name = "heatmap_p2"
                else:
                    det_name = "pure_cv"
                squad_spread = {
                    "tracked_frames": len(near_ds),
                    "median_nearest_m": round(float(np.median(near_ds)), 1) if near_ds else None,
                    "p90_nearest_m": round(float(np.percentile(near_ds, 90)), 1) if near_ds else None,
                    "out_of_range_frames": int(oor_n),
                    "detector": det_name,
                    "points": pts_compact,
                }
                if any(h is not None for h in slot_hues_deg):
                    squad_spread["slot_hues_deg"] = [
                        round(float(h), 1) if h is not None else None for h in slot_hues_deg
                    ]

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
    spectate_tracks: list[dict[str, Any]] | None = None,
    pregame_phases: dict[str, Any] | None = None,
    defer_normalize: bool = False,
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
    pending_sample_idx: int | None = None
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

        is_spec = bool(tick.get("is_spectating"))
        clk_sec, clk_str, clk_closing = clock_filtered[idx]
        if is_spec:
            samples.append(
                {
                    "t": t,
                    "segment_id": seg_id,
                    "is_spectating": True,
                    "damage": None,
                    "kills": None,
                    "assists": None,
                    "participation": None,
                    "dps_3s": 0.0,
                    "squads_left": last_squads,
                    "players_left": last_players,
                    "ring_phase": tick.get("ring_phase"),
                    "ring_clock": clk_str,
                    "ring_clock_sec": clk_sec,
                    "ring_closing": clk_closing,
                    "heading_deg": None,
                    "minimap_xy": None,
                    "minimap_conf": None,
                    "minimap_state": "spectating",
                }
            )
            continue

        if tick.get("damage") is not None:
            has_damage_obs = True
        prev_pending = tracker._pending_dmg
        prev_pending_idx = pending_sample_idx
        deltas = tracker.update(
            t,
            damage=tick.get("damage"),
            kills=tick.get("kills"),
            assists=tick.get("assists"),
            participation=tick.get("participation"),
        )
        cur_sample_idx = len(samples)
        if deltas["delta_damage"] > 0:
            # 确认触发时将伤害时间戳与曲线值回填至首现帧 消除确认滞后
            hit_t = float(prev_pending[0]) if prev_pending is not None else t
            damage_hit_times.append(hit_t)
            has_valid_pending = (
                prev_pending_idx is not None
                and 0 <= prev_pending_idx < len(samples)
                and not samples[prev_pending_idx].get("is_spectating")
            )
            hit_seg = int(samples[prev_pending_idx].get("segment_id") or seg_id) if has_valid_pending else seg_id
            segmenter.ingest(
                hit_t,
                segment_id=hit_seg,
                delta_damage=deltas["delta_damage"],
                delta_kills=deltas["delta_kills"],
                delta_assists=deltas["delta_assists"],
            )
            if has_valid_pending and prev_pending_idx is not None:
                samples[prev_pending_idx]["damage"] = int(tracker.damage_committed)
                samples[prev_pending_idx]["dps_3s"] = segmenter.rolling_dps(hit_t, 3.0)
        else:
            segmenter.ingest(
                t,
                segment_id=seg_id,
                delta_damage=0,
                delta_kills=deltas["delta_kills"],
                delta_assists=deltas["delta_assists"],
            )
        if tracker._pending_dmg is not None:
            if prev_pending is None or tracker._pending_dmg != prev_pending:
                pending_sample_idx = cur_sample_idx
        else:
            pending_sample_idx = None
        sample_row = {
            "t": t,
            "segment_id": seg_id,
            "is_spectating": False,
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
    tail_pending_idx = pending_sample_idx
    flushed = tracker.flush()
    if flushed["delta_damage"] > 0:
        hit_t = float(tail_pending[0]) if tail_pending is not None else last_t
        damage_hit_times.append(hit_t)
        has_tail_idx = (
            tail_pending_idx is not None
            and 0 <= tail_pending_idx < len(samples)
            and not samples[tail_pending_idx].get("is_spectating")
        )
        target_s = (
            samples[tail_pending_idx]
            if (has_tail_idx and tail_pending_idx is not None)
            else next((s for s in reversed(samples) if not s.get("is_spectating")), None)
        )
        hit_seg = int(target_s.get("segment_id") or last_seg) if target_s is not None else last_seg
        segmenter.ingest(hit_t, segment_id=hit_seg, delta_damage=flushed["delta_damage"])
        if target_s is not None:
            target_s["damage"] = tracker.damage_committed
            target_s["dps_3s"] = segmenter.rolling_dps(float(target_s["t"]), 3.0)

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

    payload = {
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
        "spectate_tracks": list(spectate_tracks or []),
        "pregame_phases": pregame_phases,
    }
    if defer_normalize:
        return payload
    return normalize_replay_payload(payload)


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

