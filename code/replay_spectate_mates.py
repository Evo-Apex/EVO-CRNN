"""观战轨迹队友槽位归属与无底图燕尾标反哺模块 保持与本人轨迹严格隔离"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from evo_log import EVO_LOGW
from inmatch_micro_hud import SquadVitalsTick, _circular_hue_median_deg, validate_or_fallback_teammate_hues
from replay_teammates import load_teammate_dart160_inferencer, solve_teammate_tracks_atlas
from replay_vision.atlas import MapAnchor, MapAtlasPyramid, MapTrackPoint
from replay_vision.minimap_vo import VoStep
from replay_vision.teammate_dart160 import TeammateDart160Inferencer


def _resolve_spectate_slot_from_roster(
    legend_key: str | None,
    legend_zh: str | None,
    match_meta: Mapping[str, Any] | None,
) -> int | None:
    """按队伍名册将观战传奇匹配到零号或一号队友槽位 忽略空串与通用占位名"""
    if not isinstance(match_meta, Mapping):
        return None
    bad = {"", "队友"}
    targets = {
        str(v or "").strip().lower()
        for v in (legend_key, legend_zh)
        if str(v or "").strip().lower() not in bad
    }
    if not targets:
        return None

    teammates = match_meta.get("teammates")
    if isinstance(teammates, (list, tuple)):
        for idx, item in enumerate(teammates[:2]):
            if isinstance(item, Mapping):
                raw_slot = item.get("slot")
                if isinstance(raw_slot, (int, float)) and not isinstance(raw_slot, bool):
                    slot_i = int(raw_slot)
                    eff_slot = slot_i - 1 if slot_i in (1, 2) else (slot_i if slot_i in (0, 1) else None)
                else:
                    eff_slot = idx if idx in (0, 1) else None
                if eff_slot not in (0, 1):
                    continue
                for k in ("legend", "legend_zh", "legend_en"):
                    cand = str(item.get(k) or "").strip().lower()
                    if cand not in bad and cand in targets:
                        return eff_slot
            elif isinstance(item, str) and idx in (0, 1):
                cand = item.strip().lower()
                if cand not in bad and cand in targets:
                    return idx

    for key in ("teammates_legend_zh", "teammates_legend"):
        seq = match_meta.get(key)
        if not isinstance(seq, (list, tuple)):
            continue
        for idx, val in enumerate(seq[:2]):
            cand = str(val or "").strip().lower()
            if cand not in bad and cand in targets:
                return idx
    return None


def _probe_spectate_slot_with_dart160(
    ctx_list: Sequence[Mapping[str, Any]],
    dart_inf: TeammateDart160Inferencer,
    slot_hues: Sequence[float | None],
    *,
    is_rot: bool,
    min_prob: float = 0.44,
) -> int | None:
    """用燕尾标模型抽检观战小地图帧 根据另一存活队友出现比例反推当前被观战槽位"""
    if len(slot_hues) < 2 or slot_hues[0] is None or slot_hues[1] is None:
        return None
    # 抽检前校验队友色相 异常时回退默认先验
    (h0, h1), fell_back, hue_reason = validate_or_fallback_teammate_hues(
        slot_hues[0], slot_hues[1], default=(176.0, 38.0)
    )
    if fell_back:
        EVO_LOGW(
            "replay_spectate_mates",
            f"观战抽检色相异常回退默认先验 原因 {hue_reason} 原始 {slot_hues[0]} {slot_hues[1]} 回退 {h0} {h1}",
        )
    valid_idxs = [i for i, c in enumerate(ctx_list) if c.get("mm_bgr_160") is not None]
    if not valid_idxs:
        return None
    if len(valid_idxs) > 24:
        sample_pos = np.linspace(0, len(valid_idxs) - 1, 24, dtype=int).tolist()
        probe_idxs = [valid_idxs[p] for p in sample_pos]
    else:
        probe_idxs = valid_idxs
    c0 = 0
    c1 = 0
    for idx in probe_idxs:
        c = ctx_list[idx]
        peaks = dart_inf.predict_frame(
            c["mm_bgr_160"],
            h0,
            h1,
            is_rot=is_rot,
            heading_deg=c.get("heading_deg"),
            min_prob=min_prob,
        )
        if not peaks:
            continue
        if any(float(pk["prob"]) >= min_prob for pk in peaks.get(0, ())):
            c0 += 1
        if any(float(pk["prob"]) >= min_prob for pk in peaks.get(1, ())):
            c1 += 1
    total = c0 + c1
    if total >= 3 and (max(c0, c1) / float(total)) >= 0.80:
        other_slot = 0 if c0 > c1 else 1
        return 1 - other_slot
    return None


def _apply_spectate_other_hold(
    pts_out: list[dict[str, Any]],
    spec_slot: int,
    prev_track_end: dict[int, tuple[float, list[float]]],
    *,
    prev_spec_slot: int | None = None,
    max_hold_sec: float = 4.0,
) -> None:
    """对同观战槽位上下文内另一存活队友在四秒内保持最后位置"""
    if not pts_out:
        return
    hold_cap_s = min(4.0, max(0.0, float(max_hold_sec)))
    other_slot = 1 - spec_slot
    # 禁止跨观战目标或槽位切换沿用旧段坐标 仅在同槽位短窗内延续
    same_slot_ctx = prev_spec_slot is None or prev_spec_slot == spec_slot
    if not same_slot_ctx:
        prev_track_end.clear()
    has_in_track_obs = any(
        any(m.get("slot") == other_slot and m.get("state") != "lost_hold" for m in (p.get("mates") or ()))
        or any(o.get("slot") == other_slot for o in (p.get("oor_slots") or ()))
        for p in pts_out
    )
    seed_xy: list[float] | None = None
    seed_t: float | None = None
    if same_slot_ctx and other_slot in prev_track_end:
        prev_t, prev_xy = prev_track_end[other_slot]
        if 0.0 <= float(pts_out[0]["t"]) - prev_t <= hold_cap_s:
            seed_xy = [round(float(prev_xy[0]), 5), round(float(prev_xy[1]), 5)]
            seed_t = float(prev_t)
    # 同段内保持时长同样受四秒上限约束
    if has_in_track_obs or seed_xy is not None:
        cur_hold_xy = seed_xy
        cur_hold_t = seed_t
        for p in pts_out:
            t_cur = float(p["t"])
            mates_list = list(p.get("mates") or [])
            real_other = next(
                (m for m in mates_list if m.get("slot") == other_slot and m.get("state") != "lost_hold"),
                None,
            )
            if real_other is not None:
                rxy = real_other.get("xy")
                if isinstance(rxy, (list, tuple)) and len(rxy) >= 2:
                    cur_hold_xy = [round(float(rxy[0]), 5), round(float(rxy[1]), 5)]
                    cur_hold_t = t_cur
            elif (
                cur_hold_xy is not None
                and cur_hold_t is not None
                and not any(m.get("slot") == other_slot for m in mates_list)
            ):
                gap_h = t_cur - cur_hold_t
                if 0.0 <= gap_h <= hold_cap_s:
                    mates_list.append(
                        {
                            "slot": other_slot,
                            "xy": [round(float(cur_hold_xy[0]), 5), round(float(cur_hold_xy[1]), 5)],
                            "dist_m": None,
                            "state": "lost_hold",
                            "source": "hold",
                        }
                    )
                    p["mates"] = mates_list
                elif gap_h > hold_cap_s:
                    cur_hold_xy = None
                    cur_hold_t = None
    # 记录本段结束时刻被观战槽位与另一槽位的最后真实坐标供同槽位短窗衔接
    last_xy = pts_out[-1].get("xy")
    if isinstance(last_xy, (list, tuple)) and len(last_xy) >= 2:
        prev_track_end[spec_slot] = (
            float(pts_out[-1]["t"]),
            [round(float(last_xy[0]), 5), round(float(last_xy[1]), 5)],
        )
    else:
        prev_track_end.pop(spec_slot, None)
    found_other = False
    for p in reversed(pts_out):
        real_other = next(
            (m for m in (p.get("mates") or ()) if m.get("slot") == other_slot and m.get("state") != "lost_hold"),
            None,
        )
        if real_other is not None:
            rxy = real_other.get("xy")
            if isinstance(rxy, (list, tuple)) and len(rxy) >= 2:
                prev_track_end[other_slot] = (
                    float(p["t"]),
                    [round(float(rxy[0]), 5), round(float(rxy[1]), 5)],
                )
                found_other = True
            break
    if not found_other and not seed_xy:
        prev_track_end.pop(other_slot, None)


def enrich_spectate_tracks_with_dart160(
    spectate_tracks: Sequence[Mapping[str, Any]],
    spectate_frame_ctx: Mapping[int, Sequence[Mapping[str, Any]]] | None,
    map_calib: dict[str, Any] | None = None,
    *,
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid | None = None,
    match_meta: Mapping[str, Any] | None = None,
    slot_hues: Sequence[float | None] | None = None,
    vitals_ticks: Sequence[SquadVitalsTick] | None = None,
    minimap_rotate: bool | None = None,
    dart160_inferencer: TeammateDart160Inferencer | bool | None = None,
    dart160_model_dir: str | Path | None = None,
    dart160_model_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """为观战轨迹绑定队友槽位 并用无底图燕尾标检测另一存活队友坐标"""
    if not spectate_tracks:
        return []

    eff_slot_hues: list[float | None] = [None, None]
    if slot_hues:
        for s in range(min(2, len(slot_hues))):
            if slot_hues[s] is not None:
                eff_slot_hues[s] = float(slot_hues[s])
    elif vitals_ticks:
        eff_slot_hues[0] = _circular_hue_median_deg(
            [float(tk.mate1_hue) for tk in vitals_ticks if getattr(tk, "mate1_hue", None) is not None]
        )
        eff_slot_hues[1] = _circular_hue_median_deg(
            [float(tk.mate2_hue) for tk in vitals_ticks if getattr(tk, "mate2_hue", None) is not None]
        )

    # 观战模型推理前统一校验色相 异常时记录告警并回退默认先验
    raw_h0, raw_h1 = eff_slot_hues[0], eff_slot_hues[1]
    if raw_h0 is not None or raw_h1 is not None:
        val_hues, fell_back, hue_reason = validate_or_fallback_teammate_hues(
            raw_h0, raw_h1, default=(176.0, 38.0)
        )
        if fell_back:
            EVO_LOGW(
                "replay_spectate_mates",
                f"观战队友色相异常回退默认先验 原因 {hue_reason} 原始 {raw_h0} {raw_h1} 回退 {val_hues[0]} {val_hues[1]}",
            )
        eff_slot_hues = [val_hues[0], val_hues[1]]

    dart_inf: TeammateDart160Inferencer | None = None
    if dart160_inferencer is False:
        dart_inf = None
    elif isinstance(dart160_inferencer, TeammateDart160Inferencer):
        dart_inf = dart160_inferencer if dart160_inferencer.available else None
    else:
        dart_inf = load_teammate_dart160_inferencer(model_path=dart160_model_path, model_dir=dart160_model_dir)

    use_rot = bool(minimap_rotate) if minimap_rotate is not None else False
    prepared: list[tuple[dict[str, Any], list[dict[str, Any]], Sequence[Mapping[str, Any]], int, int | None]] = []
    legend_to_slot: dict[str, int] = {}
    bad_legends = {"", "队友"}
    for tr in spectate_tracks:
        tr_out = dict(tr)
        pts_out = [dict(p) for p in (tr.get("points") or ())]
        tr_out["points"] = pts_out
        try:
            tid = int(tr.get("track_id", -1))
        except (TypeError, ValueError):
            tid = -1
        ctx_list = (spectate_frame_ctx or {}).get(tid) or []

        # 优先按队伍名册绑定观战槽位 缺失名册时用燕尾标抽检单边出现率反推
        spec_slot = _resolve_spectate_slot_from_roster(tr.get("legend"), tr.get("legend_zh"), match_meta)
        if spec_slot is None and dart_inf is not None and dart_inf.available and ctx_list:
            spec_slot = _probe_spectate_slot_with_dart160(
                ctx_list,
                dart_inf,
                eff_slot_hues,
                is_rot=use_rot,
            )
        if spec_slot in (0, 1):
            for lv in (tr.get("legend"), tr.get("legend_zh")):
                lk = str(lv or "").strip().lower()
                if lk not in bad_legends:
                    legend_to_slot.setdefault(lk, spec_slot)
        prepared.append((tr_out, pts_out, ctx_list, tid, spec_slot))

    out_tracks: list[dict[str, Any]] = []
    prev_track_end: dict[int, tuple[float, list[float]]] = {}
    prev_spec_slot: int | None = None
    for tr_out, pts_out, ctx_list, tid, spec_slot in prepared:
        # 同局短观战段复用已确认的同传奇槽位归属
        if spec_slot is None and legend_to_slot:
            for lv in (tr_out.get("legend"), tr_out.get("legend_zh")):
                lk = str(lv or "").strip().lower()
                if lk in legend_to_slot:
                    spec_slot = legend_to_slot[lk]
                    break
        tr_out["slot"] = spec_slot
        # 切换观战目标或中断槽位上下文时立即清空跨段保持坐标
        if spec_slot not in (0, 1) or (prev_spec_slot is not None and spec_slot != prev_spec_slot):
            prev_track_end.clear()

        if (
            spec_slot in (0, 1)
            and dart_inf is not None
            and dart_inf.available
            and len(ctx_list) == len(pts_out)
            and pts_out
        ):
            other_slot = 1 - spec_slot
            other_hue = eff_slot_hues[other_slot]
            if other_hue is not None and any(c.get("mm_bgr_160") is not None for c in ctx_list):
                seg_id = 10000 + max(0, tid)
                map_pts: list[MapTrackPoint] = []
                vo_pts: list[VoStep] = []
                anc_objs: list[MapAnchor] = []
                frames_160: list[np.ndarray | None] = []
                frames_96: list[np.ndarray | None] = []
                hdgs: list[float | None] = []
                for i, (p, c) in enumerate(zip(pts_out, ctx_list)):
                    t_i = float(p["t"])
                    xy = p.get("xy")
                    xy_tup = (float(xy[0]), float(xy[1])) if isinstance(xy, (list, tuple)) and len(xy) >= 2 else None
                    st_i = str(p.get("state") or ("locked" if xy_tup is not None else "lost"))
                    conf_i = float(p.get("conf") or 0.0)
                    hdg_raw = c.get("heading_deg") if c.get("heading_deg") is not None else p.get("heading_deg")
                    hdg_i = float(hdg_raw) if isinstance(hdg_raw, (int, float)) else None
                    map_pts.append(
                        MapTrackPoint(
                            t=t_i,
                            segment_id=seg_id,
                            minimap_xy=xy_tup,
                            minimap_conf=conf_i,
                            minimap_state=st_i,
                        )
                    )
                    vo_pts.append(
                        VoStep(
                            t=t_i,
                            segment_id=seg_id,
                            dx_px=None,
                            dy_px=None,
                            cum_x_px=0.0,
                            cum_y_px=0.0,
                            method="spectate",
                            state=st_i,
                            confidence=conf_i,
                            inliers=0,
                            psr=0.0,
                            dt=0.0,
                            heading_deg=hdg_i,
                            minimap_rotate=minimap_rotate,
                        )
                    )
                    sz_raw = c.get("sz4k")
                    if xy_tup is not None and isinstance(sz_raw, (int, float)) and float(sz_raw) > 200.0:
                        anc_objs.append(
                            MapAnchor(
                                t=t_i,
                                segment_id=seg_id,
                                xy=xy_tup,
                                conf=conf_i,
                                source="spectate",
                                frame_idx=i,
                                sz4k=float(sz_raw),
                            )
                        )
                    frames_160.append(c.get("mm_bgr_160"))
                    frames_96.append(c.get("mm_bgr_96"))
                    hdgs.append(hdg_i)

                solved_pts, _ = solve_teammate_tracks_atlas(
                    frames_96,
                    map_pts,
                    vo_pts,
                    map_calib,
                    map_atlas_bgr=map_atlas_bgr,
                    anchors=anc_objs or None,
                    headings_deg=hdgs,
                    minimap_rotate=minimap_rotate,
                    mate_hues_deg=[other_hue if s == other_slot else None for s in (0, 1)],
                    frames_bgr_160=frames_160,
                    dart160_inferencer=dart_inf,
                    heatmap_inferencer=False,
                    hold_surviving=False,
                )
                any_mates = False
                for i, sp in enumerate(solved_pts):
                    if i >= len(pts_out):
                        break
                    if sp.mates:
                        any_mates = True
                        pts_out[i]["mates"] = [
                            {
                                "slot": int(m.slot),
                                "xy": [round(float(m.xy[0]), 5), round(float(m.xy[1]), 5)],
                                "dist_m": (round(float(m.dist_m), 1) if m.dist_m is not None else None),
                                "state": str(m.state),
                                "source": "dart160_spectate" if m.source == "dart160_v2" else str(m.source),
                            }
                            for m in sp.mates
                        ]
                    if sp.oor_slots:
                        pts_out[i]["oor_slots"] = [
                            {
                                "slot": int(o.slot),
                                "bearing_deg": round(float(o.bearing_deg), 1),
                            }
                            for o in sp.oor_slots
                        ]
                if any_mates:
                    tr_out["teammate_detector"] = "dart160_v2"
        if spec_slot in (0, 1):
            _apply_spectate_other_hold(pts_out, spec_slot, prev_track_end, prev_spec_slot=prev_spec_slot)
            prev_spec_slot = spec_slot
        else:
            prev_spec_slot = None
        out_tracks.append(tr_out)
    return out_tracks
