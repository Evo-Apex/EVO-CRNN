"""赛后小地图轨迹配准 跳伞段分类 隧道位置估算与多源大地图锚点融合模块"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

import minimap_vo
from replay_crops import load_map_calibration, try_load_map_register
from replay_io import find_map_backdrop, list_available_map_backdrops, list_map_variants
from replay_telemetry import resolve_map_info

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
    teammates_hues = _obj_field(anchor, "teammates_hues_deg")
    if isinstance(teammates_hues, (list, tuple)) and teammates_hues:
        out["teammates_hues_deg"] = [round(float(h) % 360.0, 1) for h in teammates_hues if h is not None]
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


def _is_non_black_frame(frame: Any, min_mean: float = 8.0) -> bool:
    """判定小地图帧是否非黑屏"""
    if frame is None:
        return False
    if isinstance(frame, np.ndarray) and frame.size > 0:
        return float(frame.mean()) > min_mean
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return len(frame) > 32
    return False


def _split_semantic_spectate_runs(
    slots: Sequence[dict[str, Any]],
    *,
    max_gap_sec: float = 10.0,
) -> list[tuple[str | None, str, list[dict[str, Any]]]]:
    """第一层语义切分 观战传奇变更或断档超十秒时切入新子段"""
    usable = sorted(
        (s for s in slots if isinstance(s, dict) and s.get("has_minimap") and s.get("frame_96") is not None),
        key=lambda s: float(s["t"]),
    )
    if not usable:
        return []
    runs: list[tuple[str | None, str, list[dict[str, Any]]]] = []
    cur_leg: str | None = usable[0].get("spectated_legend")
    cur_zh = str(usable[0].get("legend_zh") or "")
    cur_items: list[dict[str, Any]] = [usable[0]]
    for slot in usable[1:]:
        leg = slot.get("spectated_legend")
        gap = float(slot["t"]) - float(cur_items[-1]["t"])
        if gap > max_gap_sec or (leg is not None and cur_leg is not None and leg != cur_leg):
            runs.append((cur_leg, cur_zh, cur_items))
            cur_leg = leg
            cur_zh = str(slot.get("legend_zh") or "")
            cur_items = [slot]
        else:
            if cur_leg is None and leg is not None:
                cur_leg = leg
                cur_zh = str(slot.get("legend_zh") or "")
            cur_items.append(slot)
    runs.append((cur_leg, cur_zh, cur_items))
    return runs


def _split_vo_teleport_chunks(
    items: list[dict[str, Any]],
    vo_steps: Sequence[minimap_vo.VoStep],
    *,
    max_step_px: float,
    max_dt_sec: float | None = None,
) -> list[list[dict[str, Any]]]:
    """第二层视觉瞬移切分 连续多帧失效或单步大幅跳变时硬切并重置里程计"""
    if len(items) < 2 or len(vo_steps) != len(items):
        return [items]
    pos_dts = [
        float(items[k]["t"]) - float(items[k - 1]["t"])
        for k in range(1, len(items))
        if (float(items[k]["t"]) - float(items[k - 1]["t"])) > 0.05
    ]
    median_dt = float(np.median(pos_dts)) if pos_dts else 2.0
    eff_max_dt = float(max_dt_sec) if max_dt_sec is not None else max(8.0, 3.5 * median_dt)
    cuts: list[int] = [0]
    bad_streak = 0
    for i in range(1, len(items)):
        st = vo_steps[i]
        dt = float(items[i]["t"]) - float(items[i - 1]["t"])
        if dt > eff_max_dt:
            cuts.append(i)
            bad_streak = 0
            continue
        both_lit = _is_non_black_frame(items[i - 1].get("frame_96")) and _is_non_black_frame(items[i].get("frame_96"))
        if not both_lit:
            bad_streak = 0
            continue
        dx = float(st.dx_px) if st.dx_px is not None else 0.0
        dy = float(st.dy_px) if st.dy_px is not None else 0.0
        jump_px = math.hypot(dx, dy)
        if jump_px > max_step_px:
            cuts.append(i)
            bad_streak = 0
            continue
        collapsed = (st.state == "lost") or (int(st.inliers) == 0 and st.method in ("lost", "none", "fft_fail"))
        if collapsed:
            # 需连续三帧失效才预切分 避免单帧波动打碎连续观战轨迹
            bad_streak += 1
            if bad_streak >= 3:
                cuts.append(i)
                bad_streak = 0
        else:
            bad_streak = 0
    cuts.append(len(items))
    return [items[a:b] for a, b in zip(cuts, cuts[1:]) if b - a >= 2]


def _interp_heading_deg(ha: float | None, hb: float | None, u: float) -> float | None:
    """圆周线性插值朝向角 仅一方有效时直接返回该方"""
    if ha is None and hb is None:
        return None
    if ha is None:
        return float(hb) % 360.0
    if hb is None:
        return float(ha) % 360.0
    diff = ((float(hb) - float(ha) + 540.0) % 360.0) - 180.0
    return (float(ha) + diff * u + 360.0) % 360.0


def _bridge_spectate_track_gaps(
    pts: list[dict[str, Any]],
    ctx: list[dict[str, Any]],
    chunk_idxs: list[int],
    chunk: Sequence[dict[str, Any]],
    c_ts: Sequence[float],
    c_hdgs: Sequence[Any],
    c_vo: Sequence[Any],
    c_anc_t: np.ndarray | None,
    c_anc_sz: np.ndarray | None,
    span_m: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """桥接同一观战轨迹内部的短时断档 保持轨迹点与帧上下文一一对应"""
    if len(pts) < 2 or len(ctx) != len(pts) or len(chunk_idxs) != len(pts):
        return pts, ctx
    out_pts: list[dict[str, Any]] = []
    out_ctx: list[dict[str, Any]] = []
    for k in range(len(pts)):
        out_pts.append(pts[k])
        out_ctx.append(ctx[k])
        if k + 1 >= len(pts):
            break
        pa, pb = pts[k], pts[k + 1]
        ta, tb = float(pa["t"]), float(pb["t"])
        dt = tb - ta
        if not (0.4 < dt <= 20.0):
            continue
        xa, ya = float(pa["xy"][0]), float(pa["xy"][1])
        xb, yb = float(pb["xy"][0]), float(pb["xy"][1])
        dist_m = math.hypot(xb - xa, yb - ya) * span_m
        if dist_m / dt > 14.0:
            continue
        # 超过十二秒的桥接标为丢锁保持 避免伪装成短时平滑估算
        bridge_state = "estimated" if dt <= 12.0 else "lost_hold"
        ha = float(pa["heading_deg"]) if pa.get("heading_deg") is not None else None
        hb = float(pb["heading_deg"]) if pb.get("heading_deg") is not None else None
        ia, ib = chunk_idxs[k], chunk_idxs[k + 1]

        def _make_est(t_val: float, slot_idx: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
            u = max(0.0, min(1.0, (t_val - ta) / dt))
            ix = xa + (xb - xa) * u
            iy = ya + (yb - ya) * u
            hdg_est = _interp_heading_deg(ha, hb, u)
            mm160 = None
            mm96 = None
            if slot_idx is not None:
                mm160 = chunk[slot_idx].get("mm_bgr_160")
                mm96 = chunk[slot_idx].get("mm_bgr_96")
                raw_h = c_hdgs[slot_idx] if c_hdgs[slot_idx] is not None else getattr(c_vo[slot_idx], "heading_deg", None)
                if raw_h is not None:
                    hdg_est = float(raw_h)
            sz_est = float(np.interp(t_val, c_anc_t, c_anc_sz)) if (c_anc_t is not None and c_anc_sz is not None) else None
            hdg_round = round(float(hdg_est), 1) if hdg_est is not None else None
            return (
                {
                    "t": round(t_val, 3),
                    "xy": [round(ix, 4), round(iy, 4)],
                    "state": bridge_state,
                    "heading_deg": hdg_round,
                    "conf": 0.0,
                },
                {
                    "t": round(t_val, 3),
                    "mm_bgr_160": mm160,
                    "mm_bgr_96": mm96,
                    "sz4k": sz_est,
                    "heading_deg": float(hdg_est) if hdg_est is not None else None,
                },
            )

        # 仅在真实丢帧或间隔超过常规两秒步长时才插入桥接点 避免把正常两秒锁定帧污染成估算态
        mid_slots = [idx_m for idx_m in range(ia + 1, ib) if ta < float(c_ts[idx_m]) < tb]
        if mid_slots:
            prev_t = ta
            for idx_m in mid_slots:
                tm = float(c_ts[idx_m])
                if tm - prev_t > 2.6:
                    steps = max(2, int(round((tm - prev_t) / 2.0)))
                    for s_i in range(1, steps):
                        ep, ec = _make_est(prev_t + (tm - prev_t) * (s_i / steps), None)
                        out_pts.append(ep)
                        out_ctx.append(ec)
                ep, ec = _make_est(tm, idx_m)
                out_pts.append(ep)
                out_ctx.append(ec)
                prev_t = tm
            if tb - prev_t > 2.6:
                steps = max(2, int(round((tb - prev_t) / 2.0)))
                for s_i in range(1, steps):
                    ep, ec = _make_est(prev_t + (tb - prev_t) * (s_i / steps), None)
                    out_pts.append(ep)
                    out_ctx.append(ec)
        elif dt > 2.6:
            steps = max(2, int(round(dt / 2.0)))
            for s_i in range(1, steps):
                ep, ec = _make_est(ta + dt * (s_i / steps), None)
                out_pts.append(ep)
                out_ctx.append(ec)
    return out_pts, out_ctx


def build_spectate_tracks(
    spectate_mm_slots: Sequence[dict[str, Any]],
    *,
    atlas_ref: Any,
    map_calib: dict[str, Any] | None,
    minimap_rotate: bool | None = None,
    legend_names: dict[str, str] | None = None,
    mod: Any = None,
    out_frame_ctx: dict[int, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """三层防瞬移子段隔离配准 输出观战轨迹列表与供安全区重建的高置信观测"""
    if not spectate_mm_slots or atlas_ref is None or map_calib is None:
        return [], []
    if mod is None:
        mod = try_load_map_register()
    if mod is None:
        return [], []
    mosaic_fn = getattr(mod, "register_vo_mosaic_to_map", None)
    fuse_fn = getattr(mod, "fuse_vo_and_anchors", None)
    if not callable(mosaic_fn) or not callable(fuse_fn):
        return [], []

    prior_px4k_per_px96 = float(map_calib.get("atlas_px4k_per_minimap_px96") or 8.64583)
    prior_norm_per_px96 = prior_px4k_per_px96 / 4096.0
    max_step_px = 0.12 / max(prior_norm_per_px96, 1e-6)
    max_xy_jump = 0.12
    span_m = float(map_calib.get("span_meters") or 2288.84)

    runs = _split_semantic_spectate_runs(spectate_mm_slots)
    tracks: list[dict[str, Any]] = []
    aux_obs: list[dict[str, Any]] = []
    track_id = 0
    subseg_id = 1000

    for leg_key, leg_zh_raw, run_items in runs:
        if len(run_items) < 2:
            continue
        run_frames = [it["frame_96"] for it in run_items]
        run_ts = [float(it["t"]) for it in run_items]
        run_segs = [subseg_id] * len(run_items)
        run_hdgs = [it.get("heading_deg") for it in run_items]
        run_vo = minimap_vo.estimate_trajectory_odometry(
            run_frames,
            run_ts,
            run_segs,
            headings_deg=run_hdgs,
            minimap_rotate=minimap_rotate,
        )
        chunks = _split_vo_teleport_chunks(run_items, run_vo, max_step_px=max_step_px)
        leg_zh = (legend_names.get(leg_key) if (legend_names and leg_key) else None) or leg_zh_raw or "队友"

        for chunk in chunks:
            if len(chunk) < 2:
                continue
            subseg_id += 1
            c_frames = [it["frame_96"] for it in chunk]
            c_ts = [float(it["t"]) for it in chunk]
            c_segs = [subseg_id] * len(chunk)
            c_hdgs = [it.get("heading_deg") for it in chunk]
            # 第三层隔离配准 独立重算里程计并禁止跨子段桥接或借用自身锚点
            c_vo = minimap_vo.estimate_trajectory_odometry(
                c_frames,
                c_ts,
                c_segs,
                headings_deg=c_hdgs,
                minimap_rotate=minimap_rotate,
            )
            eff_rot = minimap_rotate
            if eff_rot is None:
                eff_rot = next((st.minimap_rotate for st in c_vo if getattr(st, "minimap_rotate", None) is not None), None)
            m_kwargs: dict[str, Any] = {"max_anchors": 8}
            try:
                params = inspect.signature(mosaic_fn).parameters
                if "headings_deg" in params:
                    m_kwargs["headings_deg"] = c_hdgs
                if "minimap_rotate" in params:
                    m_kwargs["minimap_rotate"] = eff_rot
            except (TypeError, ValueError):
                pass
            c_anchors = list(mosaic_fn(c_frames, c_vo, atlas_ref, map_calib, **m_kwargs) or [])
            c_fused = list(fuse_fn(c_vo, c_anchors, map_calib) or [])
            if not c_fused:
                continue
            c_anc_pairs = sorted(
                (float(a.t), float(a.sz4k))
                for a in c_anchors
                if getattr(a, "sz4k", None) is not None and float(a.sz4k) > 200.0
            )
            c_anc_t = np.array([p[0] for p in c_anc_pairs], dtype=np.float64) if c_anc_pairs else None
            c_anc_sz = np.array([p[1] for p in c_anc_pairs], dtype=np.float64) if c_anc_pairs else None

            cur_pts: list[dict[str, Any]] = []
            cur_ctx: list[dict[str, Any]] = []
            cur_chunk_idxs: list[int] = []
            cur_aux: list[dict[str, Any]] = []
            prev_xy: tuple[float, float] | None = None
            prev_t = -1e9

            def _flush_track() -> None:
                nonlocal track_id, cur_pts, cur_ctx, cur_chunk_idxs, cur_aux
                if len(cur_pts) >= 2:
                    br_pts, br_ctx = _bridge_spectate_track_gaps(
                        cur_pts,
                        cur_ctx,
                        cur_chunk_idxs,
                        chunk,
                        c_ts,
                        c_hdgs,
                        c_vo,
                        c_anc_t,
                        c_anc_sz,
                        span_m,
                    )
                    tid = track_id
                    tracks.append(
                        {
                            "track_id": tid,
                            "t_start": round(float(br_pts[0]["t"]), 3),
                            "t_end": round(float(br_pts[-1]["t"]), 3),
                            "legend": leg_key,
                            "legend_zh": leg_zh,
                            "points": br_pts,
                        }
                    )
                    if out_frame_ctx is not None:
                        out_frame_ctx[tid] = br_ctx
                    track_id += 1
                    aux_obs.extend(cur_aux)
                cur_pts = []
                cur_ctx = []
                cur_chunk_idxs = []
                cur_aux = []

            for idx_p, pt in enumerate(c_fused):
                xy = _obj_field(pt, "minimap_xy") or _obj_field(pt, "xy")
                st_name = str(_obj_field(pt, "minimap_state") or _obj_field(pt, "state") or "lost")
                conf_v = float(_obj_field(pt, "minimap_conf") or _obj_field(pt, "conf") or 0.0)
                if xy is None or len(xy) < 2 or st_name in ("lost", "skydive"):
                    prev_xy = None
                    continue
                fx, fy = float(xy[0]), float(xy[1])
                ft = float(c_ts[idx_p])
                if prev_xy is not None and (ft - prev_t) <= 2.5 and math.hypot(fx - prev_xy[0], fy - prev_xy[1]) > max_xy_jump:
                    _flush_track()
                prev_xy = (fx, fy)
                prev_t = ft
                hdg_v = c_hdgs[idx_p] if c_hdgs[idx_p] is not None else getattr(c_vo[idx_p], "heading_deg", None)
                sz4k_val = float(np.interp(ft, c_anc_t, c_anc_sz)) if (c_anc_t is not None and c_anc_sz is not None) else None
                cur_pts.append(
                    {
                        "t": round(ft, 3),
                        "xy": [round(fx, 4), round(fy, 4)],
                        "state": st_name,
                        "heading_deg": round(float(hdg_v), 1) if hdg_v is not None else None,
                        "conf": round(conf_v, 4),
                    }
                )
                cur_ctx.append(
                    {
                        "t": round(ft, 3),
                        "mm_bgr_160": chunk[idx_p].get("mm_bgr_160"),
                        "mm_bgr_96": chunk[idx_p].get("mm_bgr_96"),
                        "sz4k": sz4k_val,
                        "heading_deg": float(hdg_v) if hdg_v is not None else None,
                    }
                )
                cur_chunk_idxs.append(idx_p)
                if st_name == "locked" or conf_v >= 0.45:
                    aux_item: dict[str, Any] = {
                        "t": ft,
                        "frame_96": c_frames[idx_p],
                        "xy": (fx, fy),
                        "ring_phase": chunk[idx_p].get("ring_phase"),
                        "heading_deg": float(hdg_v) if hdg_v is not None else None,
                        "conf": conf_v,
                    }
                    if sz4k_val is not None:
                        aux_item["sz4k"] = sz4k_val
                    cur_aux.append(aux_item)
            _flush_track()

    return tracks, aux_obs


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
    spectate_mm_slots: Sequence[dict[str, Any]] | None = None,
    legend_names: dict[str, str] | None = None,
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
    spectate_fm_objs: list[Any] = []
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
            is_spec_fm = bool(fm.get("is_spectating"))
            ext_kwargs: dict[str, Any] = {}
            if not is_spec_fm and "nearby_minimap_96" in ext_params:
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
                # 若落在轮次切换边界八秒内 交由大地图锚点按实测半径自动吸附精确圈号
                near_boundary = any(abs(t_fm - float(rw.t_end)) <= 8.0 for rw in ring_windows)
                if rp_fm is not None and not near_boundary:
                    ext_kwargs["ring_phase"] = rp_fm
            anc = extract_fn(img_data, t_fm, seg_fm, atlas_ref, map_calib, **ext_kwargs)
            if anc is None:
                continue
            if is_spec_fm:
                s_anc = _serialize_anchor(anc)
                if s_anc is None or not isinstance(s_anc.get("safe_zone"), dict):
                    continue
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
                s_anc["player_xy"] = None
                s_anc["teammates_xy"] = None
                s_anc["source"] = "fullmap_spectate"
                s_anc["is_spectating"] = True
                serialized_anchors.append(s_anc)
                if hasattr(anc, "viewport_norm"):
                    spectate_fm_objs.append(anc)
                continue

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

    spectate_tracks: list[dict[str, Any]] = []
    spectate_aux_obs: list[dict[str, Any]] = []
    spec_ctx: dict[int, list[dict[str, Any]]] = {}
    if spectate_mm_slots:
        spectate_tracks, spectate_aux_obs = build_spectate_tracks(
            spectate_mm_slots,
            atlas_ref=atlas_ref,
            map_calib=map_calib,
            minimap_rotate=eff_rotate,
            legend_names=legend_names,
            mod=mod,
            out_frame_ctx=spec_ctx,
        )
    if out_meta is not None:
        out_meta["spectate_tracks"] = spectate_tracks
        out_meta["spectate_frame_ctx"] = spec_ctx

    fuse_fn = getattr(mod, "fuse_vo_and_anchors", None)
    track_points: list[dict[str, Any]] = []
    eff_skydive_mask = _classify_true_skydive_mask(vo_steps, skydive_mask)
    if vo_steps and callable(fuse_fn):
        fused = list(fuse_fn(vo_steps, all_anchors, map_calib, skydive_mask=eff_skydive_mask) or [])

        # 联合自身与观战高置信小地图观测重建缺失轮次安全区 不覆盖已有大地图真圈
        recon_fn = getattr(mod, "reconstruct_safe_zones_from_minimap", None)
        attach_fn = getattr(mod, "attach_safe_zones_to_track", None)
        if (
            fused
            and ring_windows
            and frames_96
            and callable(recon_fn)
            and hasattr(fused[0], "minimap_xy")
        ):
            fm_objs = [a for a in raw_anchors if hasattr(a, "viewport_norm")] + spectate_fm_objs
            ma_objs = [a for a in mosaic_anchors if hasattr(a, "sz4k")]
            recon_kwargs: dict[str, Any] = {
                "ring_windows": ring_windows,
                "anchors": ma_objs,
                "fullmap_anchors": fm_objs,
                "headings_deg": headings_deg,
                "minimap_rotate": eff_rotate,
            }
            if spectate_aux_obs:
                try:
                    if "aux_track_obs" in inspect.signature(recon_fn).parameters:
                        recon_kwargs["aux_track_obs"] = spectate_aux_obs
                except (TypeError, ValueError):
                    pass
            reconstructed = list(
                recon_fn(
                    frames_96,
                    fused,
                    vo_steps,
                    atlas_ref,
                    map_calib,
                    **recon_kwargs,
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

