"""里程计与绝对锚点不确定度加权融合及有界二维相似闭合"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .atlas import FullMapAnchor, MapAnchor, MapTrackPoint, resolve_map_calib
from .minimap_register import _normalize_anchor_list, _prune_outlier_anchors
from .minimap_vo import VoStep


def fuse_vo_and_anchors(
    vo_steps: Sequence[VoStep],
    anchors: Sequence[MapAnchor | FullMapAnchor],
    map_calib: dict[str, Any] | None = None,
    *,
    skydive_mask: Sequence[bool] | None = None,
) -> list[MapTrackPoint]:
    """将相对里程计与绝对锚点做不确定度加权融合及有界二维相似闭合 输出四态绝对轨迹"""
    n = len(vo_steps)
    if n == 0:
        return []
    entry = resolve_map_calib(map_calib)
    prior_px4k_per_px96 = float(entry.get("atlas_px4k_per_minimap_px96") or 8.64583)
    prior_norm_per_px96 = prior_px4k_per_px96 / 4096.0

    norm_anchors = _normalize_anchor_list(anchors, vo_steps)
    anchors_by_seg: dict[int, list[MapAnchor]] = {}
    for a in norm_anchors:
        anchors_by_seg.setdefault(a.segment_id, []).append(a)

    sz_by_seg: dict[int, list[tuple[float, dict[str, float]]]] = {}
    for raw_a in anchors:
        sz = raw_a.safe_zone
        if sz is not None:
            sz_by_seg.setdefault(int(raw_a.segment_id), []).append((float(raw_a.t), sz))

    def lookup_observed_safe_zone(seg_id: int, t_val: float) -> dict[str, float] | None:
        obs = sz_by_seg.get(seg_id)
        if not obs:
            return None
        best_t, best_sz = min(obs, key=lambda r: abs(r[0] - t_val))
        return best_sz if abs(best_t - t_val) <= 180.0 else None

    out: list[MapTrackPoint | None] = [None] * n
    by_seg: dict[int, list[int]] = {}
    for i, st in enumerate(vo_steps):
        by_seg.setdefault(int(st.segment_id), []).append(i)

    for seg_id, idxs in by_seg.items():
        seg_a = [a for a in anchors_by_seg.get(seg_id, []) if a.frame_idx is not None]
        dedup_a: dict[int, MapAnchor] = {}
        for a in seg_a:
            fi = int(a.frame_idx)
            prev = dedup_a.get(fi)
            if prev is None or (
                a.source == "fullmap_m" and prev.source != "fullmap_m" and a.conf >= 0.65
            ) or (
                not (prev.source == "fullmap_m" and a.source != "fullmap_m" and prev.conf >= 0.65)
                and a.conf > prev.conf
            ):
                dedup_a[fi] = a
        ordered_a = sorted(dedup_a.values(), key=lambda a: int(a.frame_idx))
        # 融合前执行单段一致度裁剪 拦截混入的离群低置信大地图锚点拉偏轨迹
        if len(ordered_a) >= 3:
            ordered_a = _prune_outlier_anchors(ordered_a, vo_steps, prior_norm_per_px96)
            ordered_a.sort(key=lambda a: int(a.frame_idx))

        if not ordered_a:
            for i in idxs:
                is_sky = bool(skydive_mask is not None and i < len(skydive_mask) and skydive_mask[i])
                out[i] = MapTrackPoint(
                    t=float(vo_steps[i].t),
                    segment_id=seg_id,
                    minimap_xy=None,
                    minimap_conf=0.0,
                    minimap_state="skydive" if is_sky else "lost",
                    safe_zone=lookup_observed_safe_zone(seg_id, float(vo_steps[i].t)),
                )
            continue

        sz_vals = [a.sz4k for a in ordered_a if a.sz4k is not None and a.sz4k > 200.0]
        seg_scale = (float(np.median(sz_vals)) / 96.0 / 4096.0) if sz_vals else prior_norm_per_px96
        pair_scales: list[float] = []
        for a0, a1 in zip(ordered_a[:-1], ordered_a[1:]):
            i0, i1 = int(a0.frame_idx), int(a1.frame_idx)
            if i1 <= i0:
                continue
            d_vo = math.hypot(vo_steps[i1].cum_x_px - vo_steps[i0].cum_x_px, vo_steps[i1].cum_y_px - vo_steps[i0].cum_y_px)
            d_map = math.hypot(a1.xy[0] - a0.xy[0], a1.xy[1] - a0.xy[1])
            if d_vo >= 10.0 and d_map >= 0.008:
                sc = d_map / d_vo
                if 0.40 * prior_norm_per_px96 <= sc <= 1.80 * prior_norm_per_px96:
                    pair_scales.append(sc)
        if pair_scales:
            seg_scale = float(np.median(pair_scales))

        pos_in_seg = {fi: k for k, fi in enumerate(idxs)}
        m = len(idxs)
        step_unc = np.ones(m, dtype=np.float64)
        for k in range(1, m):
            st = vo_steps[idxs[k]]
            # 同时识别固定北 静止短路与旋转刚体光流 保证高质量步进享有高权重
            if st.state == "locked" and st.method in ("lk_ransac", "lk_rigid", "stationary"):
                step_unc[k] = 1.0
            elif st.state == "locked":
                step_unc[k] = 2.8
            elif st.state == "lost":
                step_unc[k] = 10.0
            else:
                step_unc[k] = 4.0

        est_xy: list[tuple[float, float] | None] = [None] * m
        est_conf = np.zeros(m, dtype=np.float64)
        est_state: list[str] = ["lost"] * m

        a_k_list = [pos_in_seg[int(a.frame_idx)] for a in ordered_a if int(a.frame_idx) in pos_in_seg]
        a_objs = [a for a in ordered_a if int(a.frame_idx) in pos_in_seg]

        for a_idx in range(len(a_objs) - 1):
            k0, k1 = a_k_list[a_idx], a_k_list[a_idx + 1]
            a0, a1 = a_objs[a_idx], a_objs[a_idx + 1]
            i0, i1 = idxs[k0], idxs[k1]
            d_vo = math.hypot(vo_steps[i1].cum_x_px - vo_steps[i0].cum_x_px, vo_steps[i1].cum_y_px - vo_steps[i0].cum_y_px)
            d_map = math.hypot(a1.xy[0] - a0.xy[0], a1.xy[1] - a0.xy[1])
            loc_scale = seg_scale
            if a0.sz4k and a1.sz4k:
                loc_scale = (0.5 * (a0.sz4k + a1.sz4k)) / 96.0 / 4096.0
            elif d_vo >= 12.0 and d_map >= 0.010:
                sc_c = d_map / d_vo
                if 0.35 * prior_norm_per_px96 <= sc_c <= 1.85 * prior_norm_per_px96:
                    loc_scale = sc_c

            dt_span = float(a1.t - a0.t)
            has_lost_inside = any(vo_steps[idxs[k0 + dk]].state == "lost" for dk in range(1, k1 - k0 + 1))
            # 识别跳伞塔或重力炮高速空中跨度 把误差集中摊给失锁空中帧 避免拉偏地面步行帧
            is_airborne_span = has_lost_inside and dt_span >= 4.0 and (d_map / max(dt_span, 1.0)) > 0.0062
            cum_u = np.zeros(k1 - k0 + 1, dtype=np.float64)
            for dk in range(1, k1 - k0 + 1):
                u_step = step_unc[k0 + dk]
                if is_airborne_span and vo_steps[idxs[k0 + dk]].state == "lost":
                    u_step = 25.0
                cum_u[dk] = cum_u[dk - 1] + u_step
            tot_u = max(float(cum_u[-1]), 1.0)

            fwd_x1 = a0.xy[0] + (vo_steps[i1].cum_x_px - vo_steps[i0].cum_x_px) * loc_scale
            fwd_y1 = a0.xy[1] + (vo_steps[i1].cum_y_px - vo_steps[i0].cum_y_px) * loc_scale
            err_x = a1.xy[0] - fwd_x1
            err_y = a1.xy[1] - fwd_y1
            closure_err = math.hypot(err_x, err_y)

            # 对无失锁连续跨度施加有界二维相似微调 削平旋转模式两锚点间的系统性角偏弧形漂移
            ca_s, sa_s, sc_s = 1.0, 0.0, loc_scale
            if (not has_lost_inside) and dt_span >= 8.0 and d_vo >= 12.0 and d_map >= 0.012:
                dvx_s = vo_steps[i1].cum_x_px - vo_steps[i0].cum_x_px
                dvy_s = vo_steps[i1].cum_y_px - vo_steps[i0].cum_y_px
                dmx_s = a1.xy[0] - a0.xy[0]
                dmy_s = a1.xy[1] - a0.xy[1]
                d_ang = math.atan2(
                    math.sin(math.atan2(dmy_s, dmx_s) - math.atan2(dvy_s, dvx_s)),
                    math.cos(math.atan2(dmy_s, dmx_s) - math.atan2(dvy_s, dvx_s)),
                )
                max_rad = math.radians(4.5)
                d_ang_c = max(-max_rad, min(max_rad, d_ang))
                sc_ratio = float(np.clip(d_map / max(d_vo * loc_scale, 1e-6), 0.85, 1.15))
                cand_sc = loc_scale * sc_ratio
                cand_ca, cand_sa = math.cos(d_ang_c), math.sin(d_ang_c)
                sim_end_x = a0.xy[0] + (cand_ca * dvx_s - cand_sa * dvy_s) * cand_sc
                sim_end_y = a0.xy[1] + (cand_sa * dvx_s + cand_ca * dvy_s) * cand_sc
                sim_err_x = a1.xy[0] - sim_end_x
                sim_err_y = a1.xy[1] - sim_end_y
                if math.hypot(sim_err_x, sim_err_y) < closure_err * 0.92:
                    ca_s, sa_s, sc_s = cand_ca, cand_sa, cand_sc
                    err_x, err_y = sim_err_x, sim_err_y

            for dk in range(0, k1 - k0 + 1):
                k = k0 + dk
                gi = idxs[k]
                w_frac = float(cum_u[dk] / tot_u)
                vx_k = vo_steps[gi].cum_x_px - vo_steps[i0].cum_x_px
                vy_k = vo_steps[gi].cum_y_px - vo_steps[i0].cum_y_px
                px = a0.xy[0] + (ca_s * vx_k - sa_s * vy_k) * sc_s + w_frac * err_x
                py = a0.xy[1] + (sa_s * vx_k + ca_s * vy_k) * sc_s + w_frac * err_y
                est_xy[k] = (float(np.clip(px, 0.0, 1.0)), float(np.clip(py, 0.0, 1.0)))

                dt_near = min(abs(vo_steps[gi].t - a0.t), abs(vo_steps[gi].t - a1.t))
                base_c = min(a0.conf, a1.conf) * math.exp(-dt_near / 160.0) * math.exp(-closure_err / 0.08)
                est_conf[k] = float(np.clip(base_c, 0.15, 0.99))
                if vo_steps[gi].state in ("locked", "init") and dt_near <= 95.0 and closure_err <= 0.065:
                    est_state[k] = "locked"
                else:
                    est_state[k] = "estimated"

        first_k, first_a = a_k_list[0], a_objs[0]
        first_i = idxs[first_k]
        first_scale = (first_a.sz4k / 96.0 / 4096.0) if first_a.sz4k else seg_scale
        if est_xy[first_k] is None:
            est_xy[first_k] = (float(np.clip(first_a.xy[0], 0.0, 1.0)), float(np.clip(first_a.xy[1], 0.0, 1.0)))
            est_conf[first_k] = float(np.clip(first_a.conf, 0.2, 0.99))
            est_state[first_k] = "locked"

        lost_run = 0
        for k in range(first_k - 1, -1, -1):
            gi = idxs[k]
            is_sky = bool(skydive_mask is not None and gi < len(skydive_mask) and skydive_mask[gi])
            if is_sky:
                # 遇跳伞或无小地图帧即刻截断向回外推 严防开局跳伞段拉出跨图飞线
                break
            dt_edge = abs(first_a.t - vo_steps[gi].t)
            lost_run = 0 if vo_steps[gi].state in ("locked", "init") else (lost_run + 1)
            # 收紧段首无锚开环外推至三十五秒内 削减落地初段尺度过渡误差
            if dt_edge > 35.0 or lost_run > 15:
                break
            px = first_a.xy[0] + (vo_steps[gi].cum_x_px - vo_steps[first_i].cum_x_px) * first_scale
            py = first_a.xy[1] + (vo_steps[gi].cum_y_px - vo_steps[first_i].cum_y_px) * first_scale
            # 外推坐标越过合法画布安全边界时立即截断 严禁硬夹到地图零边界拉出假直线
            if not (0.01 <= px <= 0.99 and 0.01 <= py <= 0.99):
                break
            est_xy[k] = (float(px), float(py))
            est_conf[k] = float(np.clip(first_a.conf * math.exp(-dt_edge / 90.0), 0.15, 0.95))
            est_state[k] = "locked" if (dt_edge <= 30.0 and vo_steps[gi].state in ("locked", "init")) else "estimated"

        last_k, last_a = a_k_list[-1], a_objs[-1]
        last_i = idxs[last_k]
        last_scale = (last_a.sz4k / 96.0 / 4096.0) if last_a.sz4k else seg_scale
        lost_run = 0
        for k in range(last_k + 1, m):
            gi = idxs[k]
            is_sky = bool(skydive_mask is not None and gi < len(skydive_mask) and skydive_mask[gi])
            if is_sky:
                # 遇跳伞或无小地图帧即刻截断向前外推 避免无小地图空窗期编造坐标
                break
            dt_edge = abs(vo_steps[gi].t - last_a.t)
            lost_run = 0 if vo_steps[gi].state in ("locked", "init") else (lost_run + 1)
            # 收紧段尾无锚开环外推至三十五秒内 避免无锚尾段持续发散
            if dt_edge > 35.0 or lost_run > 15:
                break
            px = last_a.xy[0] + (vo_steps[gi].cum_x_px - vo_steps[last_i].cum_x_px) * last_scale
            py = last_a.xy[1] + (vo_steps[gi].cum_y_px - vo_steps[last_i].cum_y_px) * last_scale
            # 向前外推越界即刻终止 防止残缺尾帧贴边拖尾
            if not (0.01 <= px <= 0.99 and 0.01 <= py <= 0.99):
                break
            est_xy[k] = (float(px), float(py))
            est_conf[k] = float(np.clip(last_a.conf * math.exp(-dt_edge / 90.0), 0.15, 0.95))
            est_state[k] = "locked" if (dt_edge <= 30.0 and vo_steps[gi].state in ("locked", "init")) else "estimated"

        for k, gi in enumerate(idxs):
            is_sky = bool(skydive_mask is not None and gi < len(skydive_mask) and skydive_mask[gi])
            st_lbl = "skydive" if is_sky else est_state[k]
            # 跳伞与失锁态一律诚实输出空坐标与零置信度 绝不保留外推伪坐标
            xy_out = est_xy[k] if st_lbl not in ("lost", "skydive") else None
            conf_out = round(float(est_conf[k]), 4) if xy_out is not None else 0.0
            if xy_out is not None:
                xy_out = (round(xy_out[0], 5), round(xy_out[1], 5))
            out[gi] = MapTrackPoint(
                t=float(vo_steps[gi].t),
                segment_id=seg_id,
                minimap_xy=xy_out,
                minimap_conf=conf_out,
                minimap_state=st_lbl,
                safe_zone=lookup_observed_safe_zone(seg_id, float(vo_steps[gi].t)),
            )

    return [p for p in out if p is not None]
