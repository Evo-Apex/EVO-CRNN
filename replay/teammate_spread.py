"""热路径九十六像素小地图队友点即采即弃与赛后运动学标点剥离"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .atlas import MapAnchor, MapAtlasPyramid, MapTrackPoint, resolve_map_calib
from .minimap_vo import VoStep
from .vitals import SquadVitalsTick, _bgr_to_hue_deg, _circular_hue_median_deg, _hue_dist_deg

_BLOB_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_BLOB_YY48, _BLOB_XX48 = np.ogrid[:48, :48]
_BLOB_RR48 = np.hypot(_BLOB_XX48 - 23.5, _BLOB_YY48 - 23.5)
_BLOB_VALID_FIXED_48 = (_BLOB_RR48 >= 3.0) & (_BLOB_XX48 >= 1) & (_BLOB_XX48 < 47) & (_BLOB_YY48 >= 1) & (_BLOB_YY48 < 47)
_BLOB_SELF_CONE_48 = (np.abs(_BLOB_XX48 - 23.5) <= 2.6) & (_BLOB_YY48 >= 18.5) & (_BLOB_YY48 <= 24.5)
_BLOB_VALID_ROT_48 = (_BLOB_RR48 >= 3.2) & (_BLOB_RR48 <= 21.8) & (~_BLOB_SELF_CONE_48)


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


def extract_minimap_teammate_blobs_96(
    mm_bgr_96: np.ndarray,
    *,
    is_rot: bool = False,
    top_k: int = 10,
) -> list[MinimapBlob]:
    """热路径在彩色转灰度丢弃前极速提取小地图高彩度队友候选点并标记贴边越界"""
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
        clamped = (abs(dx) >= 40.5 or abs(dy) >= 40.5) if (not is_rot) else (math.hypot(dx, dy) >= 35.0)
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
    """在世界坐标系追踪移动队友 联合双坐标系运动学剥离静止标点与屏幕水印"""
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
