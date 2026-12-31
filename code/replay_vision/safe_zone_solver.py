"""缩圈轮次切分与全程零大地图键安全区弧线引导线联合重建"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .atlas import (
    FullMapAnchor,
    MapAnchor,
    MapAtlasPyramid,
    MapTrackPoint,
    ReconstructedSafeZone,
    RingWindow,
    _decode_minimap_keep_mode,
    _derotate_any_96,
    _is_color_frame_fast,
    get_known_ring_radii_norm,
    resolve_map_calib,
)
from .minimap_vo import VoStep

_GUIDE_ANGLES_DEG = np.arange(0, 360, 2, dtype=np.float32)
_GUIDE_ANGLES_RAD = np.deg2rad(_GUIDE_ANGLES_DEG)
_GUIDE_RS = np.arange(10, 39, dtype=np.float32)
_GUIDE_XS_POL = np.rint(47.5 + _GUIDE_RS[None, :] * np.sin(_GUIDE_ANGLES_RAD)[:, None]).astype(np.int32)
_GUIDE_YS_POL = np.rint(47.5 - _GUIDE_RS[None, :] * np.cos(_GUIDE_ANGLES_RAD)[:, None]).astype(np.int32)


def infer_ring_windows_from_clock(
    t_secs: Sequence[float],
    ring_clock_secs: Sequence[int | None],
    ring_closings: Sequence[bool | None],
    *,
    ring_phases: Sequence[int | None] | None = None,
    min_round_duration_sec: float = 20.0,
) -> list[RingWindow]:
    """根据解算后的缩圈时钟与圈号切分各轮时间窗并过滤中段状态闪烁"""
    n = min(len(t_secs), len(ring_clock_secs), len(ring_closings))
    if n < 2:
        return []

    raw_segs: list[dict[str, Any]] = []
    cur_start = float(t_secs[0])
    cur_close: float | None = None
    cur_phases: list[int] = []
    cur_max_wait = 0
    cur_max_close = 0
    in_closing = False
    last_valid_t = cur_start
    last_clk: int | None = None
    close_streak = 0
    wait_streak = 0

    def _flush_seg(t_end: float) -> None:
        if t_end - cur_start >= min_round_duration_sec:
            raw_segs.append(
                {
                    "t_start": cur_start,
                    "t_close": cur_close,
                    "t_end": t_end,
                    "phases": list(cur_phases),
                    "max_wait": cur_max_wait,
                    "max_close": cur_max_close,
                }
            )

    for i in range(n):
        t = float(t_secs[i])
        clk = ring_clock_secs[i]
        raw_cl = ring_closings[i]
        ph = ring_phases[i] if (ring_phases is not None and i < len(ring_phases)) else None

        # 空值帧跳过连续计数 缩圈中段时钟持续递减时的短暂掉检不误拆轮次
        if raw_cl is None:
            if ph is not None and 1 <= int(ph) <= 6:
                cur_phases.append(int(ph))
            if clk is not None:
                if in_closing:
                    cur_max_close = max(cur_max_close, int(clk))
                else:
                    cur_max_wait = max(cur_max_wait, int(clk))
                last_clk = int(clk)
            last_valid_t = t
            continue

        closing = bool(raw_cl)
        if closing:
            close_streak += 1
            wait_streak = 0
        else:
            wait_streak += 1
            close_streak = 0

        mid_shrink_flicker = (
            in_closing
            and (not closing)
            and wait_streak < 6
            and clk is not None
            and last_clk is not None
            and last_clk > 15
            and int(clk) <= int(last_clk) + 2
        )
        # 检测到缩圈态稳定切回等待态 或时钟大幅向上回跳时 开启新一轮安全区窗口
        switched_after_close = in_closing and (not closing) and wait_streak >= 2 and (not mid_shrink_flicker)
        jumped_up_wait = (
            (not closing)
            and (not in_closing)
            and clk is not None
            and last_clk is not None
            and (clk - last_clk) >= 35
            and (t - cur_start) >= 60.0
        )
        if switched_after_close or jumped_up_wait:
            _flush_seg(last_valid_t)
            cur_start = t
            cur_close = None
            cur_phases = []
            cur_max_wait = 0
            cur_max_close = 0
            in_closing = False

        if closing and close_streak >= 2:
            if not in_closing:
                in_closing = True
                cur_close = t

        if ph is not None and 1 <= int(ph) <= 6:
            cur_phases.append(int(ph))
        if clk is not None:
            if in_closing or closing:
                cur_max_close = max(cur_max_close, int(clk))
            else:
                cur_max_wait = max(cur_max_wait, int(clk))
            last_clk = int(clk)
        last_valid_t = t

    _flush_seg(float(t_secs[n - 1]))
    if not raw_segs:
        return []

    # 优先采纳各段实测圈号众数 缺失时按首轮缩圈时长先验或顺次递增锚定
    anchored_idx: list[int | None] = []
    for seg in raw_segs:
        phs = seg["phases"]
        if phs:
            vals, counts = np.unique(phs, return_counts=True)
            anchored_idx.append(int(vals[int(np.argmax(counts))]))
        else:
            anchored_idx.append(None)

    if all(v is None for v in anchored_idx):
        # 仅当首段具备清晰 R1 指纹或紧接开局时才从第 1 轮顺排 否则诚实跳过不猜测
        s0 = raw_segs[0]
        is_r1_like = s0["max_close"] >= 165 or s0["t_start"] <= 150.0 or (s0["max_wait"] >= 110 and len(raw_segs) >= 2)
        if not is_r1_like:
            return []
        base_r = 1
        out_w: list[RingWindow] = []
        for idx_s, seg in enumerate(raw_segs):
            rnd = base_r + idx_s
            if rnd <= 6:
                out_w.append(RingWindow(rnd, seg["t_start"], seg["t_close"], seg["t_end"]))
        return out_w

    # 以最高置信的已锚定段为基准向前后单调顺推补齐相邻轮次
    first_k = next(k for k, v in enumerate(anchored_idx) if v is not None)
    base_offset = int(anchored_idx[first_k]) - first_k
    out_w = []
    prev_rnd = 0
    for k, seg in enumerate(raw_segs):
        rnd = int(anchored_idx[k]) if anchored_idx[k] is not None else (base_offset + k)
        if rnd <= prev_rnd:
            rnd = prev_rnd + 1
        if 1 <= rnd <= 6:
            out_w.append(RingWindow(rnd, seg["t_start"], seg["t_close"], seg["t_end"]))
            prev_rnd = rnd
    return out_w


def _sample_atlas_patch_96(
    pyr: MapAtlasPyramid,
    cx_n: float,
    cy_n: float,
    sz4k: float,
    *,
    need_bgr: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """按归一化坐标与视野尺度从底图采样对齐的九十六像素切片"""
    half_1024 = (sz4k / 4096.0) * 1024.0 * 0.5
    scale = (2.0 * half_1024) / 96.0
    mat = np.array(
        [[scale, 0.0, cx_n * 1024.0 - 47.5 * scale], [0.0, scale, cy_n * 1024.0 - 47.5 * scale]],
        dtype=np.float32,
    )
    ag = cv2.warpAffine(
        pyr.gray_1024,
        mat,
        (96, 96),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    ab = (
        cv2.warpAffine(
            pyr.bgr_1024,
            mat,
            (96, 96),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if need_bgr
        else None
    )
    return ag, ab


def detect_minimap_guide_ray(
    mm_img: np.ndarray,
    atlas_gray: np.ndarray,
    atlas_bgr: np.ndarray | None = None,
    *,
    is_rot: bool = False,
    heading_deg: float | None = None,
) -> tuple[float, float, float, np.ndarray]:
    """在底图差分小地图上通过极坐标积分检测橙白跑毒引导线方位角"""
    is_bgr = mm_img.ndim == 3 and atlas_bgr is not None
    mg = cv2.cvtColor(mm_img, cv2.COLOR_BGR2GRAY).astype(np.float32) if mm_img.ndim == 3 else mm_img.astype(np.float32)
    dg = mg - atlas_gray.astype(np.float32)
    base = float(np.percentile(dg[10:86, 10:86], 25))
    dg = dg - base
    if is_bgr:
        diff_bgr = mm_img.astype(np.float32) - atlas_bgr.astype(np.float32)
        pos_max = np.maximum(np.max(diff_bgr, axis=2) - base, 0.0)
        sig = 0.45 * np.maximum(dg, 0.0) + 0.55 * pos_max
    else:
        sig = np.maximum(dg, 0.0)

    pol = sig[_GUIDE_YS_POL, _GUIDE_XS_POL]
    # 双侧细脊响应要求中心同时显著高于左右六度邻域 彻底滤除圆盘阶跃边与水印色块
    ridge2 = np.minimum(pol - np.roll(pol, 3, axis=0), pol - np.roll(pol, -3, axis=0))
    r_long = ridge2[:, :25]
    r_short = ridge2[:, :13]
    sc_l = (
        np.maximum(np.median(r_long, axis=1), 0.0)
        * np.maximum(np.percentile(r_long, 25, axis=1), 0.0)
        * ((r_long >= 9.0).mean(axis=1) ** 1.5)
    )
    sc_s = (
        0.65
        * np.maximum(np.median(r_short, axis=1), 0.0)
        * np.maximum(np.percentile(r_short, 25, axis=1), 0.0)
        * ((r_short >= 11.0).mean(axis=1) ** 1.5)
    )
    sc = np.maximum(sc_l, sc_s)

    if is_rot and heading_deg is not None:
        for vc in ((heading_deg - 40.0) % 360.0, (heading_deg + 40.0) % 360.0):
            d_vc = np.abs(((_GUIDE_ANGLES_DEG - vc + 180.0) % 360.0) - 180.0)
            sc[d_vc <= 6.0] = 0.0

    idx = int(np.argmax(sc))
    best_s = float(sc[idx])
    s_m = float(sc[(idx - 1) % 180])
    s_p = float(sc[(idx + 1) % 180])
    denom = s_m - 2.0 * best_s + s_p
    delta_i = 0.5 * (s_m - s_p) / denom if abs(denom) > 1e-6 else 0.0
    ang_ref = ((idx + float(np.clip(delta_i, -0.5, 0.5))) * 2.0) % 360.0

    d_self = np.abs(((_GUIDE_ANGLES_DEG - _GUIDE_ANGLES_DEG[idx] + 180.0) % 360.0) - 180.0)
    sc_other = sc.copy()
    sc_other[d_self <= 16.0] = 0.0
    ratio = best_s / max(float(np.max(sc_other)), 1.0)
    return float(ang_ref), best_s, float(ratio), dg


def _extract_minimap_arc_votes(
    mm_img: np.ndarray,
    dg: np.ndarray,
    px_n: float,
    py_n: float,
    sz4k: float,
    r_norm: float,
    is_rot: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """从底图差分亮盘边缘提取安全区白弧像素并投射两自由度圆心投票"""
    npp = (sz4k / 4096.0) / 96.0
    r_px96 = r_norm / max(npp, 1e-6)
    if r_px96 < 22.0:
        dg_med = cv2.medianBlur(np.clip(dg + 128.0, 0, 255).astype(np.uint8), 3).astype(np.float32) - 128.0
        dg_sm = cv2.GaussianBlur(dg_med, (3, 3), 0.8)
        off_px = 3.0
    else:
        dg_med = cv2.medianBlur(np.clip(dg + 128.0, 0, 255).astype(np.uint8), 5).astype(np.float32) - 128.0
        dg_sm = cv2.GaussianBlur(dg_med, (5, 5), 1.1)
        off_px = 4.0

    gx = cv2.Sobel(dg_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dg_sm, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    yy, xx = np.ogrid[:96, :96]
    dc = np.hypot(xx - 47.5, yy - 47.5)
    valid = (xx >= 7) & (xx < 89) & (yy >= 7) & (yy < 89) & (dc >= 9.0)
    if is_rot:
        valid &= dc <= 41.0
    ys, xs = np.nonzero(valid & (gmag >= 22.0))
    if len(xs) < 10:
        return np.empty((0, 4), dtype=np.float32), dg_sm

    nx_u = gx[ys, xs] / (gmag[ys, xs] + 1e-6)
    ny_u = gy[ys, xs] / (gmag[ys, xs] + 1e-6)
    ix = np.clip(np.rint(xs + off_px * nx_u).astype(np.int32), 0, 95)
    iy = np.clip(np.rint(ys + off_px * ny_u).astype(np.int32), 0, 95)
    ox = np.clip(np.rint(xs - off_px * nx_u).astype(np.int32), 0, 95)
    oy = np.clip(np.rint(ys - off_px * ny_u).astype(np.int32), 0, 95)
    v_in = dg_sm[iy, ix]
    v_out = dg_sm[oy, ox]
    ok = (v_in - v_out >= 16.0) & (v_in >= 14.0) & (v_in <= 90.0) & (v_out <= 32.0)
    if mm_img.ndim == 3 and np.any(ok):
        # 彩色帧剔除高饱和橙红毒雾边界与彩色图标内缘 仅保留低饱和亮灰安全区圆弧
        is_storm_wall = (mm_img[oy, ox, 2].astype(np.float32) - mm_img[oy, ox, 0].astype(np.float32)) >= 42.0
        in_chroma = np.max(mm_img[iy, ix], axis=1).astype(np.float32) - np.min(mm_img[iy, ix], axis=1).astype(np.float32)
        ok &= (~is_storm_wall) & (in_chroma <= 45.0)
    if int(ok.sum()) < 8:
        return np.empty((0, 4), dtype=np.float32), dg_sm

    xs_k = xs[ok].astype(np.float32)
    ys_k = ys[ok].astype(np.float32)
    nx_k = nx_u[ok].astype(np.float32)
    ny_k = ny_u[ok].astype(np.float32)
    qx = px_n + (xs_k - 47.5) * npp
    qy = py_n + (ys_k - 47.5) * npp
    vx = qx + r_norm * nx_k
    vy = qy + r_norm * ny_k
    in_map = (vx >= 0.0) & (vx <= 1.0) & (vy >= 0.0) & (vy <= 1.0)
    if not np.any(in_map):
        return np.empty((0, 4), dtype=np.float32), dg_sm
    return np.stack([qx[in_map], qy[in_map], vx[in_map], vy[in_map]], axis=1).astype(np.float32), dg_sm


def _collect_round_obs_from_aux(
    aux_track_obs: Sequence[dict[str, Any]] | None,
    *,
    round_idx: int,
    t_lo: float,
    t_hi: float,
    pyr: MapAtlasPyramid,
    r_n: float,
    anc_t: np.ndarray,
    anc_sz: np.ndarray,
    default_sz4k: float,
    use_rot: bool,
    max_samples_per_round: int,
) -> tuple[list[tuple[float, float, float, float, float, float, float]], list[tuple[float, float, float, bool, float]], list[np.ndarray], list[tuple[float, float, float, np.ndarray, bool]]]:
    """从观战轨迹高置信小地图观测中提取白弧投票与引导线特征"""
    if not aux_track_obs:
        return [], [], [], []
    cands: list[dict[str, Any]] = []
    for obs in aux_track_obs:
        if not isinstance(obs, dict):
            continue
        t_v = obs.get("t")
        xy = obs.get("xy")
        fr = obs.get("frame_96")
        if t_v is None or fr is None or not isinstance(xy, (list, tuple)) or len(xy) < 2:
            continue
        tf = float(t_v)
        if not (t_lo <= tf <= t_hi):
            continue
        rp = obs.get("ring_phase")
        if rp is not None and int(rp) != int(round_idx):
            continue
        if use_rot and obs.get("heading_deg") is None:
            continue
        cands.append(obs)
    if len(cands) < 3:
        return [], [], [], []
    cands.sort(key=lambda o: float(o["t"]))
    if len(cands) > max_samples_per_round:
        edges = np.linspace(0, len(cands), max_samples_per_round + 1, dtype=int)
        picked: list[dict[str, Any]] = []
        for b in range(max_samples_per_round):
            chunk = cands[int(edges[b]) : int(edges[b + 1])]
            if not chunk:
                continue
            bgr_in_c = [o for o in chunk if _is_color_frame_fast(o["frame_96"])]
            picked.append(bgr_in_c[len(bgr_in_c) // 2] if bgr_in_c else chunk[len(chunk) // 2])
        cands = picked

    rays: list[tuple[float, float, float, float, float, float, float]] = []
    ray_series: list[tuple[float, float, float, bool, float]] = []
    arc_pts_list: list[np.ndarray] = []
    snaps: list[tuple[float, float, float, np.ndarray, bool]] = []
    for obs in cands:
        px, py = float(obs["xy"][0]), float(obs["xy"][1])
        tf = float(obs["t"])
        sz_opt = obs.get("sz4k")
        sz4k = float(sz_opt) if sz_opt else (float(np.interp(tf, anc_t, anc_sz)) if len(anc_t) else default_sz4k)
        mm, is_bgr = _decode_minimap_keep_mode(obs["frame_96"])
        if mm is None:
            continue
        hdg = float(obs["heading_deg"]) if (use_rot and obs.get("heading_deg") is not None) else None
        if use_rot:
            if hdg is None:
                continue
            mm = _derotate_any_96(mm, hdg)
        ag, ab = _sample_atlas_patch_96(pyr, px, py, sz4k, need_bgr=is_bgr)
        ang, sc, ratio, dg = detect_minimap_guide_ray(mm, ag, ab, is_rot=use_rot, heading_deg=hdg)
        thr_sc = 100.0 if is_bgr else 65.0
        has_ray = sc >= thr_sc and ratio >= 2.0
        ray_series.append((tf, px, py, has_ray, ang))
        if has_ray:
            rad = math.radians(ang)
            rays.append((px, py, math.sin(rad), -math.cos(rad), min(sc / 120.0, 5.0), ang, tf))
        pts4, dg_sm = _extract_minimap_arc_votes(mm, dg, px, py, sz4k, r_n, use_rot)
        if len(pts4):
            arc_pts_list.append(pts4)
        snaps.append((px, py, sz4k, dg_sm, use_rot))
    return rays, ray_series, arc_pts_list, snaps


def reconstruct_safe_zones_from_minimap(
    frames_96: Sequence[np.ndarray | bytes | bytearray | memoryview | None],
    track_points: Sequence[MapTrackPoint],
    vo_steps: Sequence[VoStep],
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid,
    map_calib: dict[str, Any] | None,
    *,
    ring_windows: Sequence[RingWindow],
    anchors: Sequence[MapAnchor] | None = None,
    fullmap_anchors: Sequence[FullMapAnchor] | None = None,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    max_samples_per_round: int = 48,
    aux_track_obs: Sequence[dict[str, Any]] | None = None,
) -> list[ReconstructedSafeZone]:
    """在全程不按大地图键条件下联合白弧投票与引导线约束重建各轮安全区"""
    n = min(len(frames_96), len(track_points), len(vo_steps))
    if n == 0 or not ring_windows:
        return []

    pyr = MapAtlasPyramid.from_image(map_atlas_bgr)
    entry = resolve_map_calib(map_calib)
    known_r = get_known_ring_radii_norm(entry)
    if not known_r:
        return []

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

    tiers_4k = list(entry.get("minimap_sz4k_tiers") or [664, 830])
    default_sz4k = float(tiers_4k[1] if len(tiers_4k) >= 2 else tiers_4k[0])
    anc_t = np.array([a.t for a in (anchors or []) if a.sz4k is not None and a.sz4k > 200.0], dtype=np.float64)
    anc_sz = np.array([a.sz4k for a in (anchors or []) if a.sz4k is not None and a.sz4k > 200.0], dtype=np.float64)
    if len(anc_t) > 1:
        order = np.argsort(anc_t)
        anc_t = anc_t[order]
        anc_sz = anc_sz[order]

    ang_s = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    cos_a = np.cos(ang_s)
    sin_a = np.sin(ang_s)
    grid_sz = 256
    tmp_line = np.zeros((grid_sz, grid_sz), dtype=np.uint8)
    grid_yy, grid_xx = np.mgrid[0:grid_sz, 0:grid_sz].astype(np.float32) / float(grid_sz - 1)

    results: list[ReconstructedSafeZone] = []
    prev_c: tuple[float, float] | None = None
    prev_r: float | None = None

    for win in sorted(ring_windows, key=lambda w: (w.round_idx, w.t_start)):
        r_n = known_r.get(int(win.round_idx))
        if r_n is None or r_n <= 0.0:
            continue

        t_lo = float(win.t_start) + 3.0
        t_hi = float(win.t_end) - 1.5
        if t_hi <= t_lo + 4.0:
            continue

        # 先确认本轮存在真实锁定轨点 杜绝整轮纯外推漂移段或切观战段误报 再按时间均匀分桶优先挑彩色关键帧
        locked_in_win = 0
        cand_idxs: list[int] = []
        for i in range(n):
            pt = track_points[i]
            if pt.minimap_xy is None or pt.minimap_state in ("lost", "skydive"):
                continue
            if not (t_lo <= pt.t <= t_hi):
                continue
            if frames_96[i] is None:
                continue
            if use_rot and eff_headings[i] is None:
                continue
            if pt.minimap_state == "locked":
                locked_in_win += 1
                cand_idxs.append(i)
            elif pt.minimap_conf >= 0.45:
                cand_idxs.append(i)
        if locked_in_win < 3:
            cand_idxs = []
        # 若提供了真实地图锚点且本轮窗口内外十五秒均无任何真实锚点 说明处于纯外推尾部 拒绝生成假圈
        if cand_idxs and len(anc_t) > 0 and not np.any((anc_t >= float(win.t_start) - 15.0) & (anc_t <= float(win.t_end) + 15.0)):
            cand_idxs = []

        if len(cand_idxs) > max_samples_per_round:
            edges = np.linspace(0, len(cand_idxs), max_samples_per_round + 1, dtype=int)
            picked: list[int] = []
            for b in range(max_samples_per_round):
                chunk = cand_idxs[int(edges[b]) : int(edges[b + 1])]
                if not chunk:
                    continue
                bgr_in_chunk = [idx for idx in chunk if _is_color_frame_fast(frames_96[idx])]
                picked.append(bgr_in_chunk[len(bgr_in_chunk) // 2] if bgr_in_chunk else chunk[len(chunk) // 2])
            sample_idxs = picked
        else:
            sample_idxs = cand_idxs

        rays: list[tuple[float, float, float, float, float, float, float]] = []
        ray_series: list[tuple[float, float, float, bool, float]] = []
        arc_pts_list: list[np.ndarray] = []
        snaps: list[tuple[float, float, float, np.ndarray, bool]] = []

        for idx in sample_idxs:
            pt = track_points[idx]
            if pt.minimap_xy is None:
                continue
            px, py = float(pt.minimap_xy[0]), float(pt.minimap_xy[1])
            sz4k = float(np.interp(pt.t, anc_t, anc_sz)) if len(anc_t) else default_sz4k
            mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
            if mm is None:
                continue
            hdg = eff_headings[idx] if use_rot else None
            if use_rot:
                if hdg is None:
                    continue
                mm = _derotate_any_96(mm, hdg)
            ag, ab = _sample_atlas_patch_96(pyr, px, py, sz4k, need_bgr=is_bgr)
            ang, sc, ratio, dg = detect_minimap_guide_ray(mm, ag, ab, is_rot=use_rot, heading_deg=hdg)
            thr_sc = 100.0 if is_bgr else 65.0
            has_ray = sc >= thr_sc and ratio >= 2.0
            ray_series.append((float(pt.t), px, py, has_ray, ang))
            if has_ray:
                rad = math.radians(ang)
                rays.append((px, py, math.sin(rad), -math.cos(rad), min(sc / 120.0, 5.0), ang, float(pt.t)))
            pts4, dg_sm = _extract_minimap_arc_votes(mm, dg, px, py, sz4k, r_n, use_rot)
            if len(pts4):
                arc_pts_list.append(pts4)
            snaps.append((px, py, sz4k, dg_sm, use_rot))

        all_arc = np.concatenate(arc_pts_list, axis=0) if arc_pts_list else np.empty((0, 4), dtype=np.float32)
        acc_arc = np.zeros((grid_sz, grid_sz), dtype=np.float32)
        if len(all_arc):
            gx_i = np.clip(np.rint(all_arc[:, 2] * (grid_sz - 1)).astype(np.int32), 0, grid_sz - 1)
            gy_i = np.clip(np.rint(all_arc[:, 3] * (grid_sz - 1)).astype(np.int32), 0, grid_sz - 1)
            np.add.at(acc_arc, (gy_i, gx_i), 1.0)
            k_s = 3 if r_n < 0.05 else 5
            acc_arc = cv2.GaussianBlur(acc_arc, (k_s, k_s), k_s * 0.3)

        acc_ray = np.zeros((grid_sz, grid_sz), dtype=np.float32)
        ray_span = 0.0
        if len(rays) >= 4:
            angs_r = np.array([r_item[5] for r_item in rays], dtype=np.float64)
            ray_span = float(np.max(np.abs(((angs_r - angs_r[0] + 180.0) % 360.0) - 180.0)))
            for px, py, ux, uy, w, _, _ in rays:
                x1 = int(round((px + max(r_n - 0.01, 0.01) * ux) * (grid_sz - 1)))
                y1 = int(round((py + max(r_n - 0.01, 0.01) * uy) * (grid_sz - 1)))
                x2 = int(round((px + 0.85 * ux) * (grid_sz - 1)))
                y2 = int(round((py + 0.85 * uy) * (grid_sz - 1)))
                tmp_line.fill(0)
                cv2.line(tmp_line, (x1, y1), (x2, y2), 1, thickness=3)
                acc_ray += tmp_line.astype(np.float32) * float(w)
            acc_ray = cv2.GaussianBlur(acc_ray, (5, 5), 1.2)

        valid_mask = np.ones((grid_sz, grid_sz), dtype=np.float32)
        max_nest_d: float | None = None
        if prev_c is not None and prev_r is not None and prev_r > r_n:
            max_nest_d = max(0.012, prev_r - r_n + 0.018)
            valid_mask = (np.hypot(grid_xx - prev_c[0], grid_yy - prev_c[1]) <= max_nest_d).astype(np.float32)

        a_m = acc_arc * valid_mask
        r_m = acc_ray * valid_mask
        arc_max = float(np.max(a_m))
        ray_max = float(np.max(r_m))

        cands: list[tuple[str, float, float]] = []
        # 注入本轮已观测到的高置信 M 键全图安全区锚点
        if fullmap_anchors:
            fm_hits: list[tuple[float, float, float]] = []
            for fa in fullmap_anchors:
                if fa.safe_zone is None or not (win.t_start <= fa.t <= win.t_end):
                    continue
                if abs(float(fa.safe_zone["r"]) - r_n) / max(r_n, 1e-6) <= 0.12:
                    fm_hits.append((float(fa.safe_zone["cx"]), float(fa.safe_zone["cy"]), float(fa.conf)))
            if fm_hits:
                ws = np.array([h[2] for h in fm_hits], dtype=np.float64)
                cx_fm = float(np.sum([h[0] * h[2] for h in fm_hits]) / max(float(ws.sum()), 1e-6))
                cy_fm = float(np.sum([h[1] * h[2] for h in fm_hits]) / max(float(ws.sum()), 1e-6))
                cands.append(("fullmap_2dof", cx_fm, cy_fm))

        if arc_max >= 1.5:
            _, _, _, al = cv2.minMaxLoc(a_m)
            cands.append(("minimap_arc", al[0] / float(grid_sz - 1), al[1] / float(grid_sz - 1)))
        if ray_max >= 5.0 and ray_span >= 12.0:
            _, _, _, rl = cv2.minMaxLoc(r_m)
            cands.append(("minimap_ray", rl[0] / float(grid_sz - 1), rl[1] / float(grid_sz - 1)))
        if arc_max >= 1.0 and ray_max >= 3.0:
            j_acc = 1.2 * (a_m / max(arc_max, 1e-6)) + 1.4 * (r_m / max(ray_max, 1e-6))
            _, _, _, jl = cv2.minMaxLoc(j_acc)
            cands.append(("minimap_joint", jl[0] / float(grid_sz - 1), jl[1] / float(grid_sz - 1)))

        # 直线跑毒进圈消失单点反推 连续检测到引导线后突然消失即视为跨过白圈圆周
        ray_run = 0
        for k in range(len(ray_series) - 2):
            t_k, px_k, py_k, hr_k, ang_k = ray_series[k]
            if hr_k:
                ray_run += 1
                t_n1, px_n1, py_n1, hr_n1, _ = ray_series[k + 1]
                t_n2, _, _, hr_n2, _ = ray_series[k + 2]
                if ray_run >= 3 and (not hr_n1) and (not hr_n2) and (t_n1 - t_k) <= 14.0 and (t_n2 - t_n1) <= 14.0:
                    rad_e = math.radians(ang_k)
                    cx_e = 0.5 * (px_k + px_n1) + r_n * math.sin(rad_e)
                    cy_e = 0.5 * (py_k + py_n1) - r_n * math.cos(rad_e)
                    if 0.0 <= cx_e <= 1.0 and 0.0 <= cy_e <= 1.0:
                        cands.append(("minimap_enter", cx_e, cy_e))
                    ray_run = 0
            else:
                ray_run = 0

        ver_snaps = snaps[:: max(1, len(snaps) // 32)] if snaps else []
        best_ver: tuple[float, ReconstructedSafeZone] | None = None

        for cname, cx0, cy0 in cands:
            cx, cy = float(cx0), float(cy0)
            if cname != "fullmap_2dof":
                for _ in range(4):
                    j_rows: list[np.ndarray] = []
                    r_rows: list[np.ndarray] = []
                    if len(all_arc):
                        d_v = np.hypot(all_arc[:, 2] - cx, all_arc[:, 3] - cy)
                        near = d_v <= max(0.016, r_n * 0.25)
                        if int(near.sum()) >= 12:
                            qx = all_arc[near, 0]
                            qy = all_arc[near, 1]
                            di = np.hypot(qx - cx, qy - cy)
                            ok_d = np.abs(di - r_n) <= 0.016
                            if int(ok_d.sum()) >= 12:
                                qx_k = qx[ok_d]
                                qy_k = qy[ok_d]
                                di_k = np.maximum(di[ok_d], 1e-6)
                                w_a = 1.0 / math.sqrt(len(qx_k))
                                j_rows.append(np.column_stack([-(qx_k - cx) / di_k, -(qy_k - cy) / di_k]) * w_a)
                                r_rows.append((di_k - r_n) * w_a)
                    if len(rays) >= 4:
                        for px, py, ux, uy, w, _, _ in rays:
                            proj = (cx - px) * ux + (cy - py) * uy
                            perp = -(cx - px) * uy + (cy - py) * ux
                            if proj >= r_n - 0.015 and abs(perp) <= 0.025:
                                wr = 0.30 * math.sqrt(w) / math.sqrt(len(rays))
                                j_rows.append(np.array([[-uy * wr, ux * wr]], dtype=np.float64))
                                r_rows.append(np.array([perp * wr], dtype=np.float64))
                    if not j_rows:
                        break
                    sol, _, _, _ = np.linalg.lstsq(np.vstack(j_rows), -np.concatenate(r_rows), rcond=None)
                    cx += float(np.clip(sol[0], -0.015, 0.015))
                    cy += float(np.clip(sol[1], -0.015, 0.015))
                    if prev_c is not None and max_nest_d is not None:
                        dn = math.hypot(cx - prev_c[0], cy - prev_c[1])
                        if dn > max_nest_d:
                            cx = prev_c[0] + (cx - prev_c[0]) * (max_nest_d / dn)
                            cy = prev_c[1] + (cy - prev_c[1]) * (max_nest_d / dn)

            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                continue

            ray_inl = 0
            for px, py, ux, uy, _, _, _ in rays:
                proj = (cx - px) * ux + (cy - py) * uy
                perp = abs(-(cx - px) * uy + (cy - py) * ux)
                ang_d = math.degrees(math.atan2(perp, max(proj, 1e-6)))
                if proj >= r_n - 0.015 and ang_d <= 8.0:
                    ray_inl += 1
            rfrac = ray_inl / max(len(rays), 1)
            # 射线否定权 当本轮存在多条高信噪比跑毒引导线时 严禁采纳与多数射线方向矛盾的假圆心
            if cname != "fullmap_2dof" and len(rays) >= 6 and rfrac < 0.45:
                continue

            circle_x = cx + r_n * cos_a
            circle_y = cy + r_n * sin_a
            steps_v: list[float] = []
            gf = 0
            vf = 0
            vis_ang = np.zeros(180, dtype=bool)
            for px_n, py_n, sz4k, dg_sm, ir in ver_snaps:
                npp = (sz4k / 4096.0) / 96.0
                ux_p = (circle_x - px_n) / npp + 47.5
                uy_p = (circle_y - py_n) / npp + 47.5
                inb = (ux_p >= 9) & (ux_p < 87) & (uy_p >= 9) & (uy_p < 87)
                if ir:
                    inb &= np.hypot(ux_p - 47.5, uy_p - 47.5) <= 38.0
                if int(inb.sum()) < 5:
                    continue
                vf += 1
                ix = np.clip(np.rint(ux_p[inb] - 4.0 * cos_a[inb]).astype(np.int32), 0, 95)
                iy = np.clip(np.rint(uy_p[inb] - 4.0 * sin_a[inb]).astype(np.int32), 0, 95)
                ox = np.clip(np.rint(ux_p[inb] + 4.0 * cos_a[inb]).astype(np.int32), 0, 95)
                oy = np.clip(np.rint(uy_p[inb] + 4.0 * sin_a[inb]).astype(np.int32), 0, 95)
                ms = float(np.median(dg_sm[iy, ix] - dg_sm[oy, ox]))
                steps_v.append(ms)
                if ms >= 12.0:
                    gf += 1
                    vis_ang |= inb
            mst = float(np.median(steps_v)) if steps_v else 0.0
            arc_deg = float(vis_ang.mean() * 360.0)
            min_arc_deg = 120.0 if r_n < 0.032 else 30.0
            arc_ok = gf >= 3 and mst >= 12.0 and (gf / max(vf, 1)) >= 0.35 and arc_deg >= min_arc_deg
            ray_ok = ray_inl >= 6 and rfrac >= 0.60 and ray_span >= 14.0
            joint_ok = gf >= 2 and mst >= 11.0 and ray_inl >= 5 and rfrac >= 0.50
            enter_ok = cname == "minimap_enter" and gf >= 2 and mst >= 11.0 and ray_inl >= 3 and rfrac >= 0.55
            fm_ok = cname == "fullmap_2dof"
            if not (arc_ok or ray_ok or joint_ok or enter_ok or fm_ok):
                continue

            vsc = (
                (10000.0 if fm_ok else 0.0)
                + gf * max(mst, 0.0) * (1.0 + arc_deg / 180.0)
                + ray_inl * 25.0 * rfrac
            )
            conf_est = min(
                0.98,
                0.92
                if fm_ok
                else max(
                    min(0.92, 0.45 + 0.012 * gf * max(mst, 0.0) / 10.0),
                    min(0.88, 0.40 + 0.45 * rfrac * min(ray_inl / 12.0, 1.0)),
                ),
            )
            cand_obj = ReconstructedSafeZone(
                round_idx=int(win.round_idx),
                t_start=round(float(win.t_start), 3),
                t_end=round(float(win.t_end), 3),
                cx=round(cx, 5),
                cy=round(cy, 5),
                r=round(float(r_n), 5),
                source=cname,
                conf=round(float(conf_est), 4),
                arc_frames=int(gf),
                ray_inliers=int(ray_inl),
            )
            if best_ver is None or vsc > best_ver[0]:
                best_ver = (vsc, cand_obj)

        if best_ver is None and aux_track_obs:
            a_rays, a_series, a_arc_list, a_snaps = _collect_round_obs_from_aux(
                aux_track_obs,
                round_idx=int(win.round_idx),
                t_lo=t_lo,
                t_hi=t_hi,
                pyr=pyr,
                r_n=r_n,
                anc_t=anc_t,
                anc_sz=anc_sz,
                default_sz4k=default_sz4k,
                use_rot=use_rot,
                max_samples_per_round=max_samples_per_round,
            )
            if a_snaps:
                aux_arc = np.concatenate(a_arc_list, axis=0) if a_arc_list else np.empty((0, 4), dtype=np.float32)
                aux_acc_a = np.zeros((grid_sz, grid_sz), dtype=np.float32)
                if len(aux_arc):
                    gxi = np.clip(np.rint(aux_arc[:, 2] * (grid_sz - 1)).astype(np.int32), 0, grid_sz - 1)
                    gyi = np.clip(np.rint(aux_arc[:, 3] * (grid_sz - 1)).astype(np.int32), 0, grid_sz - 1)
                    np.add.at(aux_acc_a, (gyi, gxi), 1.0)
                    ks = 3 if r_n < 0.05 else 5
                    aux_acc_a = cv2.GaussianBlur(aux_acc_a, (ks, ks), ks * 0.3)
                aux_acc_r = np.zeros((grid_sz, grid_sz), dtype=np.float32)
                aux_r_span = 0.0
                if len(a_rays) >= 4:
                    a_angs = np.array([r_item[5] for r_item in a_rays], dtype=np.float64)
                    aux_r_span = float(np.max(np.abs(((a_angs - a_angs[0] + 180.0) % 360.0) - 180.0)))
                    for px, py, ux, uy, w, _, _ in a_rays:
                        x1 = int(round((px + max(r_n - 0.01, 0.01) * ux) * (grid_sz - 1)))
                        y1 = int(round((py + max(r_n - 0.01, 0.01) * uy) * (grid_sz - 1)))
                        x2 = int(round((px + 0.85 * ux) * (grid_sz - 1)))
                        y2 = int(round((py + 0.85 * uy) * (grid_sz - 1)))
                        tmp_line.fill(0)
                        cv2.line(tmp_line, (x1, y1), (x2, y2), 1, thickness=3)
                        aux_acc_r += tmp_line.astype(np.float32) * float(w)
                    aux_acc_r = cv2.GaussianBlur(aux_acc_r, (5, 5), 1.2)
                am_aux = aux_acc_a * valid_mask
                rm_aux = aux_acc_r * valid_mask
                a_max = float(np.max(am_aux))
                r_max = float(np.max(rm_aux))
                aux_cands: list[tuple[str, float, float]] = []
                if a_max >= 1.5:
                    _, _, _, al = cv2.minMaxLoc(am_aux)
                    aux_cands.append(("arc", al[0] / float(grid_sz - 1), al[1] / float(grid_sz - 1)))
                if r_max >= 5.0 and aux_r_span >= 12.0:
                    _, _, _, rl = cv2.minMaxLoc(rm_aux)
                    aux_cands.append(("ray", rl[0] / float(grid_sz - 1), rl[1] / float(grid_sz - 1)))
                if a_max >= 1.0 and r_max >= 3.0:
                    j_aux = 1.2 * (am_aux / max(a_max, 1e-6)) + 1.4 * (rm_aux / max(r_max, 1e-6))
                    _, _, _, jl = cv2.minMaxLoc(j_aux)
                    aux_cands.append(("joint", jl[0] / float(grid_sz - 1), jl[1] / float(grid_sz - 1)))
                aux_ver_snaps = a_snaps[:: max(1, len(a_snaps) // 32)]
                for _, cx0, cy0 in aux_cands:
                    cx, cy = float(cx0), float(cy0)
                    for _ in range(4):
                        j_rows_a: list[np.ndarray] = []
                        r_rows_a: list[np.ndarray] = []
                        if len(aux_arc):
                            dv = np.hypot(aux_arc[:, 2] - cx, aux_arc[:, 3] - cy)
                            near = dv <= max(0.016, r_n * 0.25)
                            if int(near.sum()) >= 12:
                                qx, qy = aux_arc[near, 0], aux_arc[near, 1]
                                di = np.hypot(qx - cx, qy - cy)
                                ok_d = np.abs(di - r_n) <= 0.016
                                if int(ok_d.sum()) >= 12:
                                    qx_k, qy_k = qx[ok_d], qy[ok_d]
                                    di_k = np.maximum(di[ok_d], 1e-6)
                                    wa = 1.0 / math.sqrt(len(qx_k))
                                    j_rows_a.append(np.column_stack([-(qx_k - cx) / di_k, -(qy_k - cy) / di_k]) * wa)
                                    r_rows_a.append((di_k - r_n) * wa)
                        if len(a_rays) >= 4:
                            for px, py, ux, uy, w, _, _ in a_rays:
                                proj = (cx - px) * ux + (cy - py) * uy
                                perp = -(cx - px) * uy + (cy - py) * ux
                                if proj >= r_n - 0.015 and abs(perp) <= 0.025:
                                    wr = 0.30 * math.sqrt(w) / math.sqrt(len(a_rays))
                                    j_rows_a.append(np.array([[-uy * wr, ux * wr]], dtype=np.float64))
                                    r_rows_a.append(np.array([perp * wr], dtype=np.float64))
                        if not j_rows_a:
                            break
                        sol, _, _, _ = np.linalg.lstsq(np.vstack(j_rows_a), -np.concatenate(r_rows_a), rcond=None)
                        cx += float(np.clip(sol[0], -0.015, 0.015))
                        cy += float(np.clip(sol[1], -0.015, 0.015))
                        if prev_c is not None and max_nest_d is not None:
                            dn = math.hypot(cx - prev_c[0], cy - prev_c[1])
                            if dn > max_nest_d:
                                cx = prev_c[0] + (cx - prev_c[0]) * (max_nest_d / dn)
                                cy = prev_c[1] + (cy - prev_c[1]) * (max_nest_d / dn)
                    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                        continue
                    r_inl = 0
                    for px, py, ux, uy, _, _, _ in a_rays:
                        proj = (cx - px) * ux + (cy - py) * uy
                        perp = abs(-(cx - px) * uy + (cy - py) * ux)
                        if proj >= r_n - 0.015 and math.degrees(math.atan2(perp, max(proj, 1e-6))) <= 8.0:
                            r_inl += 1
                    rf = r_inl / max(len(a_rays), 1)
                    if len(a_rays) >= 6 and rf < 0.45:
                        continue
                    circ_x, circ_y = cx + r_n * cos_a, cy + r_n * sin_a
                    st_v: list[float] = []
                    gf_a = vf_a = 0
                    va = np.zeros(180, dtype=bool)
                    for px_n, py_n, sz4k, dg_sm, ir in aux_ver_snaps:
                        npp = (sz4k / 4096.0) / 96.0
                        ux_p = (circ_x - px_n) / npp + 47.5
                        uy_p = (circ_y - py_n) / npp + 47.5
                        inb = (ux_p >= 9) & (ux_p < 87) & (uy_p >= 9) & (uy_p < 87)
                        if ir:
                            inb &= np.hypot(ux_p - 47.5, uy_p - 47.5) <= 38.0
                        if int(inb.sum()) < 5:
                            continue
                        vf_a += 1
                        ix = np.clip(np.rint(ux_p[inb] - 4.0 * cos_a[inb]).astype(np.int32), 0, 95)
                        iy = np.clip(np.rint(uy_p[inb] - 4.0 * sin_a[inb]).astype(np.int32), 0, 95)
                        ox = np.clip(np.rint(ux_p[inb] + 4.0 * cos_a[inb]).astype(np.int32), 0, 95)
                        oy = np.clip(np.rint(uy_p[inb] + 4.0 * sin_a[inb]).astype(np.int32), 0, 95)
                        ms = float(np.median(dg_sm[iy, ix] - dg_sm[oy, ox]))
                        st_v.append(ms)
                        if ms >= 12.0:
                            gf_a += 1
                            va |= inb
                    mst_a = float(np.median(st_v)) if st_v else 0.0
                    arc_d = float(va.mean() * 360.0)
                    min_ad = 120.0 if r_n < 0.032 else 30.0
                    # 观战存在切人弹窗与界面遮挡 足够多强步进帧且弧度充分时允许按八以上中位核验
                    aux_arc_ok = (
                        (gf_a >= 3 and mst_a >= 12.0 and (gf_a / max(vf_a, 1)) >= 0.35 and arc_d >= min_ad)
                        or (gf_a >= 5 and mst_a >= 8.0 and (gf_a / max(vf_a, 1)) >= 0.35 and arc_d >= max(min_ad, 45.0))
                    )
                    if not (
                        aux_arc_ok
                        or (r_inl >= 6 and rf >= 0.60 and aux_r_span >= 14.0)
                        or (gf_a >= 2 and mst_a >= 11.0 and r_inl >= 5 and rf >= 0.50)
                    ):
                        continue
                    vsc = gf_a * max(mst_a, 0.0) * (1.0 + arc_d / 180.0) + r_inl * 25.0 * rf
                    conf_e = min(
                        0.90,
                        max(
                            min(0.88, 0.42 + 0.012 * gf_a * max(mst_a, 0.0) / 10.0),
                            min(0.84, 0.38 + 0.42 * rf * min(r_inl / 12.0, 1.0)),
                        ),
                    )
                    cand_a = ReconstructedSafeZone(
                        round_idx=int(win.round_idx),
                        t_start=round(float(win.t_start), 3),
                        t_end=round(float(win.t_end), 3),
                        cx=round(cx, 5),
                        cy=round(cy, 5),
                        r=round(float(r_n), 5),
                        source="minimap_spectate_arc",
                        conf=round(float(conf_e), 4),
                        arc_frames=int(gf_a),
                        ray_inliers=int(r_inl),
                    )
                    if best_ver is None or vsc > best_ver[0]:
                        best_ver = (vsc, cand_a)

        if best_ver is not None:
            chosen = best_ver[1]
            results.append(chosen)
            prev_c = (chosen.cx, chosen.cy)
            prev_r = chosen.r

    return results


def attach_safe_zones_to_track(
    track_points: Sequence[MapTrackPoint],
    safe_zones: Sequence[ReconstructedSafeZone],
    *,
    overwrite_existing: bool = False,
) -> list[MapTrackPoint]:
    """将重建的各轮安全区按时间窗挂载至对应轨迹点 且不覆盖已有真圈"""
    if not track_points:
        return []
    if not safe_zones:
        return list(track_points)
    out: list[MapTrackPoint] = []
    for pt in track_points:
        if pt.safe_zone is not None and not overwrite_existing:
            out.append(pt)
            continue
        matched = None
        for sz in safe_zones:
            if sz.t_start <= pt.t <= sz.t_end:
                matched = sz
                break
        if matched is None:
            out.append(pt)
        else:
            out.append(
                MapTrackPoint(
                    t=pt.t,
                    segment_id=pt.segment_id,
                    minimap_xy=pt.minimap_xy,
                    minimap_conf=pt.minimap_conf,
                    minimap_state=pt.minimap_state,
                    safe_zone=matched.to_safe_zone_dict(),
                )
            )
    return out
