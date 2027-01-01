"""小地图全局粗搜 局部精化 飞塔维特比链与跨图变体盲认"""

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
    _build_lost_time_prefix,
    _build_terrain_mask,
    _decode_minimap_keep_mode,
    _derotate_any_96,
    _fast_cached_ncc_256,
    _is_color_frame_fast,
    _masked_ncc_map,
    _resize_with_native_mask,
    _static_geom_mask,
    _subpixel_peak,
    _to_sobel_mag_f32,
    _top_k_peaks,
    resolve_map_calib,
)
from .compass import circular_diff_deg
from .minimap_vo import VoStep

_STEADY_YY, _STEADY_XX = np.ogrid[:96, :96]
_STEADY_RR = np.hypot(_STEADY_XX - 47.5, _STEADY_YY - 47.5)
_STEADY_RING_MASK = (_STEADY_RR >= 14.0) & (_STEADY_RR <= 38.0)


def is_minimap_steady_96(
    prev_gray_96: np.ndarray | None,
    curr_gray_96: np.ndarray | None,
    *,
    max_mad: float = 6.5,
) -> tuple[bool, float]:
    """计算相邻两帧小地图内环均值绝对差 快速判别视角平稳帧"""
    if prev_gray_96 is None or curr_gray_96 is None:
        return True, 0.0
    a = cv2.cvtColor(prev_gray_96, cv2.COLOR_BGR2GRAY) if prev_gray_96.ndim == 3 else prev_gray_96
    b = cv2.cvtColor(curr_gray_96, cv2.COLOR_BGR2GRAY) if curr_gray_96.ndim == 3 else curr_gray_96
    if a.shape != (96, 96) or b.shape != (96, 96):
        return True, 0.0
    mad = float(np.abs(a[_STEADY_RING_MASK].astype(np.int16) - b[_STEADY_RING_MASK].astype(np.int16)).mean())
    return bool(mad <= max_mad), round(mad, 3)


def _match_minimap_global_256(
    mm_96: np.ndarray,
    is_bgr: bool,
    pyr: MapAtlasPyramid,
    sz256_cands: Sequence[int],
    *,
    circular_outer: bool = False,
    top_k: int = 3,
    heading_deg: float | None = None,
    angle_offsets: Sequence[float] = (0.0,),
    use_grad: bool = False,
) -> list[tuple[float, float, float, int, float]]:
    """在二五六缓存能量金字塔上执行全局粗搜 返回前 K 个候选位置"""
    all_cands: list[tuple[float, float, float, int, float]] = []
    for d_ang in angle_offsets:
        if heading_deg is not None:
            hdg_use = float((float(heading_deg) + float(d_ang)) % 360.0)
            work_mm = _derotate_any_96(mm_96, hdg_use)
        else:
            hdg_use = 0.0
            work_mm = mm_96

        # 梯度回退模式面对雪地反白不屏蔽高亮灰度 仅使用几何中心与边框掩码
        if use_grad:
            m_nat = _static_geom_mask(work_mm.shape[0], circular_outer=circular_outer)
        else:
            m_nat = _build_terrain_mask(work_mm, mask_center_frac=0.14, border_frac=0.05, circular_outer=circular_outer)
        src_mm = _to_sobel_mag_f32(work_mm) if use_grad else work_mm
        for sz2 in sz256_cands:
            if sz2 < 20 or sz2 > 110:
                continue
            mm_r, mask = _resize_with_native_mask(src_mm, m_nat, sz2, sz2)
            ncc_map = _fast_cached_ncc_256(
                pyr,
                mm_r,
                mask,
                is_bgr=is_bgr,
                circular_outer=circular_outer,
                use_grad=use_grad,
            )
            if ncc_map is None:
                continue
            for val, cx2, cy2 in _top_k_peaks(ncc_map, sz2, sz2, k=top_k, min_sep=11):
                all_cands.append((val, cx2 * 2.0, cy2 * 2.0, int(sz2 * 2), hdg_use))

    all_cands.sort(key=lambda r: -r[0])
    kept: list[tuple[float, float, float, int, float]] = []
    for cand in all_cands:
        if all(math.hypot(cand[1] - p[1], cand[2] - p[2]) >= 18.0 for p in kept):
            kept.append(cand)
            if len(kept) >= top_k:
                break
    return kept


def _refine_minimap_512(
    mm_96: np.ndarray,
    is_bgr: bool,
    pyr: MapAtlasPyramid,
    cx512: float,
    cy512: float,
    sz512_est: int,
    *,
    pad_512: int = 18,
    sweep_scale: bool = False,
    circular_outer: bool = False,
    use_grad: bool = False,
) -> tuple[float, float, float, float]:
    """在五一二底图局部窗口执行亚像素精化与可选尺度微调"""
    atlas_ref = pyr.grad_512 if use_grad else (pyr.bgr_512 if is_bgr else pyr.gray_512)
    sz5_c = int(round(sz512_est))
    sz_list = [max(32, sz5_c - 4), sz5_c, min(184, sz5_c + 4)] if sweep_scale else [sz5_c]
    best = (0.0, cx512 / 512.0, cy512 / 512.0, float(sz5_c * 8))

    if use_grad:
        m_nat = _static_geom_mask(mm_96.shape[0], circular_outer=circular_outer)
    else:
        m_nat = _build_terrain_mask(mm_96, mask_center_frac=0.14, border_frac=0.05, circular_outer=circular_outer)
    src_mm = _to_sobel_mag_f32(mm_96) if use_grad else mm_96
    for sz5 in sz_list:
        x0 = max(0, int(round(cx512 - sz5 / 2.0 - pad_512)))
        y0 = max(0, int(round(cy512 - sz5 / 2.0 - pad_512)))
        x1 = min(512, int(round(cx512 + sz5 / 2.0 + pad_512)))
        y1 = min(512, int(round(cy512 + sz5 / 2.0 + pad_512)))
        roi = atlas_ref[y0:y1, x0:x1]
        if roi.shape[0] <= sz5 + 2 or roi.shape[1] <= sz5 + 2:
            continue
        mm_r, mask = _resize_with_native_mask(src_mm, m_nat, sz5, sz5)
        if not use_grad:
            geom_area_5 = float(_static_geom_mask(sz5, circular_outer=circular_outer).sum())
            if float(mask.sum()) < max(120.0, 0.22 * geom_area_5):
                continue
        ncc_map = _masked_ncc_map(roi, mm_r, mask)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best[0]:
            lcx, lcy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), sz5, sz5)
            best = (float(mv), (x0 + lcx) / 512.0, (y0 + lcy) / 512.0, float(sz5 * 8))
    return best


def _refine_minimap_1024(
    mm_96: np.ndarray,
    is_bgr: bool,
    pyr: MapAtlasPyramid,
    cx512: float,
    cy512: float,
    sz512_est: int,
    *,
    pad_1k: int = 28,
    sweep_scale: bool = False,
    circular_outer: bool = False,
) -> tuple[float, float, float, float]:
    """在一零二四底图精细定位小地图中心与视野尺度"""
    atlas_ref = pyr.bgr_1024 if is_bgr else pyr.gray_1024
    sz1k_c = int(round(sz512_est * 2))
    cx1k_est = cx512 * 2.0
    cy1k_est = cy512 * 2.0
    sz_list = [max(56, sz1k_c - 6), sz1k_c, min(320, sz1k_c + 6)] if sweep_scale else [sz1k_c]
    best = (0.0, cx1k_est / 1024.0, cy1k_est / 1024.0, float(sz1k_c * 4))

    m_nat = _build_terrain_mask(mm_96, mask_center_frac=0.14, border_frac=0.05, circular_outer=circular_outer)
    for sz1k in sz_list:
        x0 = max(0, int(round(cx1k_est - sz1k / 2.0 - pad_1k)))
        y0 = max(0, int(round(cy1k_est - sz1k / 2.0 - pad_1k)))
        x1 = min(1024, int(round(cx1k_est + sz1k / 2.0 + pad_1k)))
        y1 = min(1024, int(round(cy1k_est + sz1k / 2.0 + pad_1k)))
        roi = atlas_ref[y0:y1, x0:x1]
        if roi.shape[0] <= sz1k + 2 or roi.shape[1] <= sz1k + 2:
            continue
        mm_r, mask = _resize_with_native_mask(mm_96, m_nat, sz1k, sz1k)
        ncc_map = _masked_ncc_map(roi, mm_r, mask)
        if ncc_map is None:
            continue
        _, mv, _, ml = cv2.minMaxLoc(ncc_map)
        if float(mv) > best[0]:
            lcx, lcy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), sz1k, sz1k)
            best = (float(mv), (x0 + lcx) / 1024.0, (y0 + lcy) / 1024.0, float(sz1k * 4))
    return best


def _refine_minimap_1024_gray(
    mm_96: np.ndarray,
    pyr: MapAtlasPyramid,
    nx: float,
    ny: float,
    sz4k: float,
    *,
    pad_1k: int = 4,
    circular_outer: bool = False,
) -> tuple[float, float, float]:
    """在单通道一零二四亮度图上执行极小窗口亚像素精修 耗时约零点五毫秒"""
    sz1k = max(56, min(320, int(round(sz4k / 4.0))))
    cx1k_est = nx * 1024.0
    cy1k_est = ny * 1024.0
    x0 = max(0, int(round(cx1k_est - sz1k / 2.0 - pad_1k)))
    y0 = max(0, int(round(cy1k_est - sz1k / 2.0 - pad_1k)))
    x1 = min(1024, int(round(cx1k_est + sz1k / 2.0 + pad_1k)))
    y1 = min(1024, int(round(cy1k_est + sz1k / 2.0 + pad_1k)))
    roi = pyr.gray_1024[y0:y1, x0:x1]
    if roi.shape[0] <= sz1k + 1 or roi.shape[1] <= sz1k + 1:
        return 0.0, nx, ny
    # 先在彩色小地图构建地形掩码以剔除高饱和图标与毒雾 再转单通道亮度微调避免九次彩色傅里叶开销
    m_nat = _build_terrain_mask(mm_96, mask_center_frac=0.14, border_frac=0.05, circular_outer=circular_outer)
    mm_g = cv2.cvtColor(mm_96, cv2.COLOR_BGR2GRAY).astype(np.float32) if mm_96.ndim == 3 else mm_96.astype(np.float32)
    mm_r, mask = _resize_with_native_mask(mm_g, m_nat, sz1k, sz1k)
    geom_area = float(_static_geom_mask(sz1k, circular_outer=circular_outer).sum())
    if float(mask.sum()) < max(160.0, 0.22 * geom_area):
        return 0.0, nx, ny
    ncc_map = _masked_ncc_map(roi, mm_r, mask)
    if ncc_map is None:
        return 0.0, nx, ny
    _, mv, _, ml = cv2.minMaxLoc(ncc_map)
    lcx, lcy = _subpixel_peak(ncc_map, int(ml[0]), int(ml[1]), sz1k, sz1k)
    return float(mv), (x0 + lcx) / 1024.0, (y0 + lcy) / 1024.0


def _prune_outlier_anchors(
    anchors: Sequence[MapAnchor],
    vo_steps: Sequence[VoStep],
    fallback_norm_per_px96: float,
    lost_time_pref: np.ndarray | None = None,
) -> list[MapAnchor]:
    """基于时间速度与里程计一致性做动态规划裁剪 保留最优锚点链并支持飞塔重连"""
    if len(anchors) <= 2:
        return list(anchors)
    ordered = sorted(anchors, key=lambda a: a.t)
    m = len(ordered)
    pref = lost_time_pref if lost_time_pref is not None else _build_lost_time_prefix(vo_steps)
    # 仅高置信大地图锚点享有优先权重 低置信大地图帧按普通锚点参与一致度裁剪
    dp = [a.conf + (0.45 if (a.source == "fullmap_m" and a.conf >= 0.65) else 0.0) for a in ordered]
    parent = [-1] * m

    for j in range(m):
        aj = ordered[j]
        sj = (aj.sz4k / 96.0 / 4096.0) if (aj.sz4k is not None and aj.sz4k > 200.0) else fallback_norm_per_px96
        w_j = aj.conf + (0.45 if (aj.source == "fullmap_m" and aj.conf >= 0.65) else 0.0)
        for i in range(j):
            ai = ordered[i]
            dt = max(aj.t - ai.t, 0.5)
            d_map = math.hypot(aj.xy[0] - ai.xy[0], aj.xy[1] - ai.xy[1])
            # 最高允许归一化速度约每秒 41 米 拦截跨区瞬移假峰
            if d_map > 0.018 * dt + 0.018:
                continue
            if ai.frame_idx is not None and aj.frame_idx is not None:
                si = (ai.sz4k / 96.0 / 4096.0) if (ai.sz4k is not None and ai.sz4k > 200.0) else fallback_norm_per_px96
                va = vo_steps[ai.frame_idx]
                vb = vo_steps[aj.frame_idx]
                dvx = vb.cum_x_px - va.cum_x_px
                dvy = vb.cum_y_px - va.cum_y_px
                s_mid = 0.5 * (si + sj)
                s_half_span = 0.5 * abs(si - sj)
                dvo_x = dvx * s_mid
                dvo_y = dvy * s_mid
                dvo_mag = math.hypot(dvx, dvy) * s_mid
                scale_unc = math.hypot(dvx, dvy) * s_half_span
                dt_lost = max(0.0, float(pref[aj.frame_idx] - pref[ai.frame_idx]))
                err = math.hypot((aj.xy[0] - ai.xy[0]) - dvo_x, (aj.xy[1] - ai.xy[1]) - dvo_y)
                # 失锁时间放宽不确定度并封顶防止跨区弱峰混入 跳伞塔或重力炮位移允许高惩罚重连
                tol = min(0.14, max(0.028, 0.36 * dvo_mag + scale_unc + 0.0038 * dt_lost + 0.00014 * dt))
                break_pen = 0.0
                if err > tol:
                    if aj.conf >= 0.68 and dt >= 6.0 and d_map <= 0.25:
                        break_pen = 1.18
                    else:
                        continue
                elif err > 0.055 and min(ai.conf, aj.conf) < 0.50:
                    continue
            else:
                break_pen = 0.0
            cand = dp[i] + w_j - break_pen
            if cand > dp[j]:
                dp[j] = cand
                parent[j] = i

    end_idx = int(np.argmax(dp))
    chain: list[MapAnchor] = []
    cur = end_idx
    while cur >= 0:
        chain.append(ordered[cur])
        cur = parent[cur]
    chain.reverse()
    return chain


def _smooth_anchor_scales(anchors: Sequence[MapAnchor]) -> list[MapAnchor]:
    """对同段视野尺度做边界保护五点中值滤波与后半程单调非增约束"""
    if len(anchors) < 3:
        return list(anchors)
    ordered = sorted(anchors, key=lambda a: a.t)
    sz_raw = [a.sz4k for a in ordered]
    valid_vals = [float(s) for s in sz_raw if s is not None and s > 200.0]
    if len(valid_vals) < 3:
        return ordered
    med_all = float(np.median(valid_vals))
    filled = [float(s) if (s is not None and s > 200.0) else med_all for s in sz_raw]
    # 首部用前半程稳健中位填充 防止首帧单点偏低导致双元素均值拖垮整段尺度
    early_n = max(3, min(len(filled), max(5, len(filled) // 2)))
    early_base = float(np.median(filled[:early_n]))
    tail_base = float(np.median(filled[-min(3, len(filled)) :]))
    padded = [early_base, early_base] + filled + [tail_base, tail_base]
    med = [float(np.median(padded[k : k + 5])) for k in range(len(filled))]
    # 仅在后半程缩圈窗口启用单调非增 避免前中期偶发误跌经棘轮永久锁死后续锚点
    t0 = float(ordered[0].t)
    t_span = max(float(ordered[-1].t) - t0, 1.0)
    mono = list(med)
    for k in range(1, len(mono)):
        t_rel = (float(ordered[k].t) - t0) / t_span
        if t_rel >= 0.45 and mono[k] > mono[k - 1] + 24.0:
            mono[k] = mono[k - 1]
    out: list[MapAnchor] = []
    for a, sv in zip(ordered, mono):
        out.append(
            MapAnchor(
                t=a.t,
                segment_id=a.segment_id,
                xy=a.xy,
                conf=a.conf,
                source=a.source,
                frame_idx=a.frame_idx,
                sz4k=round(sv, 1) if a.sz4k is not None else round(sv, 1),
                safe_zone=a.safe_zone,
            )
        )
    return out


def _normalize_anchor_list(
    anchors: Sequence[MapAnchor | FullMapAnchor],
    vo_steps: Sequence[VoStep],
) -> list[MapAnchor]:
    out: list[MapAnchor] = []
    by_seg: dict[int, list[tuple[float, int]]] = {}
    for i, s in enumerate(vo_steps):
        by_seg.setdefault(int(s.segment_id), []).append((float(s.t), i))

    def nearest_idx(seg_id: int, t_val: float) -> int | None:
        arr = by_seg.get(seg_id)
        if not arr:
            return None
        best = min(arr, key=lambda r: abs(r[0] - t_val))
        return best[1] if abs(best[0] - t_val) <= 15.0 else None

    for a in anchors:
        if isinstance(a, FullMapAnchor):
            if a.player_xy is None:
                continue
            out.append(
                MapAnchor(
                    t=float(a.t),
                    segment_id=int(a.segment_id),
                    xy=(float(a.player_xy[0]), float(a.player_xy[1])),
                    conf=float(a.conf),
                    source="fullmap_m",
                    frame_idx=nearest_idx(int(a.segment_id), float(a.t)),
                    safe_zone=a.safe_zone,
                )
            )
        else:
            fidx = a.frame_idx if a.frame_idx is not None else nearest_idx(int(a.segment_id), float(a.t))
            out.append(
                MapAnchor(
                    t=float(a.t),
                    segment_id=int(a.segment_id),
                    xy=(float(a.xy[0]), float(a.xy[1])),
                    conf=float(a.conf),
                    source=str(a.source),
                    frame_idx=fidx,
                    sz4k=a.sz4k,
                    safe_zone=a.safe_zone,
                )
            )
    out.sort(key=lambda r: (r.segment_id, r.t))
    return out


def register_vo_mosaic_to_map(
    frames_96: Sequence[np.ndarray | bytes | bytearray | memoryview | None],
    vo_steps: Sequence[VoStep],
    map_atlas_bgr: np.ndarray | str | Path | MapAtlasPyramid,
    map_calib: dict[str, Any] | None = None,
    *,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    seed_anchors: Sequence[MapAnchor | FullMapAnchor] | None = None,
    max_anchors: int = 16,
    local_refine_interval_sec: float = 35.0,
) -> list[MapAnchor]:
    """联合全局粗搜 维特比飞塔链 梯度退避与局部双向加密实现冷启动全图定位"""
    n = min(len(frames_96), len(vo_steps))
    if n == 0:
        return []
    pyr = MapAtlasPyramid.from_image(map_atlas_bgr)
    entry = resolve_map_calib(map_calib)

    # 未显式传入旋转标记时 自动继承 minimap_vo 已判别的真实旋转状态
    if minimap_rotate is None:
        inferred_rot = next((s.minimap_rotate for s in vo_steps[:n] if s.minimap_rotate is not None), False)
        use_rot = bool(inferred_rot)
    else:
        use_rot = bool(minimap_rotate)

    # 融合外部传入朝向与 VO 内部刚体光流连续递推朝向 消除亮天空漏读断档
    eff_headings: list[float | None] = []
    for i in range(n):
        h_ext = headings_deg[i] if (headings_deg is not None and i < len(headings_deg)) else None
        h_vo = vo_steps[i].heading_deg
        eff_headings.append(float(h_ext) if h_ext is not None else (float(h_vo) if h_vo is not None else None))

    tiers_4k = list(entry.get("minimap_sz4k_tiers") or [664, 830])
    late_tiers_4k = list(entry.get("minimap_late_ring_sz4k_tiers") or [384, 512])
    primary_sz256 = sorted({max(20, int(round(s / 16.0))) for s in tiers_4k[:3]})
    # 实拍复活或大视野场景存在约一点二五倍外扩档位 单独纳入宽视野候选列表
    wide_sz256 = [min(104, max(20, int(round(max(tiers_4k) * 1.255 / 16.0))))]
    late_sz256 = sorted({max(20, int(round(s / 16.0))) for s in late_tiers_4k})
    default_sz4k = float(tiers_4k[1] if len(tiers_4k) >= 2 else tiers_4k[0])

    # 规范化外部传入的 M 图硬种子锚点
    seeds_by_seg: dict[int, list[MapAnchor]] = {}
    if seed_anchors:
        for sa in _normalize_anchor_list(seed_anchors, vo_steps):
            if sa.frame_idx is not None:
                seeds_by_seg.setdefault(sa.segment_id, []).append(sa)

    by_seg: dict[int, list[int]] = {}
    for i in range(n):
        by_seg.setdefault(int(vo_steps[i].segment_id), []).append(i)

    lost_pref = _build_lost_time_prefix(vo_steps[:n])
    final_anchors: list[MapAnchor] = []
    rot_angles_global = (-5.0, 0.0, 5.0) if use_rot else (0.0,)

    for seg_id, idxs in by_seg.items():
        if not idxs:
            continue
        valid_idxs = [
            i
            for i in idxs
            if frames_96[i] is not None
            and vo_steps[i].state in ("locked", "init")
            and (not use_rot or eff_headings[i] is not None)
        ]
        if not valid_idxs:
            valid_idxs = [i for i in idxs if frames_96[i] is not None and (not use_rot or eff_headings[i] is not None)]
        if not valid_idxs:
            continue

        # 旋转模式提高全局关键帧采样密度并优选低角速度平稳帧 混合帧流中优先挑选彩色关键帧
        target_k = max(int(max_anchors), 24) if use_rot else int(max_anchors)
        bgr_valid = [i for i in valid_idxs if _is_color_frame_fast(frames_96[i])]
        has_mixed_bgr = 0 < len(bgr_valid) < len(valid_idxs)
        base_pool = bgr_valid if (has_mixed_bgr and len(bgr_valid) >= max(4, target_k // 2)) else valid_idxs
        if use_rot and len(base_pool) > target_k:
            steady_idxs = [
                i
                for i in base_pool
                if i > idxs[0]
                and eff_headings[i] is not None
                and eff_headings[i - 1] is not None
                and abs(circular_diff_deg(eff_headings[i], eff_headings[i - 1])) <= 6.0
            ]
            kf_pool = steady_idxs if len(steady_idxs) >= max(4, target_k // 2) else base_pool
        else:
            kf_pool = base_pool

        k_global = min(max(4, target_k), len(kf_pool))
        pick_pos = np.linspace(0, len(kf_pool) - 1, k_global, dtype=int)
        kf_idxs = sorted({kf_pool[int(p)] for p in pick_pos})

        # 第一阶段在 256 缓存能量金字塔上极速全局粗搜 仅在后半段允许切入后期小视野档并施加小模板惩罚
        kf_cands: list[tuple[int, np.ndarray, bool, list[tuple[float, float, float, int, float]]]] = []
        seg_t0 = float(vo_steps[idxs[0]].t)
        seg_t1 = float(vo_steps[idxs[-1]].t)
        seg_span_t = max(seg_t1 - seg_t0, 1.0)
        for idx in kf_idxs:
            mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
            if mm is None:
                continue
            hdg_i = eff_headings[idx] if use_rot else None
            if use_rot and hdg_i is None:
                continue
            cands = _match_minimap_global_256(
                mm,
                is_bgr,
                pyr,
                primary_sz256,
                circular_outer=use_rot,
                top_k=3,
                heading_deg=hdg_i,
                angle_offsets=rot_angles_global,
            )
            # 常规档位置信度不足时 补搜宽视野外扩档位 模板像素更多只需温和领先即可采纳
            if not cands or cands[0][0] < 0.66:
                wide_cands = _match_minimap_global_256(
                    mm,
                    is_bgr,
                    pyr,
                    wide_sz256,
                    circular_outer=use_rot,
                    top_k=3,
                    heading_deg=hdg_i,
                    angle_offsets=rot_angles_global,
                )
                if wide_cands and wide_cands[0][0] >= 0.46 and (not cands or wide_cands[0][0] > cands[0][0] + 0.03):
                    cands = wide_cands
            t_rel = (float(vo_steps[idx].t) - seg_t0) / seg_span_t
            allow_late = t_rel >= 0.48 or seg_span_t < 180.0
            if allow_late and (not cands or cands[0][0] < 0.72):
                late_cands = _match_minimap_global_256(
                    mm,
                    is_bgr,
                    pyr,
                    late_sz256,
                    circular_outer=use_rot,
                    top_k=3,
                    heading_deg=hdg_i,
                    angle_offsets=rot_angles_global,
                )
                if late_cands and late_cands[0][0] >= 0.56 and (not cands or late_cands[0][0] > cands[0][0] + 0.11):
                    cands = late_cands
            if cands and cands[0][0] >= 0.34:
                kf_cands.append((idx, mm, is_bgr, cands))

        accepted_global: dict[int, MapAnchor] = {}
        rot_bias_deg = 0.0
        # 先注入本段外部 M 键硬锚点作为初始种子
        for sa in seeds_by_seg.get(seg_id, []):
            if sa.frame_idx is not None:
                accepted_global[int(sa.frame_idx)] = sa

        if kf_cands:
            # 用网格维特比动态规划串接全局关键帧链 允许长局里程计缓慢累积漂移并剔除跨区单点假峰
            nodes: list[tuple[int, tuple[float, float, float, int, float], np.ndarray, bool]] = []
            for idx, mm, is_bgr, clist in kf_cands:
                for cand in clist:
                    if cand[0] >= 0.38:
                        nodes.append((idx, cand, mm, is_bgr))

            best_chain: list[tuple[int, tuple[float, float, float, int, float], np.ndarray, bool]] = []
            if nodes:
                m_nodes = len(nodes)
                dp_sc = [nd[1][0] for nd in nodes]
                dp_par = [-1] * m_nodes
                for j in range(m_nodes):
                    ij, cb, _, _ = nodes[j]
                    vb = vo_steps[ij]
                    for i in range(j):
                        ii, ca, _, _ = nodes[i]
                        if ii >= ij:
                            continue
                        va = vo_steps[ii]
                        dt_ij = vb.t - va.t
                        # 仅允许合理跨度相邻关键帧直连 避免跨数百秒单边强连进远区假峰
                        if dt_ij <= 0.5 or dt_ij > 260.0:
                            continue
                        # 允许同档或后期缩圈放大即视野缩小 不允许中途视野突然变大
                        if cb[3] > ca[3] + 12:
                            continue
                        d_map512 = math.hypot(cb[1] - ca[1], cb[2] - ca[2])
                        if d_map512 > 9.5 * dt_ij + 14.0:
                            continue
                        s_mid = 0.5 * (ca[3] + cb[3]) / 96.0
                        s_half = 0.5 * abs(ca[3] - cb[3]) / 96.0
                        dvx = vb.cum_x_px - va.cum_x_px
                        dvy = vb.cum_y_px - va.cum_y_px
                        dvo_mag = math.hypot(dvx, dvy) * s_mid
                        scale_unc = math.hypot(dvx, dvy) * s_half
                        dt_lost = max(0.0, float(lost_pref[ij] - lost_pref[ii]))
                        err = math.hypot((cb[1] - ca[1]) - dvx * s_mid, (cb[2] - ca[2]) - dvy * s_mid)
                        tol = min(72.0, max(16.0, 0.34 * dvo_mag + scale_unc + 1.8 * dt_lost + 0.04 * dt_ij))
                        c_eff = min(float(cb[0]), 1.0)
                        if err > tol:
                            # 允许高惩罚飞塔或重力炮重连边 单点假峰收益为负无法接入 双点以上真链自动续接
                            if cb[0] >= 0.68 and dt_ij >= 6.0 and d_map512 <= 125.0:
                                edge_gain = c_eff - 1.15
                            else:
                                continue
                        elif err > 28.0 and min(ca[0], cb[0]) < 0.50:
                            continue
                        else:
                            edge_gain = c_eff * (1.0 - 0.30 * (err / tol))
                        cand_sc = dp_sc[i] + edge_gain
                        if cand_sc > dp_sc[j]:
                            dp_sc[j] = cand_sc
                            dp_par[j] = i

                end_n = int(np.argmax(dp_sc))
                cur_n = end_n
                while cur_n >= 0:
                    best_chain.append(nodes[cur_n])
                    cur_n = dp_par[cur_n]
                best_chain.reverse()

            if len(best_chain) >= 2:
                # 统计旋转链胜出锚点相对外部朝向的中位常偏角 供后续局部加密跳过冗余角度遍历
                if use_rot and len(best_chain) >= 5:
                    chain_diffs = [
                        circular_diff_deg(cand[4], eff_headings[idx])
                        for idx, cand, _, _ in best_chain
                        if eff_headings[idx] is not None
                    ]
                    if len(chain_diffs) >= 5:
                        rot_bias_deg = float(np.clip(np.median(chain_diffs), -6.0, 6.0))
                for idx, cand, mm, is_bgr in sorted(best_chain, key=lambda r: r[0]):
                    if idx in accepted_global and accepted_global[idx].source == "fullmap_m":
                        continue
                    mm_ref = _derotate_any_96(mm, cand[4]) if use_rot else mm
                    conf, nx, ny, sz4k = _refine_minimap_512(
                        mm_ref,
                        is_bgr,
                        pyr,
                        cand[1],
                        cand[2],
                        cand[3],
                        pad_512=18,
                        sweep_scale=True,
                        circular_outer=use_rot,
                    )
                    if conf >= 0.40:
                        accepted_global[idx] = MapAnchor(
                            t=float(vo_steps[idx].t),
                            segment_id=seg_id,
                            xy=(round(nx, 5), round(ny, 5)),
                            conf=round(conf, 4),
                            source="minimap_global",
                            frame_idx=idx,
                            sz4k=round(sz4k, 1),
                        )
            elif not accepted_global:
                best_single = max(kf_cands, key=lambda r: r[3][0][0])
                idx, mm, is_bgr, clist = best_single
                margin = clist[0][0] - (clist[1][0] if len(clist) > 1 else 0.0)
                if clist[0][0] >= 0.66 and margin >= 0.08:
                    mm_ref = _derotate_any_96(mm, clist[0][4]) if use_rot else mm
                    conf, nx, ny, sz4k = _refine_minimap_512(
                        mm_ref,
                        is_bgr,
                        pyr,
                        clist[0][1],
                        clist[0][2],
                        clist[0][3],
                        pad_512=18,
                        sweep_scale=True,
                        circular_outer=use_rot,
                    )
                    if conf >= 0.62:
                        accepted_global[idx] = MapAnchor(
                            t=float(vo_steps[idx].t),
                            segment_id=seg_id,
                            xy=(round(nx, 5), round(ny, 5)),
                            conf=round(conf, 4),
                            source="minimap_global",
                            frame_idx=idx,
                            sz4k=round(sz4k, 1),
                        )

        if accepted_global:
            sz_list = [a.sz4k for a in accepted_global.values() if a.sz4k is not None and a.sz4k > 200.0]
            med_sz4k = float(np.median(sz_list)) if sz_list else default_sz4k
            norm_per_px96 = (med_sz4k / 96.0) / 4096.0
            pruned_glob = _prune_outlier_anchors(list(accepted_global.values()), vo_steps, norm_per_px96, lost_time_pref=lost_pref)
            accepted_global = {int(a.frame_idx): a for a in pruned_glob if a.frame_idx is not None}
            # 链条精化或裁剪后若仅剩单枚非 M 键弱锚点 立即丢弃严防假峰绑架整段轨迹
            if len(accepted_global) == 1:
                lone_a = next(iter(accepted_global.values()))
                if lone_a.source != "fullmap_m" and lone_a.conf < 0.62:
                    accepted_global.clear()

        if not accepted_global or (
            len(accepted_global) < 3
            and float(np.mean([a.conf for a in accepted_global.values()])) < 0.44
        ):
            # 遇冬季雪地或夜间变体底图缺失导致原始亮度链失锁时 自动回退至梯度幅值几何匹配
            grad_sz256 = sorted(set(primary_sz256) | set(wide_sz256))
            grad_cands: list[tuple[int, np.ndarray, bool, list[tuple[float, float, float, int, float]]]] = []
            for idx in kf_idxs:
                mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
                if mm is None:
                    continue
                hdg_i = eff_headings[idx] if use_rot else None
                if use_rot and hdg_i is None:
                    continue
                gc = _match_minimap_global_256(
                    mm,
                    False,
                    pyr,
                    grad_sz256,
                    circular_outer=use_rot,
                    top_k=3,
                    heading_deg=hdg_i,
                    angle_offsets=rot_angles_global,
                    use_grad=True,
                )
                if gc and gc[0][0] >= 0.30:
                    grad_cands.append((idx, mm, False, gc))
            if grad_cands:
                g_nodes: list[tuple[int, tuple[float, float, float, int, float], np.ndarray]] = []
                for idx, mm, _, clist in grad_cands:
                    for cand in clist:
                        if cand[0] >= 0.30:
                            g_nodes.append((idx, cand, mm))
                if g_nodes:
                    gm = len(g_nodes)
                    g_dp = [nd[1][0] for nd in g_nodes]
                    g_par = [-1] * gm
                    for j in range(gm):
                        ij, cb, _ = g_nodes[j]
                        vb = vo_steps[ij]
                        for i in range(j):
                            ii, ca, _ = g_nodes[i]
                            if ii >= ij:
                                continue
                            va = vo_steps[ii]
                            dt_ij = vb.t - va.t
                            if dt_ij <= 0.5 or dt_ij > 260.0 or cb[3] > ca[3] + 12:
                                continue
                            s_mid = 0.5 * (ca[3] + cb[3]) / 96.0
                            dvx = vb.cum_x_px - va.cum_x_px
                            dvy = vb.cum_y_px - va.cum_y_px
                            dvo_mag = math.hypot(dvx, dvy) * s_mid
                            dt_lost = max(0.0, float(lost_pref[ij] - lost_pref[ii]))
                            err = math.hypot((cb[1] - ca[1]) - dvx * s_mid, (cb[2] - ca[2]) - dvy * s_mid)
                            tol = min(72.0, max(16.0, 0.34 * dvo_mag + 1.8 * dt_lost + 0.04 * dt_ij))
                            if err > tol:
                                continue
                            cand_sc = g_dp[i] + cb[0] * (1.0 - 0.30 * (err / tol))
                            if cand_sc > g_dp[j]:
                                g_dp[j] = cand_sc
                                g_par[j] = i
                    g_chain: list[tuple[int, tuple[float, float, float, int, float], np.ndarray]] = []
                    cur_g = int(np.argmax(g_dp))
                    while cur_g >= 0:
                        g_chain.append(g_nodes[cur_g])
                        cur_g = g_par[cur_g]
                    g_chain.reverse()
                    if len(g_chain) >= max(2, len(accepted_global) + 1):
                        for idx, cand, mm in sorted(g_chain, key=lambda r: r[0]):
                            if idx in accepted_global and accepted_global[idx].source == "fullmap_m":
                                continue
                            mm_ref = _derotate_any_96(mm, cand[4]) if use_rot else mm
                            conf, nx, ny, sz4k = _refine_minimap_512(
                                mm_ref,
                                False,
                                pyr,
                                cand[1],
                                cand[2],
                                cand[3],
                                pad_512=18,
                                sweep_scale=True,
                                circular_outer=use_rot,
                                use_grad=True,
                            )
                            if conf >= 0.34:
                                accepted_global[idx] = MapAnchor(
                                    t=float(vo_steps[idx].t),
                                    segment_id=seg_id,
                                    xy=(round(nx, 5), round(ny, 5)),
                                    conf=round(conf, 4),
                                    source="minimap_grad",
                                    frame_idx=idx,
                                    sz4k=round(sz4k, 1),
                                )

        if not accepted_global:
            continue

        sz_list_g = [a.sz4k for a in accepted_global.values() if a.sz4k is not None and a.sz4k > 200.0]
        med_sz4k = float(np.median(sz_list_g)) if sz_list_g else default_sz4k
        norm_per_px96 = (med_sz4k / 96.0) / 4096.0

        # 第二阶段 512 亚像素双向递推局部加密 含失败冷却节流 旋转模式加密步长抑制漂移
        seg_anchors = dict(accepted_global)
        eff_interval = min(local_refine_interval_sec, 20.0) if use_rot else local_refine_interval_sec
        if eff_interval > 0 and len(idxs) >= 10:
            sz_list = [a.sz4k for a in accepted_global.values() if a.sz4k is not None and a.sz4k > 200.0]
            med_sz4k = float(np.median(sz_list)) if sz_list else default_sz4k
            base_s5 = max(32, int(round(med_sz4k / 8.0)))
            primary_s5_list = sorted({max(32, int(round(s / 8.0))) for s in tiers_4k[:3]})
            late_s5_list = sorted({max(32, int(round(s / 8.0))) for s in late_tiers_4k})

            def _try_local_anchor(idx_c: int, ref_a: MapAnchor) -> MapAnchor | None:
                t_c = float(vo_steps[idx_c].t)
                ref_idx = ref_a.frame_idx if ref_a.frame_idx is not None else idx_c
                ref_sz = ref_a.sz4k if (ref_a.sz4k is not None and ref_a.sz4k > 200.0) else med_sz4k
                px4k_per_px96 = ref_sz / 96.0
                d_nx = (vo_steps[idx_c].cum_x_px - vo_steps[ref_idx].cum_x_px) * (px4k_per_px96 / 4096.0)
                d_ny = (vo_steps[idx_c].cum_y_px - vo_steps[ref_idx].cum_y_px) * (px4k_per_px96 / 4096.0)
                pred_nx = float(np.clip(ref_a.xy[0] + d_nx, 0.04, 0.96))
                pred_ny = float(np.clip(ref_a.xy[1] + d_ny, 0.04, 0.96))

                mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx_c])
                if mm is None:
                    return None
                hdg_c = eff_headings[idx_c] if use_rot else None
                if use_rot and hdg_c is None:
                    return None

                ref_s5 = max(32, int(round(ref_sz / 8.0)))
                best_loc = (0.0, pred_nx, pred_ny, ref_sz)
                pad_loc = 20 if use_rot else 16
                # 旋转模式优先单测全局中位偏角 仅当得分偏低时才补测正负五度减少三分之二冗余匹配
                ang_primary = (rot_bias_deg,) if use_rot else (0.0,)
                for d_ang in ang_primary:
                    mm_use = _derotate_any_96(mm, float((hdg_c + d_ang) % 360.0)) if (use_rot and hdg_c is not None) else mm
                    cand = _refine_minimap_512(
                        mm_use,
                        is_bgr,
                        pyr,
                        pred_nx * 512.0,
                        pred_ny * 512.0,
                        ref_s5,
                        pad_512=pad_loc,
                        sweep_scale=False,
                        circular_outer=use_rot,
                    )
                    if cand[0] > best_loc[0]:
                        best_loc = cand
                if use_rot and hdg_c is not None and best_loc[0] < 0.50:
                    for d_ang in (rot_bias_deg - 5.0, rot_bias_deg + 5.0):
                        mm_use = _derotate_any_96(mm, float((hdg_c + d_ang) % 360.0))
                        cand = _refine_minimap_512(
                            mm_use,
                            is_bgr,
                            pyr,
                            pred_nx * 512.0,
                            pred_ny * 512.0,
                            ref_s5,
                            pad_512=pad_loc,
                            sweep_scale=False,
                            circular_outer=use_rot,
                        )
                        if cand[0] > best_loc[0]:
                            best_loc = cand
                        if best_loc[0] >= 0.58:
                            break

                t_rel_c = (t_c - seg_t0) / seg_span_t
                if best_loc[0] < (0.60 if t_rel_c >= 0.50 else 0.48):
                    mm_0 = _derotate_any_96(mm, float((hdg_c + rot_bias_deg) % 360.0)) if (use_rot and hdg_c is not None) else mm
                    # 补齐小于等于当前视野的常规过渡档 避免后期缩圈漏档且不向大视野逆向浪费算力
                    cand_s5_list = [base_s5] + [s5 for s5 in primary_s5_list if s5 <= ref_s5 + 4]
                    if t_rel_c >= 0.48 or ref_sz < 560.0 or seg_span_t < 180.0:
                        cand_s5_list.extend(late_s5_list)
                    for s5 in sorted(set(cand_s5_list)):
                        if s5 == ref_s5:
                            continue
                        cand_l = _refine_minimap_512(
                            mm_0,
                            is_bgr,
                            pyr,
                            pred_nx * 512.0,
                            pred_ny * 512.0,
                            s5,
                            pad_512=pad_loc,
                            sweep_scale=False,
                            circular_outer=use_rot,
                        )
                        is_small_jump = s5 < int(round(min(tiers_4k) / 8.0)) - 4 and ref_sz >= 560.0
                        is_early_drop = t_rel_c < 0.45 and s5 < ref_s5 - 4
                        need_gain = 0.09 if is_small_jump else (0.08 if is_early_drop else 0.02)
                        min_abs = 0.58 if is_small_jump else 0.46
                        if cand_l[0] >= min_abs and cand_l[0] > best_loc[0] + need_gain:
                            best_loc = cand_l

                jump_norm = math.hypot(best_loc[1] - pred_nx, best_loc[2] - pred_ny)
                dt_lost_loc = abs(float(lost_pref[idx_c] - lost_pref[ref_idx]))
                min_loc_ncc = 0.44 if use_rot else 0.50
                if best_loc[0] >= min_loc_ncc and jump_norm <= (0.048 + 0.0045 * dt_lost_loc):
                    return MapAnchor(
                        t=t_c,
                        segment_id=seg_id,
                        xy=(round(best_loc[1], 5), round(best_loc[2], 5)),
                        conf=round(best_loc[0], 4),
                        source="minimap_local",
                        frame_idx=idx_c,
                        sz4k=round(best_loc[3], 1),
                    )
                return None

            fail_cooldown = 5.0
            # 混合帧流先在彩色关键帧上做一轮主局部加密 再对超距空洞段回退灰度补锚
            refine_passes: list[tuple[list[int], float]] = []
            if has_mixed_bgr and len(bgr_valid) >= 4:
                refine_passes.append((bgr_valid, eff_interval * 0.45))
                refine_passes.append((valid_idxs, eff_interval * 1.15))
            else:
                refine_passes.append((valid_idxs, eff_interval * 0.45))

            for pass_idxs, near_gap in refine_passes:
                for direction in (pass_idxs, list(reversed(pass_idxs))):
                    last_ok_t = -1e9 if direction is pass_idxs else 1e9
                    last_try_t = -1e9 if direction is pass_idxs else 1e9
                    for idx in direction:
                        t_cur = float(vo_steps[idx].t)
                        if idx in seg_anchors:
                            continue
                        if abs(t_cur - last_ok_t) < eff_interval or abs(t_cur - last_try_t) < fail_cooldown:
                            continue
                        known = list(seg_anchors.values())
                        if any(abs(t_cur - ka.t) < near_gap for ka in known):
                            continue
                        ref_a = min(known, key=lambda a: abs(a.t - t_cur))
                        if abs(t_cur - ref_a.t) > 150.0:
                            continue
                        last_try_t = t_cur
                        loc_a = _try_local_anchor(idx, ref_a)
                        if loc_a is not None:
                            seg_anchors[idx] = loc_a
                            last_ok_t = t_cur

        clean_seg = _prune_outlier_anchors(list(seg_anchors.values()), vo_steps, norm_per_px96, lost_time_pref=lost_pref)
        if len(clean_seg) == 1 and clean_seg[0].source != "fullmap_m" and clean_seg[0].conf < 0.62:
            clean_seg = []
        clean_seg = _smooth_anchor_scales(clean_seg)
        # 仅对终筛高质与彩色留存锚点执行单通道一零二四极小窗微精修 跳过旋转低分灰度模糊帧
        refined_seg: list[MapAnchor] = []
        for a in clean_seg:
            if (
                a.source not in ("fullmap_m", "minimap_grad")
                and a.conf >= 0.58
                and a.frame_idx is not None
                and a.sz4k is not None
                and a.sz4k > 240.0
                and ((not use_rot) or _is_color_frame_fast(frames_96[a.frame_idx]))
            ):
                mm_f, _ = _decode_minimap_keep_mode(frames_96[a.frame_idx])
                if mm_f is not None:
                    hdg_f = eff_headings[a.frame_idx] if use_rot else None
                    if (not use_rot) or hdg_f is not None:
                        mm_1k = _derotate_any_96(mm_f, float((hdg_f + rot_bias_deg) % 360.0)) if (use_rot and hdg_f is not None) else mm_f
                        c1k, nx1k, ny1k = _refine_minimap_1024_gray(
                            mm_1k,
                            pyr,
                            a.xy[0],
                            a.xy[1],
                            float(a.sz4k),
                            pad_1k=4,
                            circular_outer=use_rot,
                        )
                        if c1k >= 0.50 and math.hypot(nx1k - a.xy[0], ny1k - a.xy[1]) <= (4.0 / 1024.0):
                            a = MapAnchor(
                                t=a.t,
                                segment_id=a.segment_id,
                                xy=(round(nx1k, 5), round(ny1k, 5)),
                                conf=a.conf,
                                source=a.source,
                                frame_idx=a.frame_idx,
                                sz4k=a.sz4k,
                                safe_zone=a.safe_zone,
                            )
            refined_seg.append(a)
        final_anchors.extend(refined_seg)

    final_anchors.sort(key=lambda a: (a.segment_id, a.t))
    return final_anchors
