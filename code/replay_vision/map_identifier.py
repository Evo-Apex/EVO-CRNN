"""未知对局跨图盲认与同图季节昼夜变体择优 零 PyTorch 依赖"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .atlas import (
    MapAtlasPyramid,
    _build_lost_time_prefix,
    _decode_minimap_keep_mode,
    _is_color_frame_fast,
    resolve_map_calib,
)
from .compass import circular_diff_deg
from .minimap_register import _match_minimap_global_256
from .minimap_vo import VoStep


def identify_map_from_minimap(
    frames_96: Sequence[np.ndarray | bytes | bytearray | memoryview | None],
    vo_steps: Sequence[VoStep],
    atlas_candidates: dict[str, np.ndarray | str | Path | MapAtlasPyramid],
    map_calib: dict[str, Any] | None = None,
    *,
    headings_deg: Sequence[float | None] | None = None,
    minimap_rotate: bool | None = None,
    max_keyframes: int = 8,
    min_chain_score: float = 0.26,
    min_margin: float = 0.055,
    is_variant_check: bool = False,
) -> tuple[str | None, float]:
    """通过分档超底噪维特比链实现跨六图盲认与同图季节变体择优"""
    n = min(len(frames_96), len(vo_steps))
    if n < 3 or not atlas_candidates:
        return None, 0.0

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

    # 仅选最长活跃段前五百秒内的平稳高质帧 避开后期缩圈小视野档干扰
    by_seg: dict[int, list[int]] = {}
    for i in range(n):
        by_seg.setdefault(int(vo_steps[i].segment_id), []).append(i)
    main_seg_idxs = max(by_seg.values(), key=len)
    t0 = float(vo_steps[main_seg_idxs[0]].t)

    valid_all = [
        i
        for i in main_seg_idxs
        if frames_96[i] is not None
        and vo_steps[i].state in ("locked", "init")
        and (not use_rot or eff_headings[i] is not None)
    ]
    if len(valid_all) < 3:
        valid_all = [i for i in main_seg_idxs if frames_96[i] is not None and (not use_rot or eff_headings[i] is not None)]
    if len(valid_all) < 2:
        return None, 0.0

    early_pool = [i for i in valid_all if float(vo_steps[i].t) - t0 <= 520.0]
    pool = early_pool if len(early_pool) >= max(4, max_keyframes) else valid_all
    bgr_pool = [i for i in pool if _is_color_frame_fast(frames_96[i])]
    if len(bgr_pool) >= max(4, max_keyframes // 2):
        pool = bgr_pool
    if use_rot and len(pool) > max_keyframes:
        steady = [
            i
            for i in pool
            if i > main_seg_idxs[0]
            and eff_headings[i] is not None
            and eff_headings[i - 1] is not None
            and abs(circular_diff_deg(eff_headings[i], eff_headings[i - 1])) <= 5.5
        ]
        if len(steady) >= max(4, max_keyframes // 2):
            pool = steady

    k_pick = min(max(3, int(max_keyframes)), len(pool))
    picks = sorted({pool[int(p)] for p in np.linspace(0, len(pool) - 1, k_pick, dtype=int)})
    decoded_picks: list[tuple[int, np.ndarray, bool, float | None]] = []
    for idx in picks:
        mm, is_bgr = _decode_minimap_keep_mode(frames_96[idx])
        if mm is not None:
            decoded_picks.append((idx, mm, is_bgr, eff_headings[idx] if use_rot else None))
    if len(decoded_picks) < 2:
        return None, 0.0

    lost_pref = _build_lost_time_prefix(vo_steps[:n])
    ang_offs = (-5.0, 0.0, 5.0) if use_rot else (0.0,)
    scores: list[tuple[float, int, float, str]] = []

    for slug, atlas_in in atlas_candidates.items():
        pyr = MapAtlasPyramid.from_image(atlas_in, use_cache=False)
        entry = resolve_map_calib(map_calib, slug)
        tiers = list(entry.get("minimap_sz4k_tiers") or [664, 830])
        # 分档独立跑里程计一致链 完整覆盖三档常规视野避免 4 比 3 与宽屏第 3 档漏搜
        sz_tiers = sorted({max(20, int(round(s / 16.0))) for s in tiers[:3]}, reverse=True)
        best_tier_sc = 0.0
        best_tier_len = 0
        best_tier_med = 0.0

        for sz_one in sz_tiers:
            nodes: list[tuple[int, tuple[float, float, float, int, float]]] = []
            top1_peaks: list[float] = []
            for idx, mm, is_bgr, hdg in decoded_picks:
                cands = _match_minimap_global_256(
                    mm,
                    is_bgr,
                    pyr,
                    [sz_one],
                    circular_outer=use_rot,
                    top_k=3,
                    heading_deg=hdg,
                    angle_offsets=ang_offs,
                )
                top1_peaks.append(min(float(cands[0][0]), 1.0) if cands else 0.0)
                node_floor = 0.38 if use_rot else 0.42
                for c in cands:
                    if c[0] >= node_floor:
                        nodes.append((idx, c))

            med_peak = float(np.median(top1_peaks)) if top1_peaks else 0.0
            if med_peak > best_tier_med:
                best_tier_med = med_peak
            if not nodes:
                continue

            # 扣除随机相关底噪后再累计链路得分 拉开真图高相关链与错图弱噪链差距
            noise_floor = 0.24
            m_n = len(nodes)
            dp = [max(0.0, min(float(nd[1][0]), 1.0) - noise_floor) for nd in nodes]
            ln = [1] * m_n
            for j in range(m_n):
                ij, cb = nodes[j]
                vb = vo_steps[ij]
                for i in range(j):
                    ii, ca = nodes[i]
                    if ii >= ij:
                        continue
                    va = vo_steps[ii]
                    dt_ij = vb.t - va.t
                    if dt_ij <= 0.5 or dt_ij > 300.0:
                        continue
                    s_mid = 0.5 * (ca[3] + cb[3]) / 96.0
                    dvx = vb.cum_x_px - va.cum_x_px
                    dvy = vb.cum_y_px - va.cum_y_px
                    dvo_mag = math.hypot(dvx, dvy) * s_mid
                    dt_lost = max(0.0, float(lost_pref[ij] - lost_pref[ii]))
                    err = math.hypot((cb[1] - ca[1]) - dvx * s_mid, (cb[2] - ca[2]) - dvy * s_mid)
                    tol = min(80.0, max(18.0, 0.36 * dvo_mag + 1.8 * dt_lost + 0.05 * dt_ij))
                    if err > tol:
                        continue
                    gain_j = max(0.0, min(float(cb[0]), 1.0) - noise_floor)
                    cand_sc = dp[i] + gain_j * (1.0 - 0.32 * (err / tol))
                    if cand_sc > dp[j]:
                        dp[j] = cand_sc
                        ln[j] = ln[i] + 1

            bj = int(np.argmax(dp))
            # 保留纯超底噪累计均值 严防错图长弱噪链靠节点数反超真图高相关链
            norm_sc = float(dp[bj]) / float(len(decoded_picks))
            # 旋转小地图下极小模板自由度低施加轻微偏置惩罚 避免误胜真图大档链
            if use_rot and sz_one < 44:
                norm_sc = max(0.0, norm_sc - 0.025)
            if norm_sc > best_tier_sc or (norm_sc == best_tier_sc and int(ln[bj]) > best_tier_len):
                best_tier_sc = norm_sc
                best_tier_len = int(ln[bj])

        scores.append((best_tier_sc, best_tier_len, best_tier_med, slug))

    scores.sort(key=lambda r: (-r[0], -r[2], -r[1]))
    best_sc, best_len, best_med, best_slug = scores[0]
    best_base = best_slug.split("__", 1)[0]

    def _runner_up(rows: list[tuple[float, int, float, str]], field_idx: int) -> float:
        if len(rows) <= 1:
            return 0.0
        if is_variant_check:
            return float(rows[1][field_idx])
        # 跨图盲认时仅与不同主图竞争 避免同图不同季节变体互相抵消领先裕度
        other = [float(r[field_idx]) for r in rows[1:] if r[3].split("__", 1)[0] != best_base]
        return max(other) if other else float(rows[1][field_idx])

    second_sc = _runner_up(scores, 0)
    n_locked_vo = sum(1 for s in vo_steps[:n] if s.state == "locked")
    min_req_len = 2 if n_locked_vo >= 2 else 3
    # 超底噪链门槛与外部默认 min_chain_score 对齐换算
    eff_chain_min = max(0.11, float(min_chain_score) - 0.14)
    eff_margin = min(min_margin, 0.025) if is_variant_check else max(0.045, float(min_margin) * 0.85)
    if best_len >= min_req_len and best_sc >= eff_chain_min and (len(scores) == 1 or (best_sc - second_sc) >= eff_margin):
        return best_slug, round(float(min(1.0, best_sc + 0.24 * (float(best_len) / float(len(decoded_picks))))), 4)

    # 仅在非旋转稀疏抽帧导致里程计无法连续建链时 启用严门槛多帧中位指纹保底判图
    if (not use_rot) and n_locked_vo < max(2, len(decoded_picks) // 2) and len(decoded_picks) >= 3:
        by_med = sorted(scores, key=lambda r: (-r[2], -r[0]))
        m_sc, _, m_med, m_slug = by_med[0]
        m_base = m_slug.split("__", 1)[0]
        if len(by_med) <= 1:
            m_other = 0.0
        elif is_variant_check:
            m_other = float(by_med[1][2])
        else:
            o_list = [float(r[2]) for r in by_med[1:] if r[3].split("__", 1)[0] != m_base]
            m_other = max(o_list) if o_list else float(by_med[1][2])
        need_m = 0.045 if is_variant_check else 0.095
        if m_med >= 0.62 and (len(by_med) == 1 or (m_med - m_other) >= need_m):
            return m_slug, round(float(m_med), 4)
    return None, round(float(max(best_sc, best_med)), 4)
