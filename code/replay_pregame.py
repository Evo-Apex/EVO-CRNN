"""零识别引擎开局阶段十倍信噪比检测与三人选角顺序匹配"""

from __future__ import annotations

import math
from typing import Any, Sequence


def _hue_dist_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _circular_hue_median_deg(values: Sequence[float]) -> float | None:
    if not values:
        return None
    mid = len(values) // 2
    s_m = sorted(math.sin(math.radians(v)) for v in values)[mid]
    c_m = sorted(math.cos(math.radians(v)) for v in values)[mid]
    ang = math.degrees(math.atan2(s_m, c_m)) % 360.0
    return float((ang + sorted((((v - ang + 180.0) % 360.0) - 180.0) for v in values)[mid]) % 360.0)


def _frame_metrics(thumb_bgr: Any) -> dict[str, Any]:
    """计算缩略图底部三段色条饱和度亮度色相与网格边缘密度"""
    import cv2
    import numpy as np
    h, w = thumb_bgr.shape[:2]
    gray = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2GRAY) if thumb_bgr.ndim == 3 else thumb_bgr
    hsv = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2HSV) if thumb_bgr.ndim == 3 else None
    y0, y1 = max(0, min(h - 1, int(round(h * 84.0 / 90.0)))), max(1, min(h, int(round(h * 87.0 / 90.0))))
    y1 = max(y0 + 1, y1)
    s_vals, v_vals, h_vals = [], [], []
    for a, b in ((4, 50), (55, 105), (110, 156)):
        x0, x1 = max(0, int(w * a / 160.0)), max(1, int(w * b / 160.0))
        if x1 <= x0:
            s_vals.append(0.0)
            v_vals.append(0.0)
            h_vals.append(None)
        elif hsv is not None:
            seg = hsv[y0:y1, x0:x1]
            s_vals.append(float(seg[:, :, 1].mean()))
            v_vals.append(float(seg[:, :, 2].mean()))
            mask = seg[:, :, 1] >= 50
            h_vals.append(float(np.median(seg[:, :, 0][mask])) * 2.0 if np.any(mask) else None)
        else:
            s_vals.append(0.0)
            v_vals.append(float(gray[y0:y1, x0:x1].mean()))
            h_vals.append(None)
    gy0, gx0 = int(h * 0.60), int(w * 0.16)
    grid = gray[gy0 : max(gy0 + 1, int(h * 0.82)), gx0 : max(gx0 + 1, int(w * 0.84))]
    mean_v = float(hsv[:, :, 2].mean()) if hsv is not None else float(gray.mean())
    return {
        "sL": s_vals[0], "sM": s_vals[1], "sR": s_vals[2], "hL": h_vals[0], "hM": h_vals[1], "hR": h_vals[2],
        "max_bot_sat": max(s_vals), "max_bot_val": max(v_vals), "min_bot_val": min(v_vals),
        "grid_edge": float(cv2.Laplacian(grid, cv2.CV_64F).var()) if grid.size else 0.0,
        "dark": 1.0 if mean_v < 45.0 else 0.0,
    }


def _split_slot_windows(sel_items: Sequence[tuple[float, dict[str, Any]]], ls_t0: float, ls_t1: float) -> list[tuple[float, float]]:
    """按各槽位自身饱和度对比动态规划切分三席位选角窗 异常时回退三等分"""
    m = len(sel_items)
    if m >= 3:
        ts = [float(t) for t, _ in sel_items]
        sl = [float(st["sL"]) for _, st in sel_items]
        sm = [float(st["sM"]) for _, st in sel_items]
        sr = [float(st["sR"]) for _, st in sel_items]
        best_score: float | None = None
        best_pair: tuple[float, float] | None = None
        for i1 in range(1, m - 1):
            t1 = ts[i1]
            d1 = t1 - ls_t0
            if d1 < 3.5 or d1 > 14.0:
                continue
            m_l0 = sum(sl[:i1]) / i1
            m_l1 = sum(sl[i1:]) / (m - i1)
            dl = m_l0 - m_l1
            if dl < 12.0:
                continue
            for i2 in range(i1 + 1, m):
                t2 = ts[i2]
                d2 = t2 - t1
                d3 = ls_t1 - t2
                if d2 < 3.5 or d2 > 14.0 or d3 < 3.5 or d3 > 16.0:
                    continue
                m_m1 = sum(sm[i1:i2]) / (i2 - i1)
                m_m2 = sum(sm[i2:]) / (m - i2)
                m_r1 = sum(sr[i1:i2]) / (i2 - i1)
                m_r2 = sum(sr[i2:]) / (m - i2)
                dm = m_m1 - m_m2
                dr = m_r2 - m_r1
                if dm < 12.0 and dr < 12.0:
                    continue
                score = dl + dm + 0.8 * dr
                if best_score is None or score > best_score:
                    best_score = score
                    best_pair = (t1, t2)
        if best_pair is not None:
            return [(ls_t0, best_pair[0]), (best_pair[0], best_pair[1]), (best_pair[1], ls_t1)]
    step = (ls_t1 - ls_t0) / 3.0
    return [(ls_t0, ls_t0 + step), (ls_t0 + step, ls_t0 + 2.0 * step), (ls_t0 + 2.0 * step, ls_t1)]


def bind_pick_order_from_hues(
    slot_hues_deg: Sequence[float | None],
    mate_hues_deg: Sequence[float | None],
    slot_windows: Sequence[Sequence[float]],
    match_roster: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """按三席位色相与队友色相无歧义绑定选角顺位"""
    if not isinstance(match_roster, dict) or len(slot_windows) != 3 or len(slot_hues_deg) != 3 or len(mate_hues_deg) < 2:
        return []
    mates = list(match_roster.get("teammates") or ())
    if len(mates) != 2 or not (match_roster.get("legend") or match_roster.get("legend_zh")):
        return []
    if any(h is None for h in slot_hues_deg) or mate_hues_deg[0] is None or mate_hues_deg[1] is None:
        return []
    sh = [float(h) % 360.0 for h in slot_hues_deg if h is not None]
    if min(_hue_dist_deg(sh[0], sh[1]), _hue_dist_deg(sh[1], sh[2]), _hue_dist_deg(sh[0], sh[2])) < 14.0:
        return []
    m1_h = float(mate_hues_deg[0]) % 360.0
    m2_h = float(mate_hues_deg[1]) % 360.0
    if _hue_dist_deg(m1_h, m2_h) < 14.0:
        return []
    perms = sorted(
        ((_hue_dist_deg(m1_h, sh[i1]) + _hue_dist_deg(m2_h, sh[i2]), max(_hue_dist_deg(m1_h, sh[i1]), _hue_dist_deg(m2_h, sh[i2])), i1, i2)
         for i1 in range(3) for i2 in range(3) if i1 != i2),
        key=lambda row: row[0],
    )
    if perms[0][1] >= 22.0 or (perms[1][0] - perms[0][0]) < 8.0:
        return []
    i1, i2 = perms[0][2], perms[0][3]
    assigned = {3 - i1 - i2: (match_roster, True), i1: (mates[0], False), i2: (mates[1], False)}
    return [
        {
            "slot": idx + 1, "t_start": round(float(slot_windows[idx][0]), 2), "t_end": round(float(slot_windows[idx][1]), 2),
            "name": str(assigned[idx][0].get("name") or assigned[idx][0].get("player_name") or ""),
            "legend": str(assigned[idx][0].get("legend") or ""),
            "legend_zh": str(assigned[idx][0].get("legend_zh") or assigned[idx][0].get("legend") or ""),
            "icon": str(assigned[idx][0].get("icon") or ""), "is_self": assigned[idx][1],
        }
        for idx in range(3)
    ]


def _bind_pick_order(
    sel_items: Sequence[tuple[float, dict[str, Any]]], slot_windows: Sequence[tuple[float, float]],
    match_roster: dict[str, Any] | None, vitals_ticks: Sequence[Any] | None,
) -> list[dict[str, Any]]:
    """利用底部三席位固定小队色相与局内队友色标无歧义绑定选角顺位"""
    if not vitals_ticks:
        return []
    sh_raw = [_circular_hue_median_deg([float(st[k]) for _, st in sel_items if st.get(k) is not None]) for k in ("hL", "hM", "hR")]
    m1_h = _circular_hue_median_deg([float(v) % 360.0 for tk in vitals_ticks if (v := (tk.get("mate1_hue") if isinstance(tk, dict) else getattr(tk, "mate1_hue", None))) is not None])
    m2_h = _circular_hue_median_deg([float(v) % 360.0 for tk in vitals_ticks if (v := (tk.get("mate2_hue") if isinstance(tk, dict) else getattr(tk, "mate2_hue", None))) is not None])
    return bind_pick_order_from_hues(sh_raw, (m1_h, m2_h), slot_windows, match_roster)


def _phase_row(key: str, label: str, t0: float, t1: float) -> dict[str, Any]:
    return {"phase": key, "key": key, "label": label, "t_start": round(t0, 2), "t_end": round(t1, 2)}


def detect_pregame_phases(
    probe_frames: Sequence[tuple[float, Any]], *, t_dropship_start: float | None, t_landing: float | None = None,
    mode: str | None = None, match_roster: dict[str, Any] | None = None, vitals_ticks: Sequence[Any] | None = None,
    **legacy_kwargs: Any,
) -> dict[str, Any]:
    """用开局缩略图纯像素统计切分等待 选角 小队展示与运输机阶段"""
    del legacy_kwargs
    if t_dropship_start is None or float(t_dropship_start) < 5.0:
        return {"available": False}
    t_ds = float(t_dropship_start)
    pre_items = sorted(((float(t), img) for t, img in probe_frames if img is not None and 0.0 <= float(t) < t_ds), key=lambda x: x[0])
    phases: list[dict[str, Any]] = []
    ls_bounds: tuple[float, float] | None = None
    sel_items: list[tuple[float, dict[str, Any]]] = []
    is_ranked = bool(mode and any(tok in str(mode).lower() for tok in ("rank", "排位")))
    def _banner_lbl(t0: float) -> str:
        return "小队展示" if (is_ranked and (t_ds - t0) <= 12.0) else "小队与捍卫者"

    if len(pre_items) >= 3:
        ts, stats, n = [x[0] for x in pre_items], [_frame_metrics(x[1]) for x in pre_items], len(pre_items)
        def _med3(key: str, idx: int) -> float:
            vals = sorted(float(stats[k][key]) for k in range(max(0, idx - 1), min(n, idx + 2)))
            return vals[len(vals) // 2]
        is_sel = [_med3("dark", i) < 0.5 and _med3("max_bot_sat", i) >= 70.0 and _med3("max_bot_val", i) >= 72.0 and _med3("min_bot_val", i) >= 55.0 and _med3("grid_edge", i) >= 1100.0 for i in range(n)]
        # 桥接选角阶段内不超过四秒的瞬时黑闪过渡
        i = 0
        while i < n:
            if is_sel[i]:
                j = i + 1
                while j < n and not is_sel[j] and (ts[j] - ts[i]) <= 4.0:
                    j += 1
                if j < n and is_sel[j] and (ts[j] - ts[i]) <= 4.0:
                    for k in range(i + 1, j):
                        is_sel[k] = True
                    i = j
                    continue
            i += 1
        # 取持续最长且至少两帧的选角连续段
        best_span: tuple[int, int] | None = None
        i = 0
        while i < n:
            if not is_sel[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and is_sel[j + 1]:
                j += 1
            if (j - i + 1) >= 2 and (best_span is None or (ts[j] - ts[i]) > (ts[best_span[1]] - ts[best_span[0]])):
                best_span = (i, j)
            i = j + 1
        if best_span is not None:
            si, sj = best_span
            # 收紧首尾过渡帧确保选角边界落在真实选角画面
            def _is_raw_sel(idx: int) -> bool:
                st = stats[idx]
                return st["dark"] < 0.5 and st["grid_edge"] >= 1100.0 and st["max_bot_sat"] >= 70.0
            while si < sj and not _is_raw_sel(si):
                si += 1
            while sj > si and not _is_raw_sel(sj):
                sj -= 1
            ls_t0, ls_t1 = ts[si], (ts[sj + 1] if sj + 1 < n else t_ds)
            ls_bounds, sel_items = (ls_t0, ls_t1), [(ts[k], stats[k]) for k in range(si, sj + 1)]
            if ls_t0 >= 1.0:
                phases.append(_phase_row("waiting", "等待进局", 0.0, ls_t0))
            if ls_t1 - ls_t0 >= 1.0:
                phases.append(_phase_row("legend_select", "选角中", ls_t0, ls_t1))
            if t_ds - ls_t1 >= 2.0:
                phases.append(_phase_row("squad_banner", _banner_lbl(ls_t1), ls_t1, t_ds))
        else:
            cut_t = next((ts[dk] for dk in range(n - 1, -1, -1) if stats[dk]["dark"] >= 0.5 and 2.0 <= t_ds - ts[dk] <= 24.0), None)
            if cut_t is not None and cut_t >= 1.0:
                phases.append(_phase_row("waiting", "等待进局", 0.0, cut_t))
                phases.append(_phase_row("squad_banner", _banner_lbl(cut_t), cut_t, t_ds))
            else:
                phases.append(_phase_row("waiting", "等待进局", 0.0, t_ds))
    else:
        phases.append(_phase_row("waiting", "等待进局", 0.0, t_ds))
    if t_landing is not None and float(t_landing) > t_ds + 1.0:
        phases.append(_phase_row("dropship", "运输机起跳", t_ds, float(t_landing)))
    slot_windows = _split_slot_windows(sel_items, ls_bounds[0], ls_bounds[1]) if (ls_bounds is not None and (ls_bounds[1] - ls_bounds[0]) >= 9.0) else []
    sh_raw = [_circular_hue_median_deg([float(st[k]) for _, st in sel_items if st.get(k) is not None]) for k in ("hL", "hM", "hR")]
    slot_hues_deg = [round(float(h), 1) for h in sh_raw if h is not None] if (len(sh_raw) == 3 and all(h is not None for h in sh_raw)) else []
    pick_order = _bind_pick_order(sel_items, slot_windows, match_roster, vitals_ticks) if slot_windows else []
    return {
        "available": True, "t_dropship_start": round(t_ds, 2),
        "t_landing": round(float(t_landing), 2) if t_landing is not None else None,
        "phases": phases, "pick_order": pick_order, "slot_windows": [[round(a, 2), round(b, 2)] for a, b in slot_windows],
        "slot_hues_deg": slot_hues_deg,
    }
