"""零识别引擎开局阶段状态机与可选三人选角顺序匹配"""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any, Sequence


def _grab_frame_at_sec(
    video_path: Path,
    t_sec: float,
    *,
    caps: Any = None,
    governor: Any = None,
) -> Any:
    """按时间戳抓取单帧原始画面 缺 ffmpeg 时回退 OpenCV"""
    import cv2
    import numpy as np

    if caps is not None:
        try:
            import replay_video_decoder as rvd

            info = rvd.probe_video_info(video_path)
            if info is not None:
                vw, vh, total_d, _ = info
                safe_t = max(0.0, min(t_sec, max(0.0, total_d - 0.05))) if total_d > 0.1 else max(0.0, t_sec)
                cmd = [
                    str(caps.path), "-hide_banner", "-loglevel", "error", "-threads", "1",
                    "-ss", f"{safe_t:.3f}", "-i", str(video_path),
                    "-frames:v", "1", "-an", "-sn", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
                ]
                flags = governor.creation_flags() if governor else int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags)
                if governor:
                    governor.register_process(proc)
                try:
                    if proc.stdout is not None:
                        raw = proc.stdout.read(vw * vh * 3)
                        if len(raw) == vw * vh * 3:
                            return np.frombuffer(raw, dtype=np.uint8).reshape((vh, vw, 3)).copy()
                finally:
                    if proc.stdout:
                        proc.stdout.close()
                    try:
                        proc.wait(timeout=8)
                    except Exception:
                        proc.kill()
                    if governor:
                        governor.unregister_process(proc)
        except Exception:
            pass

    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_sec) * 1000.0)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def _frame_stats(thumb_bgr: Any) -> dict[str, float]:
    """计算缩略图亮度 饱和度与底部选角条活性统计"""
    import cv2

    h, w = thumb_bgr.shape[:2]
    gray = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2GRAY) if thumb_bgr.ndim == 3 else thumb_bgr
    hsv = cv2.cvtColor(thumb_bgr, cv2.COLOR_BGR2HSV) if thumb_bgr.ndim == 3 else None

    bot_g = gray[int(h * 0.72) : int(h * 0.96), int(w * 0.12) : int(w * 0.88)]
    top_g = gray[int(h * 0.04) : int(h * 0.16), int(w * 0.25) : int(w * 0.75)]
    ctr_g = gray[int(h * 0.20) : int(h * 0.72), int(w * 0.18) : int(w * 0.82)]

    bot_sat = float(hsv[int(h * 0.72) : int(h * 0.96), int(w * 0.12) : int(w * 0.88), 1].mean()) if hsv is not None else 0.0
    ctr_sat = float(hsv[int(h * 0.20) : int(h * 0.72), int(w * 0.18) : int(w * 0.82), 1].mean()) if hsv is not None else 0.0

    mean_l = float(gray.mean())
    std_l = float(gray.std())
    return {
        "mean_luma": mean_l,
        "std_luma": std_l,
        "bot_sat": bot_sat,
        "bot_std": float(bot_g.std()) if bot_g.size else 0.0,
        "top_luma": float(top_g.mean()) if top_g.size else mean_l,
        "ctr_luma": float(ctr_g.mean()) if ctr_g.size else mean_l,
        "ctr_sat": ctr_sat,
        "dark": 1.0 if (mean_l < 26.0 and std_l < 18.0) else 0.0,
    }


def _match_pick_order(
    video_path: Path,
    ls_start: float,
    ls_end: float,
    known_squad_legends: Sequence[str],
    *,
    caps: Any = None,
    governor: Any = None,
) -> list[dict[str, Any]]:
    """至多抓取三帧并用现有边缘模板在已知小队传奇内保守匹配选角顺序"""
    try:
        import cv2
        import legends as legends_mod
        from screens import match as tmpl_match
        from screens import outline
    except Exception:
        return []

    det = legends_mod.LegendDetector()
    restricted_raw = {k: det.raw[k] for k in known_squad_legends if k in det.raw}
    if len(restricted_raw) < 2:
        return []

    span = ls_end - ls_start
    sample_ts = [ls_start + span * f for f in (0.18, 0.50, 0.82)]
    used_keys: set[str] = set()
    picks: list[dict[str, Any]] = []

    for slot_i, t_val in enumerate(sample_ts, 1):
        frame = _grab_frame_at_sec(video_path, t_val, caps=caps, governor=governor)
        if frame is None or frame.size == 0:
            continue
        fh, fw = frame.shape[:2]
        # 裁取底部选角卡片条带并按三席位分段匹配
        y0, y1 = int(fh * 0.72), int(fh * 0.96)
        sx0 = int(fw * (0.20 + (slot_i - 1) * 0.20))
        sx1 = int(fw * (0.40 + (slot_i - 1) * 0.20))
        crop = frame[y0:y1, sx0:sx1]
        if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
            continue
        reg_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        reg_edge = outline(reg_gray)

        scored: list[tuple[str, float]] = []
        for key, raw_tpl in restricted_raw.items():
            if key in used_keys:
                continue
            best_s = -1.0
            for scale in (0.65, 0.85, 1.0, 1.25):
                tw = max(8, int(round(raw_tpl.shape[1] * scale)))
                th = max(8, int(round(raw_tpl.shape[0] * scale)))
                if th >= reg_edge.shape[0] or tw >= reg_edge.shape[1]:
                    continue
                t_edge = outline(cv2.resize(raw_tpl, (tw, th), interpolation=cv2.INTER_AREA))
                sc = float(tmpl_match(reg_edge, t_edge).max())
                if sc > best_s:
                    best_s = sc
            if best_s > -1.0:
                scored.append((key, best_s))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        if not scored:
            continue
        best_k, top_s = scored[0]
        second_s = scored[1][1] if len(scored) > 1 else -1.0
        if top_s >= 0.52 and (top_s - second_s) >= 0.15:
            used_keys.add(best_k)
            picks.append(
                {
                    "slot": slot_i,
                    "t": round(float(t_val), 2),
                    "legend": best_k,
                    "legend_zh": det.name(best_k),
                    "conf": round(float(top_s), 3),
                }
            )

    return picks if len(picks) >= 2 else []


def detect_pregame_phases(
    probe_frames: Sequence[tuple[float, Any]],
    *,
    t_dropship_start: float | None,
    t_landing: float | None = None,
    video_path: Path | None = None,
    known_squad_legends: Sequence[str] | None = None,
    caps: Any = None,
    governor: Any = None,
) -> dict[str, Any]:
    """用开局缩略图纯像素统计切分等待 选角 捍卫者展示与运输机阶段"""
    if t_dropship_start is None or float(t_dropship_start) < 5.0:
        return {"available": False}

    t_ds = float(t_dropship_start)
    pre_items = sorted(
        ((float(t), img) for t, img in probe_frames if img is not None and 0.0 <= float(t) < t_ds),
        key=lambda x: x[0],
    )

    phases: list[dict[str, Any]] = []
    ls_bounds: tuple[float, float] | None = None

    if len(pre_items) >= 3:
        ts = [x[0] for x in pre_items]
        stats = [_frame_stats(x[1]) for x in pre_items]
        n = len(stats)

        def _med3(key: str, idx: int) -> float:
            vals = sorted(stats[k][key] for k in range(max(0, idx - 1), min(n, idx + 2)))
            return vals[len(vals) // 2]

        is_sel = [
            (_med3("dark", i) < 0.5) and (_med3("bot_sat", i) >= 36.0) and (_med3("bot_std", i) >= 26.0)
            for i in range(n)
        ]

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
            if (j - i + 1) >= 2:
                dur = ts[j] - ts[i]
                if best_span is None or dur > (ts[best_span[1]] - ts[best_span[0]]):
                    best_span = (i, j)
            i = j + 1

        if best_span is not None:
            si, sj = best_span
            ls_t0 = ts[si]
            ls_t1 = ts[sj + 1] if (sj + 1 < n) else t_ds
            ls_bounds = (ls_t0, ls_t1)
            if ls_t0 >= 1.0:
                phases.append({"phase": "waiting", "key": "waiting", "label": "等待选角", "t_start": 0.0, "t_end": round(ls_t0, 2)})
            if ls_t1 - ls_t0 >= 1.0:
                phases.append({"phase": "legend_select", "key": "legend_select", "label": "选角中", "t_start": round(ls_t0, 2), "t_end": round(ls_t1, 2)})
            if t_ds - ls_t1 >= 1.0:
                phases.append({"phase": "squad_banner", "key": "squad_banner", "label": "捍卫者展示", "t_start": round(ls_t1, 2), "t_end": round(t_ds, 2)})
        else:
            # 未检出明显高饱和选角条时 按尾部暗帧切换切出捍卫者展示
            dark_idxs = [k for k in range(n) if stats[k]["dark"] >= 0.5]
            cut_t: float | None = None
            for dk in reversed(dark_idxs):
                if 2.0 <= t_ds - ts[dk] <= 24.0:
                    cut_t = ts[dk]
                    break
            if cut_t is not None and cut_t >= 1.0:
                phases.append({"phase": "waiting", "key": "waiting", "label": "等待选角", "t_start": 0.0, "t_end": round(cut_t, 2)})
                phases.append({"phase": "squad_banner", "key": "squad_banner", "label": "捍卫者展示", "t_start": round(cut_t, 2), "t_end": round(t_ds, 2)})
            else:
                phases.append({"phase": "waiting", "key": "waiting", "label": "等待选角", "t_start": 0.0, "t_end": round(t_ds, 2)})
    else:
        phases.append({"phase": "waiting", "key": "waiting", "label": "等待选角", "t_start": 0.0, "t_end": round(t_ds, 2)})

    if t_landing is not None and float(t_landing) > t_ds + 1.0:
        phases.append({"phase": "dropship", "key": "dropship", "label": "运输机起跳", "t_start": round(t_ds, 2), "t_end": round(float(t_landing), 2)})

    pick_order: list[dict[str, Any]] = []
    if (
        ls_bounds is not None
        and (ls_bounds[1] - ls_bounds[0]) >= 12.0
        and video_path is not None
        and known_squad_legends
        and len(known_squad_legends) >= 2
    ):
        pick_order = _match_pick_order(
            video_path,
            ls_bounds[0],
            ls_bounds[1],
            known_squad_legends,
            caps=caps,
            governor=governor,
        )

    return {
        "available": True,
        "t_dropship_start": round(t_ds, 2),
        "t_landing": round(float(t_landing), 2) if t_landing is not None else None,
        "phases": phases,
        "pick_order": pick_order,
    }
