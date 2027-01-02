"""赛后复盘分析核心：统一构建 v3.1 .replay.json、离线录像回扫与双视角协同诊断。

单点收口所有赛后时间轴组装逻辑，供以下两条路径共用：
1. match_replay_buffer.SealedMatchBuffer（局内黑盒轻量切片 -> 终局 <0.5s 原子封存，无录像也可用）
2. analyze_video_to_replay（已封装 MP4 录像经 evo-ffmpeg 离线单次硬解回扫）

严格遵守原则 1（零注入、零游戏内浮层）、原则 2（仅赛后后台运行）与原则 4（读不出填 null 不填 0）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

import hud as hud_mod
import layout
import minimap_vo
import recorder
import replay_audio_events
import replay_governor
import replay_io
import replay_pregame
import replay_video_decoder
from crnn_runtime import (
    CrnnInferencer,
    get_canonical_hud_cropper,
    get_shared_crnn_inferencer,
    parse_clock_seconds,
    read_game_priors,
)
from replay_crops import (
    FULLMAP_JPEG_QUALITY,
    FULLMAP_MIN_INTERVAL_SEC,
    FULLMAP_SIZE,
    MAX_FULLMAP_FRAMES,
    MINIMAP_BGR_INTERVAL_SEC,
    MINIMAP_BGR_MAX_INTERVAL_SEC,
    MINIMAP_BGR_MIN_INTERVAL_SEC,
    RING_PHASE_SAMPLE_INTERVAL_SEC,
    RING_PHASE_TEMPLATES_PATH,
    VITALS_SWATCH_INTERVAL_SEC,
    _crop_region_from_layout,
    _load_ring_phase_templates,
    detect_ring_closing,
    extract_clock_crop,
    extract_compass_heading_crop,
    extract_fullmap_512_jpeg,
    extract_hud_field_crops,
    extract_minimap_160_bgr,
    extract_minimap_96_and_160_bgr,
    extract_minimap_96_bgr,
    extract_minimap_96_gray,
    has_minimap_frame,
    is_fullmap_open,
    is_fullmap_open_probe_160x90,
    is_minimap_steady,
    load_map_calibration,
    read_ring_phase_badge,
    read_ring_phase_badge_crop,
    set_fullmap_detector,
    set_map_register_module,
    try_load_map_register,
    try_load_micro_hud,
)
from replay_io import (
    BY_MATCH_DIR_NAME,
    LATEST_INDEX_NAME,
    MAIN_MAP_SLUGS,
    MAX_REPLAY_FILES,
    REPLAY_GZ_SUFFIX,
    REPLAY_SUFFIX,
    REPLAYS_DIR_NAME,
    SCHEMA_VERSION,
    atomic_write_json,
    atomic_write_replay,
    by_match_dir,
    dev_fixtures_dir,
    find_map_backdrop,
    is_replay_filename,
    link_replay_to_match,
    list_available_map_backdrops,
    list_map_variants,
    match_replay_links,
    prune_old_replays,
    replay_path_for_video,
    replays_root,
    strip_replay_suffix,
)
from replay_telemetry import (
    ANALYSIS_REVISION,
    CRNN_INFER_WIDTH,
    _MAP_ALIASES,
    _WEAPON_LABELS,
    _attach_fight_formations,
    _build_combat_tags,
    _build_knocked_windows,
    _build_ring_decisions,
    _filter_ring_clocks,
    _fmt_ring_clock_str,
    _primary_weapon_for_window,
    _stabilize_continuous_telemetry,
    build_replay_payload,
    compute_duo_synergy,
    normalize_replay_payload,
    resolve_map_info,
    synthesize_micro_hud_analytics,
)
from replay_trajectory import (
    _bridge_gps_tunnel_estimates,
    _classify_true_skydive_mask,
    _find_nearby_minimap_for_fullmap,
    _obj_field,
    _serialize_anchor,
    register_sealed_trajectory,
)

__all__ = [
    "ANALYSIS_REVISION",
    "BY_MATCH_DIR_NAME",
    "CRNN_INFER_WIDTH",
    "FULLMAP_JPEG_QUALITY",
    "FULLMAP_MIN_INTERVAL_SEC",
    "FULLMAP_SIZE",
    "LATEST_INDEX_NAME",
    "MAIN_MAP_SLUGS",
    "MAX_FULLMAP_FRAMES",
    "MAX_REPLAY_FILES",
    "MINIMAP_BGR_INTERVAL_SEC",
    "MINIMAP_BGR_MAX_INTERVAL_SEC",
    "MINIMAP_BGR_MIN_INTERVAL_SEC",
    "REPLAYS_DIR_NAME",
    "REPLAY_GZ_SUFFIX",
    "REPLAY_SUFFIX",
    "RING_PHASE_SAMPLE_INTERVAL_SEC",
    "RING_PHASE_TEMPLATES_PATH",
    "SCHEMA_VERSION",
    "VITALS_SWATCH_INTERVAL_SEC",
    "_MAP_ALIASES",
    "_WEAPON_LABELS",
    "_attach_fight_formations",
    "_bridge_gps_tunnel_estimates",
    "_build_combat_tags",
    "_build_ring_decisions",
    "_classify_true_skydive_mask",
    "_crop_region_from_layout",
    "_filter_ring_clocks",
    "_find_nearby_minimap_for_fullmap",
    "_fmt_ring_clock_str",
    "_load_ring_phase_templates",
    "_obj_field",
    "_primary_weapon_for_window",
    "_serialize_anchor",
    "_stabilize_continuous_telemetry",
    "analyze_video_to_replay",
    "atomic_write_json",
    "atomic_write_replay",
    "build_replay_payload",
    "by_match_dir",
    "compute_duo_synergy",
    "detect_ring_closing",
    "dev_fixtures_dir",
    "extract_clock_crop",
    "extract_compass_heading_crop",
    "extract_fullmap_512_jpeg",
    "extract_hud_field_crops",
    "extract_minimap_96_bgr",
    "extract_minimap_96_gray",
    "find_map_backdrop",
    "has_minimap_frame",
    "is_fullmap_open",
    "is_fullmap_open_probe_160x90",
    "is_minimap_steady",
    "is_replay_filename",
    "link_replay_to_match",
    "list_available_map_backdrops",
    "list_dev_fixtures",
    "list_map_variants",
    "load_dev_fixture",
    "load_latest_replay",
    "load_map_calibration",
    "load_replay_by_match_id",
    "load_replay_file",
    "match_replay_links",
    "normalize_replay_payload",
    "prune_old_replays",
    "read_ring_phase_badge",
    "read_ring_phase_badge_crop",
    "register_sealed_trajectory",
    "replay_path_for_video",
    "replays_root",
    "resolve_map_info",
    "set_fullmap_detector",
    "set_map_register_module",
    "strip_replay_suffix",
    "synthesize_micro_hud_analytics",
    "try_load_map_register",
    "try_load_micro_hud",
]


def list_dev_fixtures() -> list[dict[str, Any]]:
    root = dev_fixtures_dir()
    if root is None:
        return []
    out: list[dict[str, Any]] = []
    for fp in sorted(root.iterdir()):
        if not fp.is_file() or not is_replay_filename(fp.name):
            continue
        data = load_replay_file(fp)
        if data is None:
            continue
        s = data.get("summary") or {}
        out.append(
            {
                "name": fp.name,
                "stem": strip_replay_suffix(fp.name),
                "map_label": data.get("map_label") or "未知地图",
                "duration": data.get("duration") or 0,
                "segments_count": s.get("segments_count") or 0,
                "fights_count": s.get("fights_count") or 0,
                "final_damage": s.get("final_damage"),
                "final_kills": s.get("final_kills"),
            }
        )
    return out


def load_dev_fixture(name: str) -> dict[str, Any] | None:
    root = dev_fixtures_dir()
    if root is None or not isinstance(name, str):
        return None
    clean = name.strip()
    if not clean or not is_replay_filename(clean) or "/" in clean or "\\" in clean or ".." in clean:
        return None
    target = (root / clean).resolve()
    if target.parent != root.resolve():
        return None
    return load_replay_file(target)


def load_replay_file(path: str | Path, *, expand_samples: bool = True) -> dict[str, Any] | None:
    return replay_io.load_replay_file(path, normalizer=normalize_replay_payload, expand_samples=expand_samples)


def load_replay_by_match_id(match_id: int, *, base_dir: Path | None = None) -> dict[str, Any] | None:
    return replay_io.load_replay_by_match_id(match_id, base_dir=base_dir, normalizer=normalize_replay_payload)


def load_latest_replay(base_dir: Path | None = None) -> dict[str, Any] | None:
    return replay_io.load_latest_replay(base_dir=base_dir, normalizer=normalize_replay_payload)


def _probe_video_dims(video_path: Path) -> tuple[int, int] | None:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h) if w > 0 and h > 0 else None
    finally:
        cap.release()


def _detect_video_aspect(
    video_path: Path,
    vw: int,
    vh: int,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> float | None:
    """在录像窗中段抽 3 帧试探常见比例（原比例 / 16:10 / 4:3） 选 6 图标锚点命中最多的一档。"""
    cropper = get_canonical_hud_cropper()
    if cropper is None:
        return None
    cap = cv2.VideoCapture(str(video_path))
    samples: list[np.ndarray] = []
    try:
        if not cap.isOpened():
            return None
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        if total_frames <= 10:
            return None
        lo_f = max(0, int(round((start_sec or 0.0) * src_fps)))
        hi_f = min(total_frames - 1, int(round(end_sec * src_fps))) if end_sec is not None else (total_frames - 1)
        if hi_f <= lo_f + 5:
            lo_f, hi_f = 0, total_frames - 1
        span_f = hi_f - lo_f
        for frac in (0.20, 0.35, 0.50, 0.65, 0.80):
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo_f + int(span_f * frac))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                samples.append(frame)
    finally:
        cap.release()
    if not samples:
        return None
    top_cfg = hud_mod.load_config(hud_mod.CONFIG_NAME)
    base = tuple(top_cfg["base_resolution"])
    top_box = top_cfg["top_right"]["box"]
    top_anchor = top_cfg["top_right"].get("anchor")
    prev_aspect = layout.game_aspect()
    best_ratio: float | None = None
    best_score = -1
    try:
        for cand in (None, 16.0 / 10.0, 4.0 / 3.0):
            mm_hits = sum(1 for f in samples if has_minimap_frame(f, game_ratio=cand))
            layout.set_game_aspect(cand)
            m = layout.Mapping((vh, vw), base, top_anchor)
            x0, y0, x1, y1 = m.box(top_box)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(vw, x1), min(vh, y1)
            top_hits = 0
            if x1 - x0 >= 60 and y1 - y0 >= 20:
                top_hits = sum(len(cropper.crop_strip(f[y0:y1, x0:x1])) for f in samples)
            score = mm_hits * 3 + top_hits
            if score > best_score:
                best_score = score
                best_ratio = cand
    finally:
        layout.set_game_aspect(prev_aspect)
    return best_ratio if best_score > 0 else None


def _extract_video_hud_strips(
    video_path: Path,
    *,
    fps: float = 2.0,
    game_ratio: float | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> tuple[list[tuple[float, np.ndarray, np.ndarray | None, bool | None]], tuple[int, int], float | None]:
    """使用 Evo 精简版 ffmpeg 单次按固定 fps 抽右上角条带 严格仅用白名单滤镜，支持按单局时间窗切片。"""
    dims = _probe_video_dims(video_path)
    if dims is None:
        raise RuntimeError(f"无法读取录像分辨率: {video_path}")
    vw, vh = dims
    eff_ratio = game_ratio if game_ratio is not None else _detect_video_aspect(
        video_path, vw, vh, start_sec=start_sec, end_sec=end_sec
    )
    top_cfg = hud_mod.load_config(hud_mod.CONFIG_NAME)
    base = tuple(top_cfg["base_resolution"])
    top_box = top_cfg["top_right"]["box"]
    top_anchor = top_cfg["top_right"].get("anchor")
    prev_aspect = layout.game_aspect()
    try:
        layout.set_game_aspect(eff_ratio)
        top_map = layout.Mapping((vh, vw), base, top_anchor)
        tx0, ty0, tx1, ty1 = top_map.box(top_box)
    finally:
        layout.set_game_aspect(prev_aspect)
    tx0, ty0 = max(0, (tx0 // 2) * 2), max(0, (ty0 // 2) * 2)
    tw = max(16, min(vw - tx0, ((tx1 - tx0 + 1) // 2) * 2))
    th = max(16, min(vh - ty0, ((ty1 - ty0 + 1) // 2) * 2))
    out_w, out_h = 585, 120

    ffmpeg = recorder.find_ffmpeg()
    if ffmpeg:
        vf = f"fps={fps:g}:start_time=0,crop={tw}:{th}:{tx0}:{ty0},scale={out_w}:{out_h}:flags=fast_bilinear"
        cmd = [str(ffmpeg), "-hide_banner", "-loglevel", "error"]
        if start_sec is not None and start_sec > 0:
            cmd.extend(["-ss", f"{float(start_sec):.3f}"])
        cmd.extend(["-i", str(video_path)])
        if end_sec is not None:
            clip_dur = float(end_sec) - float(start_sec or 0.0)
            if clip_dur > 0:
                cmd.extend(["-t", f"{clip_dur:.3f}"])
        cmd.extend(["-an", "-sn", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=creation)
        frame_bytes = out_w * out_h * 3
        frames: list[tuple[float, np.ndarray, np.ndarray | None, bool | None]] = []
        idx = 0
        try:
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                strip = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
                frames.append((idx / float(fps), strip, None, None))
                idx += 1
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=3)
            except Exception:
                pass
        if frames:
            return frames, (vw, vh), eff_ratio

    # 兜底方案 缺 ffmpeg 时用 OpenCV 跳帧读取
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        step = max(1, round(src_fps / max(fps, 0.25)))
        t0_win = float(start_sec or 0.0)
        if t0_win > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, t0_win * 1000.0)
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_abs = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            if t_abs <= 0.0 and fidx > 0:
                t_abs = fidx / float(src_fps)
            if end_sec is not None and t_abs > float(end_sec):
                break
            if fidx % step == 0:
                strip = cv2.resize(frame[ty0 : ty0 + th, tx0 : tx0 + tw], (out_w, out_h), interpolation=cv2.INTER_AREA)
                clk, closing = extract_clock_crop(frame, game_ratio=eff_ratio)
                frames.append((max(0.0, t_abs - t0_win), strip, clk, closing))
            fidx += 1
    finally:
        cap.release()
    return frames, (vw, vh), eff_ratio


def _segments_from_events(events: Sequence[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    """离线录像有 dead/respawned 旁车事件时自动切出复活多段，剔除死亡观战期间跨图假连线。"""
    dur = max(0.0, float(duration))
    segs: list[dict[str, Any]] = []
    seg_id = 0
    cur_start = 0.0
    alive = True
    for ev in sorted(
        (e for e in (events or ()) if isinstance(e, dict) and isinstance(e.get("t"), (int, float))),
        key=lambda e: float(e["t"]),
    ):
        kind = str(ev.get("type") or ev.get("kind") or "")
        t_ev = max(0.0, min(dur, float(ev["t"])))
        if kind == "dead" and alive:
            if t_ev > cur_start:
                segs.append({"segment_id": seg_id, "state": "alive", "t_start": round(cur_start, 3), "t_end": round(t_ev, 3)})
            alive = False
        elif kind == "respawned" and not alive:
            seg_id += 1
            cur_start = t_ev
            alive = True
    if alive and dur >= cur_start:
        segs.append({"segment_id": seg_id, "state": "alive", "t_start": round(cur_start, 3), "t_end": round(dur, 3)})
    return segs or [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": round(dur, 3)}]


def _segment_for_time(t_val: float, segments: Sequence[dict[str, Any]]) -> int | None:
    """按存活段起止时间查 segment_id；落在死亡观战空窗期返回 None。"""
    if not segments:
        return 0
    for seg in segments:
        if float(seg["t_start"]) - 0.5 <= t_val <= float(seg["t_end"]) + 0.5:
            return int(seg["segment_id"])
    return None


def _scan_video_map_channel(
    video_path: Path,
    *,
    fps: float = 1.0,
    game_ratio: float | None = None,
    inferencer: CrnnInferencer | None = None,
    minimap_rotate: bool | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    segments: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """离线录像第二路扫描：抽取 96x96 小地图（平稳窗 BGR）、队友点列表、血甲 1D、缩圈时钟/圈号、指南针与 M 键锚点帧。"""
    cap = cv2.VideoCapture(str(video_path))
    mm_slots: list[dict[str, Any]] = []
    fullmap_frames: list[dict[str, Any]] = []
    vitals_ticks: list[Any] = []
    last_fm_t = -1e9
    last_bgr_t = -1e9
    last_phase_t = -1e9
    last_swatch_t = -1e9
    prev_mm_gray: np.ndarray | None = None
    prev_closing: bool | None = None
    mh = try_load_micro_hud()
    t0_win = float(start_sec or 0.0)
    try:
        if not cap.isOpened():
            return {"mm_slots": [], "vo_steps": [], "skydive_mask": [], "fullmap_frames": [], "blobs_per_frame": [], "vitals_ticks": []}
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        step = max(1, round(src_fps / max(float(fps), 0.25)))
        if t0_win > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, t0_win * 1000.0)
        fidx = 0
        while True:
            if fidx % step != 0:
                if not cap.grab():
                    break
                fidx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            t_abs = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            if t_abs <= 0.0 and fidx > 0:
                t_abs = fidx / float(src_fps)
            if end_sec is not None and t_abs > float(end_sec):
                break
            if True:
                t_sec = max(0.0, t_abs - t0_win)
                seg_cur = _segment_for_time(t_sec, segments) if segments else 0
                if seg_cur is None:
                    # 死亡观战空窗期：不采队友小地图与 M 图，避免观战视角污染本人轨迹
                    prev_mm_gray = None
                    fidx += 1
                    continue
                if is_fullmap_open(frame, game_ratio=game_ratio):
                    if (t_sec - last_fm_t) >= FULLMAP_MIN_INTERVAL_SEC - 1e-6:
                        jpg = extract_fullmap_512_jpeg(frame, quality=FULLMAP_JPEG_QUALITY, game_ratio=game_ratio)
                        if jpg:
                            if len(fullmap_frames) >= MAX_FULLMAP_FRAMES:
                                fullmap_frames = fullmap_frames[::2]
                            fullmap_frames.append({"t": round(t_sec, 3), "segment_id": seg_cur, "jpeg": jpg})
                            last_fm_t = t_sec
                else:
                    has_mm = has_minimap_frame(frame, game_ratio=game_ratio)
                    clock_bgr: np.ndarray | None = None
                    ring_closing = False
                    ring_phase: int | None = None
                    mm_blobs: list[Any] = []
                    mm_bgr_96: np.ndarray | None = None
                    mm_bgr_160: np.ndarray | None = None
                    if has_mm:
                        mm_bgr, mm_bgr_160 = extract_minimap_96_and_160_bgr(frame, game_ratio=game_ratio)
                        if mm_bgr is not None:
                            mm_bgr_96 = mm_bgr
                            if mh is not None:
                                mm_blobs = mh.extract_minimap_teammate_blobs_96(mm_bgr, is_rot=bool(minimap_rotate))
                            mm_gray = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2GRAY)
                            dt_bgr = t_sec - last_bgr_t
                            want_bgr = (dt_bgr >= MINIMAP_BGR_MAX_INTERVAL_SEC - 1e-6) or (
                                dt_bgr >= MINIMAP_BGR_MIN_INTERVAL_SEC - 1e-6 and is_minimap_steady(prev_mm_gray, mm_gray)
                            )
                            mm_frame = mm_bgr if want_bgr else mm_gray
                            if want_bgr:
                                last_bgr_t = t_sec
                            prev_mm_gray = mm_gray
                        else:
                            mm_frame = None
                        clock_bgr, ring_closing = extract_clock_crop(frame, game_ratio=game_ratio)
                        if not ring_closing and (
                            (t_sec - last_phase_t) >= RING_PHASE_SAMPLE_INTERVAL_SEC - 1e-6
                            or prev_closing is True
                        ):
                            rp, _ = read_ring_phase_badge(frame, game_ratio=game_ratio, ring_closing=False)
                            if rp is not None:
                                ring_phase = rp
                                last_phase_t = t_sec
                        prev_closing = ring_closing
                        if mh is not None:
                            want_sw = (t_sec - last_swatch_t) >= VITALS_SWATCH_INTERVAL_SEC - 1e-6
                            vt = mh.extract_squad_vitals_1d(
                                frame,
                                t_sec=t_sec,
                                segment_id=seg_cur,
                                aspect=game_ratio,
                                read_teammates=True,
                                sample_swatches=want_sw,
                            )
                            if vt.valid:
                                vitals_ticks.append(vt)
                                if want_sw and (vt.mate1_hue is not None or vt.mate2_hue is not None):
                                    last_swatch_t = t_sec
                    else:
                        mm_frame = None
                        prev_mm_gray = None
                    cmp_bgr = extract_compass_heading_crop(frame, game_ratio=game_ratio) if has_mm else None
                    mm_slots.append(
                        {
                            "t": round(t_sec, 3),
                            "segment_id": seg_cur,
                            "frame_96": mm_frame,
                            "mm_bgr_96": mm_bgr_96,
                            "mm_bgr_160": mm_bgr_160,
                            "has_minimap": bool(has_mm and mm_frame is not None),
                            "compass_bgr": cmp_bgr,
                            "clock_bgr": clock_bgr,
                            "ring_closing": ring_closing if has_mm else None,
                            "ring_phase": ring_phase,
                            "blobs": mm_blobs,
                        }
                    )
            fidx += 1
    finally:
        cap.release()

    return _finalize_map_slots(
        mm_slots,
        fullmap_frames=fullmap_frames,
        vitals_ticks=vitals_ticks,
        inferencer=inferencer,
        minimap_rotate=minimap_rotate,
    )


def _finalize_map_slots(
    mm_slots: list[dict[str, Any]],
    *,
    fullmap_frames: list[dict[str, Any]],
    vitals_ticks: list[Any],
    inferencer: CrnnInferencer | None = None,
    minimap_rotate: bool | None = None,
) -> dict[str, Any]:
    """将解码产出的小地图槽位统一执行指南针与缩圈时钟识别 VO 里程计与时钟滤波"""
    if not mm_slots:
        return {
            "mm_slots": [],
            "frames_96": [],
            "frames_bgr_96": [],
            "frames_bgr_160": [],
            "vo_steps": [],
            "headings_deg": [],
            "skydive_mask": [],
            "fullmap_frames": fullmap_frames,
            "ring_t_secs": [],
            "ring_clock_secs": [],
            "ring_closings": [],
            "ring_phases": [],
            "blobs_per_frame": [],
            "vitals_ticks": vitals_ticks,
        }

    valid_idx = [i for i, s in enumerate(mm_slots) if s["has_minimap"] and s["frame_96"] is not None]
    headings_valid: list[float | None] = [None] * len(valid_idx)
    clocks_valid: list[int | None] = [None] * len(valid_idx)
    if inferencer is not None and valid_idx:
        crops_batch: list[np.ndarray] = []
        fields_batch: list[str] = []
        refs_batch: list[tuple[int, str]] = []
        for pos, slot_i in enumerate(valid_idx):
            cb = mm_slots[slot_i].get("compass_bgr")
            if cb is not None and cb.size:
                crops_batch.append(cb)
                fields_batch.append("compass_heading")
                refs_batch.append((pos, "compass_heading"))
            ck = mm_slots[slot_i].get("clock_bgr")
            if ck is not None and ck.size:
                crops_batch.append(ck)
                fields_batch.append("ring_clock")
                refs_batch.append((pos, "ring_clock"))
        for start in range(0, len(crops_batch), 256):
            sub_c = crops_batch[start : start + 256]
            sub_f = fields_batch[start : start + 256]
            decs = inferencer.infer_crops(sub_c, fields=sub_f, width=CRNN_INFER_WIDTH)
            for (pos, fname), dec in zip(refs_batch[start : start + 256], decs):
                if dec.rejected:
                    continue
                if fname == "compass_heading":
                    try:
                        headings_valid[pos] = float(int(dec.text))
                    except ValueError:
                        pass
                elif fname == "ring_clock":
                    clocks_valid[pos] = parse_clock_seconds(dec.text)
    # 识别结束后立即释放指南针与时钟裁片 引用归零降低内存峰值
    for slot in mm_slots:
        slot.pop("compass_bgr", None)
        slot.pop("clock_bgr", None)

    vo_valid = (
        minimap_vo.estimate_trajectory_odometry(
            [mm_slots[i]["frame_96"] for i in valid_idx],
            [mm_slots[i]["t"] for i in valid_idx],
            [mm_slots[i]["segment_id"] for i in valid_idx],
            headings_deg=headings_valid,
            minimap_rotate=minimap_rotate,
        )
        if valid_idx
        else []
    )
    vo_by_slot: dict[int, tuple[minimap_vo.VoStep, float | None, int | None]] = {
        slot_i: (st, hdg, ck) for slot_i, st, hdg, ck in zip(valid_idx, vo_valid, headings_valid, clocks_valid)
    }

    has_any_160 = any(slot.get("mm_bgr_160") is not None for slot in mm_slots)
    aligned_steps: list[minimap_vo.VoStep] = []
    aligned_frames: list[np.ndarray] = []
    aligned_bgr_96: list[np.ndarray | None] = []
    aligned_bgr_160: list[np.ndarray | None] = []
    aligned_headings: list[float | None] = []
    aligned_clocks_raw: list[tuple[float, int | None, bool | None]] = []
    aligned_phases: list[int | None] = []
    skydive_mask: list[bool] = []
    zero_frame = np.zeros((minimap_vo.VO_SIZE, minimap_vo.VO_SIZE), dtype=np.uint8)
    last_cum_x, last_cum_y = 0.0, 0.0
    last_seg_id: int | None = None
    for i, slot in enumerate(mm_slots):
        cur_seg = int(slot["segment_id"])
        if last_seg_id != cur_seg:
            last_cum_x, last_cum_y = 0.0, 0.0
            last_seg_id = cur_seg
        if i in vo_by_slot:
            st, hdg, ck = vo_by_slot[i]
            last_cum_x, last_cum_y = float(st.cum_x_px), float(st.cum_y_px)
            aligned_steps.append(st)
            aligned_frames.append(slot["frame_96"])
            if not has_any_160:
                aligned_bgr_96.append(slot.get("mm_bgr_96"))
            aligned_bgr_160.append(slot.get("mm_bgr_160"))
            aligned_headings.append(hdg if hdg is not None else st.heading_deg)
            aligned_clocks_raw.append((float(slot["t"]), ck, slot.get("ring_closing")))
            aligned_phases.append(slot.get("ring_phase"))
            skydive_mask.append(False)
        else:
            aligned_steps.append(
                minimap_vo.VoStep(
                    t=float(slot["t"]),
                    segment_id=cur_seg,
                    dx_px=None,
                    dy_px=None,
                    cum_x_px=last_cum_x,
                    cum_y_px=last_cum_y,
                    method="skydive",
                    state="skydive",
                    confidence=0.0,
                    inliers=0,
                    psr=0.0,
                    dt=0.0,
                )
            )
            aligned_frames.append(zero_frame)
            if not has_any_160:
                aligned_bgr_96.append(None)
            aligned_bgr_160.append(None)
            aligned_headings.append(None)
            aligned_clocks_raw.append((float(slot["t"]), None, None))
            aligned_phases.append(None)
            skydive_mask.append(True)

    clk_filtered = _filter_ring_clocks(aligned_clocks_raw)
    ring_t_secs = [float(s["t"]) for s in mm_slots]
    ring_clock_secs = [c[0] for c in clk_filtered]
    ring_closings = [c[2] for c in clk_filtered]

    return {
        "mm_slots": mm_slots,
        "frames_96": aligned_frames,
        "frames_bgr_96": aligned_bgr_96,
        "frames_bgr_160": aligned_bgr_160,
        "vo_steps": aligned_steps,
        "headings_deg": aligned_headings,
        "skydive_mask": skydive_mask,
        "fullmap_frames": fullmap_frames,
        "ring_t_secs": ring_t_secs,
        "ring_clock_secs": ring_clock_secs,
        "ring_closings": ring_closings,
        "ring_phases": aligned_phases,
        "blobs_per_frame": [s.get("blobs") or [] for s in mm_slots],
        "vitals_ticks": vitals_ticks,
    }


def _collect_high_freq_windows(
    fights: Sequence[dict[str, Any]],
    events: Sequence[dict[str, Any]],
    vitals_summary: dict[str, Any] | None,
    duration: float,
) -> list[tuple[float, float]]:
    """汇总交火波次 自身碎甲与倒地击杀高能窗口 供高频精解"""
    raw: list[tuple[float, float]] = []
    for fw in fights or ():
        t0 = float(fw.get("t_start") or 0.0)
        t1 = float(fw.get("t_last") or t0)
        raw.append((max(0.0, t0 - 2.0), min(duration, t1 + 3.0)))
    for ev in events or ():
        if str(ev.get("type") or "") in ("knocked", "dead", "kill", "knock"):
            te = float(ev.get("t") or 0.0)
            raw.append((max(0.0, te - 3.0), min(duration, te + 2.5)))
    if isinstance(vitals_summary, dict):
        for tb in vitals_summary.get("self_shield_breaks") or ():
            try:
                t_val = float(tb)
                raw.append((max(0.0, t_val - 2.5), min(duration, t_val + 3.0)))
            except (TypeError, ValueError):
                pass
    if not raw:
        return []
    raw.sort()
    merged: list[tuple[float, float]] = []
    for a, b in raw:
        if b - a < 0.5:
            continue
        if merged and a <= merged[-1][1] + 1.5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    # 限制高频精解总时长上限 避免极端全图乱战局退化为整局高频
    capped: list[tuple[float, float]] = []
    total = 0.0
    for a, b in merged:
        if total >= 140.0:
            break
        take_b = min(b, a + (140.0 - total))
        if take_b > a + 0.5:
            capped.append((round(a, 2), round(take_b, 2)))
            total += take_b - a
    return capped


def _prepare_spectate_slots_and_rings(
    spectate_mm_slots: list[dict[str, Any]],
    *,
    inferencer: CrnnInferencer | None,
) -> tuple[list[dict[str, Any]], list[tuple[float, int | None, bool | None, int | None]]]:
    """识别观战槽位指南针与缩圈时钟 返回可用于轨迹隔离配准的槽位与全局毒圈观测"""
    if not spectate_mm_slots:
        return [], []
    ready: list[dict[str, Any]] = [dict(s) for s in spectate_mm_slots]
    if inferencer is not None:
        crops_b: list[np.ndarray] = []
        fields_b: list[str] = []
        refs_b: list[tuple[int, str]] = []
        for idx, slot in enumerate(ready):
            cb = slot.get("compass_bgr")
            if cb is not None and getattr(cb, "size", 0):
                crops_b.append(cb)
                fields_b.append("compass_heading")
                refs_b.append((idx, "compass_heading"))
            ck = slot.get("clock_bgr")
            if ck is not None and getattr(ck, "size", 0):
                crops_b.append(ck)
                fields_b.append("ring_clock")
                refs_b.append((idx, "ring_clock"))
        for start in range(0, len(crops_b), 256):
            decs = inferencer.infer_crops(
                crops_b[start : start + 256],
                fields=fields_b[start : start + 256],
                width=CRNN_INFER_WIDTH,
            )
            for (idx, fname), dec in zip(refs_b[start : start + 256], decs):
                if dec.rejected:
                    continue
                if fname == "compass_heading":
                    try:
                        ready[idx]["heading_deg"] = float(int(dec.text))
                    except ValueError:
                        pass
                elif fname == "ring_clock":
                    ready[idx]["ring_clock_sec"] = parse_clock_seconds(dec.text)
    # 识别结束后立即释放观战槽位指南针与时钟裁片
    for slot in ready:
        slot.pop("compass_bgr", None)
        slot.pop("clock_bgr", None)
    for raw_slot in spectate_mm_slots:
        raw_slot.pop("compass_bgr", None)
        raw_slot.pop("clock_bgr", None)
    clk_raw = [(float(s["t"]), s.get("ring_clock_sec"), s.get("ring_closing")) for s in ready]
    clk_flt = _filter_ring_clocks(clk_raw)
    ring_obs: list[tuple[float, int | None, bool | None, int | None]] = []
    for slot, flt in zip(ready, clk_flt):
        slot["ring_clock_sec"] = flt[0]
        slot["ring_closing"] = flt[2]
        ring_obs.append((float(slot["t"]), flt[0], flt[2], slot.get("ring_phase")))
    return ready, ring_obs


def _load_legend_zh_map() -> dict[str, str]:
    """读取传奇编号到中文名表 缺文件时安全返回空表"""
    cfg_p = Path(__file__).resolve().parent.parent / "config" / "legends.json"
    try:
        raw = json.loads(cfg_p.read_text(encoding="utf-8")).get("legends") or {}
        return {str(k).lower(): str(v.get("zh") or k) for k, v in raw.items() if isinstance(v, dict)}
    except (OSError, ValueError):
        return {}


def _stabilize_knocked_fused_objs(
    fused_objs: Sequence[Any],
    events: Sequence[dict[str, Any]] | None,
    *,
    vitals_ticks: Sequence[Any] | None = None,
    map_calib: dict[str, Any] | None = None,
) -> list[Any]:
    """在队友检测前补齐倒地红屏丢锁帧的自身位置 保持燕尾标检测连续"""
    if not fused_objs or not hasattr(fused_objs[0], "minimap_xy"):
        return list(fused_objs)
    wins = _build_knocked_windows(events, vitals_ticks=vitals_ticks)
    if not wins:
        return list(fused_objs)
    import dataclasses
    import math

    span_m = float((map_calib or {}).get("span_meters") or 2288.84)
    dead_times = [
        float(e["t"])
        for e in (events or ())
        if isinstance(e, dict)
        and str(e.get("type") or e.get("kind") or "") in ("dead", "eliminated")
        and isinstance(e.get("t"), (int, float))
    ]
    out = list(fused_objs)
    locked = [
        getattr(p, "minimap_xy", None) is not None
        and getattr(p, "minimap_state", None) not in ("lost", "skydive", "estimated", None)
        for p in out
    ]
    n = len(out)
    for i, pt in enumerate(out):
        xy = getattr(pt, "minimap_xy", None)
        st = getattr(pt, "minimap_state", None)
        if xy is not None and st != "lost":
            continue
        t_i = float(getattr(pt, "t", 0.0))
        if not any(a <= t_i <= b for a, b in wins):
            continue
        seg_i = int(getattr(pt, "segment_id", 0))
        prev_pt = None
        for j in range(i - 1, -1, -1):
            if int(getattr(out[j], "segment_id", 0)) != seg_i or (t_i - float(getattr(out[j], "t", 0.0))) > 15.0:
                break
            if locked[j]:
                prev_pt = out[j]
                break
        next_pt = None
        for j in range(i + 1, n):
            if int(getattr(out[j], "segment_id", 0)) != seg_i or (float(getattr(out[j], "t", 0.0)) - t_i) > 15.0:
                break
            if locked[j]:
                next_pt = out[j]
                break
        fill_xy: tuple[float, float] | None = None
        if prev_pt is not None and next_pt is not None:
            px, py = float(prev_pt.minimap_xy[0]), float(prev_pt.minimap_xy[1])
            nx, ny = float(next_pt.minimap_xy[0]), float(next_pt.minimap_xy[1])
            if math.hypot(nx - px, ny - py) * span_m <= 25.0:
                tp, tn = float(prev_pt.t), float(next_pt.t)
                u = max(0.0, min(1.0, (t_i - tp) / (tn - tp))) if tn > tp else 0.0
                fill_xy = (round(px + (nx - px) * u, 5), round(py + (ny - py) * u, 5))
        elif prev_pt is not None and any(0.0 <= dt_x - t_i <= 15.0 for dt_x in dead_times):
            fill_xy = (round(float(prev_pt.minimap_xy[0]), 5), round(float(prev_pt.minimap_xy[1]), 5))
        if fill_xy is not None and dataclasses.is_dataclass(pt):
            out[i] = dataclasses.replace(pt, minimap_xy=fill_xy, minimap_state="estimated")
    return out


def _detect_pregame_bounds(raw_ticks: Sequence[dict[str, Any]]) -> tuple[float | None, float | None]:
    """从逐帧遥测定位运输机起跳与落地时刻"""
    t_ds: float | None = None
    t_land: float | None = None
    for rt in raw_ticks:
        if rt.get("is_spectating"):
            continue
        t_val = float(rt.get("t") or 0.0)
        sq = rt.get("squads_left")
        if t_ds is None and ((isinstance(sq, int) and sq >= 15) or bool(rt.get("has_minimap"))):
            t_ds = t_val
        if (
            t_ds is not None
            and t_land is None
            and t_val >= t_ds
            and rt.get("minimap_state") == "locked"
            and rt.get("minimap_xy") is not None
        ):
            t_land = t_val
            break
    return t_ds, t_land


def analyze_video_to_replay(
    video_path: str | Path,
    *,
    inferencer: CrnnInferencer | None = None,
    fps: float = 2.0,
    game_ratio: float | None = None,
    weapon_holds: list[dict[str, Any]] | None = None,
    write_sidecar: bool = True,
    with_map_track: bool = False,
    map_fps: float = 2.0,
    map_slug: str | None = None,
    base_dir: Path | None = None,
    with_audio_events: bool = False,
    start_sec: float | None = None,
    end_sec: float | None = None,
    minimap_rotate: bool | None = None,
    progress_cb: Any = None,
    governor: replay_governor.AnalyzeResourceGovernor | None = None,
    high_freq_combat: bool = True,
    compress: bool = True,
    match_roster: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """对整局录像执行单次多核流式离线分析 并原子写入压缩复盘文件与摘要索引"""
    def _report(stage: str, label: str, pct: int) -> None:
        if callable(progress_cb):
            try:
                progress_cb(stage, label, int(pct))
            except Exception:
                pass

    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(video)
    engine = inferencer or get_shared_crnn_inferencer()
    if engine is None:
        raise RuntimeError("未找到可用的识别模型（请检查模型目录配置）")

    _report("hud", "正在读取录像与探测参数…", 6)
    sidecar_path = video.with_suffix(".json")
    sidecar = {}
    if sidecar_path.is_file():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            sidecar = {}

    sidecar_events = sidecar.get("events") or []
    info_probe = replay_video_decoder.probe_video_info(video)
    if info_probe is None:
        raise RuntimeError(f"无法读取录像分辨率: {video}")
    vw, vh, total_dur_probe, _ = info_probe
    detected_ratio = game_ratio if game_ratio is not None else _detect_video_aspect(
        video, vw, vh, start_sec=start_sec, end_sec=end_sec
    )
    eff_ratio = detected_ratio if detected_ratio is not None else game_ratio

    t0_win = float(start_sec or 0.0)
    span_est = (
        max(0.0, float(end_sec) - t0_win)
        if (end_sec is not None and float(end_sec) > t0_win)
        else float(sidecar.get("duration") or total_dur_probe or 0.0)
    )
    segments_pre = (
        [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": round(span_est, 3)}]
        if (start_sec is not None or end_sec is not None)
        else _segments_from_events(sidecar_events, span_est)
    )

    own_gov = governor is None
    gov = governor or replay_governor.AnalyzeResourceGovernor()
    if own_gov:
        gov.start()

    audio_events: list[dict[str, Any]] = []
    audio_pool: ThreadPoolExecutor | None = None
    audio_fut = None
    decode_meta: dict[str, Any] = {}
    unified: dict[str, Any] | None = None
    try:
        base_fps = max(float(fps), float(map_fps) if with_map_track else float(fps))
        unified = replay_video_decoder.decode_video_unified(
            video,
            fps=base_fps,
            game_ratio=eff_ratio,
            with_map_track=with_map_track,
            minimap_rotate=minimap_rotate,
            start_sec=start_sec,
            end_sec=end_sec,
            segments=segments_pre if len(segments_pre) > 1 else None,
            inferencer=engine,
            governor=gov,
            progress_cb=_report,
        )

        # 视频多核分片完成后再并发抽音轨 避免 EcoQoS 音频进程在满载阶段饿死超时
        if with_audio_events:
            audio_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-audio")
            audio_fut = audio_pool.submit(
                replay_audio_events.detect_audio_events_from_video,
                video,
                base_dir=base_dir,
            )

        if unified is not None:
            raw_ticks = unified["raw_ticks"]
            decode_meta = dict(unified.get("decode_meta") or {})
        else:
            # 缺少 ffmpeg 时安全回退原有路径
            strips, (vw, vh), detected_ratio = _extract_video_hud_strips(
                video, fps=fps, game_ratio=game_ratio, start_sec=start_sec, end_sec=end_sec
            )
            _report("hud", "正在识别伤害与交火时段…", 26)
            hud = hud_mod.Hud(engine=None)
            top_box = hud.cfg["top_right"]["box"]
            base = tuple(hud.cfg["base_resolution"])
            fake_shape = (int(base[1]), int(base[0]), 3)
            batch_crops: list[np.ndarray] = []
            batch_fields: list[str] = []
            batch_refs: list[tuple[int, str]] = []
            raw_ticks = []
            for idx, (t_sec, strip, clk, closing_i) in enumerate(strips):
                snip = hud_mod.Snip.__new__(hud_mod.Snip)
                snip.map = layout.Mapping(fake_shape, base, hud.cfg["top_right"].get("anchor"))
                snip.custom = False
                snip.sx = 1.0
                snip.box, snip.base = top_box, base
                snip.x0, snip.y0 = int(top_box[0]), int(top_box[1])
                snip.img = strip
                snip.regions = {}
                snip._thumb = None
                field_crops = extract_hud_field_crops(hud, snip)
                raw_ticks.append({"t": t_sec, "segment_id": 0, "ring_closing": closing_i})
                for fname, crop in field_crops.items():
                    batch_crops.append(crop)
                    batch_fields.append(fname)
                    batch_refs.append((idx, fname))
                if clk is not None and clk.size:
                    batch_crops.append(clk)
                    batch_fields.append("ring_clock")
                    batch_refs.append((idx, "ring_clock"))
            for start in range(0, len(batch_crops), 256):
                decoded = engine.infer_crops(
                    batch_crops[start : start + 256],
                    fields=batch_fields[start : start + 256],
                    width=CRNN_INFER_WIDTH,
                )
                for (tick_idx, fname), dec in zip(batch_refs[start : start + 256], decoded):
                    if dec.rejected:
                        continue
                    if fname == "ring_clock":
                        raw_ticks[tick_idx]["ring_clock_sec"] = parse_clock_seconds(dec.text)
                    else:
                        try:
                            raw_ticks[tick_idx][fname] = int(dec.text)
                        except ValueError:
                            pass

        priors_all: dict[str, Any] = {
            **read_game_priors(),
            "video_resolution": [vw, vh],
            **({"detected_aspect_ratio": round(detected_ratio, 4)} if detected_ratio is not None else {}),
        }
        if start_sec is not None or end_sec is not None:
            priors_all["video_window"] = [start_sec, end_sec]
        match_meta = dict(sidecar.get("match") or {})
        if isinstance(match_roster, dict):
            for rk in ("id", "player_name", "legend", "legend_zh", "icon", "teammates"):
                if match_roster.get(rk) is not None and not match_meta.get(rk):
                    match_meta[rk] = match_roster[rk]
        if map_slug and not match_meta.get("map"):
            match_meta["map"] = map_slug
        norm_arg_slug = resolve_map_info({"match": {"map": str(map_slug)}})[0] if map_slug else None
        eff_slug = norm_arg_slug or resolve_map_info({"match": match_meta})[0]
        fullmap_anchors: list[dict[str, Any]] = []

        dur_est = float(
            (raw_ticks[-1]["t"] if raw_ticks else 0.0)
            if (start_sec is not None or end_sec is not None)
            else (sidecar.get("duration") or (raw_ticks[-1]["t"] if raw_ticks else 0.0))
        )
        segments = (
            [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": round(dur_est, 3)}]
            if (start_sec is not None or end_sec is not None)
            else _segments_from_events(sidecar_events, dur_est)
        )
        for rt in raw_ticks:
            seg_rt = _segment_for_time(float(rt["t"]), segments)
            if seg_rt is not None:
                rt["segment_id"] = seg_rt
                rt["is_spectating"] = False

        reg_meta: dict[str, Any] = {}
        scan_out: dict[str, Any] = {}
        spectate_tracks: list[dict[str, Any]] = []

        if with_map_track:
            _report("map", "正在解算移动轨迹与朝向…", 58)
            if unified is not None:
                scan = _finalize_map_slots(
                    unified.get("mm_slots") or [],
                    fullmap_frames=unified.get("fullmap_frames") or [],
                    vitals_ticks=unified.get("vitals_ticks") or [],
                    inferencer=engine,
                    minimap_rotate=minimap_rotate,
                )
                spectate_ready, spec_ring_obs = _prepare_spectate_slots_and_rings(
                    unified.get("spectate_mm_slots") or [],
                    inferencer=engine,
                )
                # 消费完毕后立即释放解码槽位与大地图帧缓存
                unified.pop("mm_slots", None)
                unified.pop("spectate_mm_slots", None)
                unified.pop("fullmap_frames", None)
            else:
                scan = _scan_video_map_channel(
                    video,
                    fps=map_fps,
                    game_ratio=eff_ratio,
                    inferencer=engine,
                    minimap_rotate=minimap_rotate,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    segments=segments if len(segments) > 1 else None,
                )
                spectate_ready, spec_ring_obs = [], []
            _report("map", "正在配准地图位置与安全区…", 70)
            scan_out = scan
            vo_steps: list[minimap_vo.VoStep] = scan["vo_steps"]
            headings_scan: list[float | None] = scan.get("headings_deg") or []
            fullmap_frames = scan.get("fullmap_frames") or []
            ring_t_scan: list[float] = scan.get("ring_t_secs") or []
            ring_clk_scan: list[int | None] = scan.get("ring_clock_secs") or []
            ring_cls_scan: list[bool] = scan.get("ring_closings") or []
            ring_ph_scan: list[int | None] = scan.get("ring_phases") or []

            # 合并存活与观战全局毒圈观测 按时间排序供全轮次窗口切分
            merged_ring = [
                (float(ring_t_scan[i]), ring_clk_scan[i], ring_cls_scan[i], ring_ph_scan[i])
                for i in range(min(len(ring_t_scan), len(ring_clk_scan), len(ring_cls_scan), len(ring_ph_scan)))
            ]
            merged_ring.extend(spec_ring_obs)
            merged_ring.sort(key=lambda r: r[0])
            ring_t_merged = [r[0] for r in merged_ring]
            ring_clk_merged = [r[1] for r in merged_ring]
            ring_cls_merged = [r[2] for r in merged_ring]
            ring_ph_merged = [r[3] for r in merged_ring]

            priors_all["fullmap_frames_buffered"] = len(fullmap_frames)
            inferred_rot = next((st.minimap_rotate for st in vo_steps if st.minimap_rotate is not None), None)
            if inferred_rot is not None:
                priors_all["detected_minimap_rotate"] = bool(inferred_rot)

            fused_pts, fullmap_anchors = register_sealed_trajectory(
                frames_96=scan.get("frames_96") or [],
                vo_steps=vo_steps,
                fullmap_frames=fullmap_frames,
                skydive_mask=scan.get("skydive_mask"),
                headings_deg=headings_scan,
                minimap_rotate=minimap_rotate,
                ring_t_secs=ring_t_merged,
                ring_clock_secs=ring_clk_merged,
                ring_closings=ring_cls_merged,
                ring_phases=ring_ph_merged,
                map_slug=eff_slug,
                base_dir=base_dir,
                out_meta=reg_meta,
                spectate_mm_slots=spectate_ready,
                legend_names=_load_legend_zh_map(),
            )
            # 轨迹配准完成后释放九十六像素帧 大地图缓冲与观战临时槽位
            scan_out.pop("frames_96", None)
            scan_out.pop("fullmap_frames", None)
            fullmap_frames = []
            spectate_ready = []
            spectate_tracks = list(reg_meta.get("spectate_tracks") or [])
            if reg_meta.get("resolved_map_slug"):
                eff_slug = str(reg_meta["resolved_map_slug"])
                match_meta.setdefault("map", eff_slug)
                priors_all["resolved_map_slug"] = eff_slug
            fused_by_t = [(float(p["t"]), p) for p in fused_pts]
            vo_by_t = [
                (
                    float(st.t),
                    st,
                    headings_scan[i] if i < len(headings_scan) else None,
                    ring_clk_scan[i] if i < len(ring_clk_scan) else None,
                    ring_cls_scan[i] if i < len(ring_cls_scan) else None,
                    ring_ph_scan[i] if i < len(ring_ph_scan) else None,
                )
                for i, st in enumerate(vo_steps)
            ]
            for rt in raw_ticks:
                t_rt = float(rt["t"])
                if rt.get("is_spectating"):
                    # 观战帧仅回填全局毒圈时钟与圈号 严禁写入本人位置与朝向
                    if spec_ring_obs:
                        best_rt, best_ck, best_cls, best_ph = min(spec_ring_obs, key=lambda row: abs(row[0] - t_rt))
                        if abs(best_rt - t_rt) <= 2.5:
                            if best_ck is not None and rt.get("ring_clock_sec") is None:
                                rt["ring_clock_sec"] = best_ck
                            if best_cls is not None and rt.get("ring_closing") is None:
                                rt["ring_closing"] = best_cls
                            if best_ph is not None and rt.get("ring_phase") is None:
                                rt["ring_phase"] = best_ph
                    continue
                if vo_by_t:
                    best_t_s, best_st, best_hdg, best_ck, best_cls, best_ph = min(
                        vo_by_t, key=lambda row: abs(row[0] - t_rt)
                    )
                    if abs(best_t_s - t_rt) <= 2.5:
                        rt["minimap_state"] = best_st.state
                        rt["minimap_conf"] = best_st.confidence
                        if best_st.state != "skydive":
                            rt["vo_dx_px"] = best_st.dx_px
                            rt["vo_dy_px"] = best_st.dy_px
                            rt["vo_cum_x_px"] = best_st.cum_x_px
                            rt["vo_cum_y_px"] = best_st.cum_y_px
                            rt["vo_method"] = best_st.method
                        if best_hdg is not None and rt.get("heading_deg") is None:
                            rt["heading_deg"] = best_hdg
                        if best_ck is not None and rt.get("ring_clock_sec") is None:
                            rt["ring_clock_sec"] = best_ck
                        if best_cls is not None and rt.get("ring_closing") is None:
                            rt["ring_closing"] = best_cls
                        if best_ph is not None and rt.get("ring_phase") is None:
                            rt["ring_phase"] = best_ph
                if fused_by_t:
                    best_t_f, best_fp = min(fused_by_t, key=lambda row: abs(row[0] - t_rt))
                    if abs(best_t_f - t_rt) <= 2.5:
                        rt["minimap_xy"] = best_fp["minimap_xy"]
                        rt["minimap_state"] = best_fp["minimap_state"]
                        if best_fp.get("minimap_conf") is not None:
                            rt["minimap_conf"] = best_fp["minimap_conf"]
                        if best_fp.get("ring_phase") is not None and rt.get("ring_phase") is None:
                            rt["ring_phase"] = best_fp["ring_phase"]

        pregame_phases: dict[str, Any] | None = None
        if with_map_track and unified is not None:
            t_ds, t_land = _detect_pregame_bounds(raw_ticks)
            known_legs: list[str] = []
            if isinstance(match_roster, dict):
                if match_roster.get("legend"):
                    known_legs.append(str(match_roster["legend"]))
                for tm in match_roster.get("teammates") or ():
                    if isinstance(tm, dict) and tm.get("legend"):
                        known_legs.append(str(tm["legend"]))
            eff_mode = None
            if isinstance(match_roster, dict) and match_roster.get("mode"):
                eff_mode = str(match_roster["mode"])
            elif match_meta.get("mode"):
                eff_mode = str(match_meta["mode"])
            pregame_phases = replay_pregame.detect_pregame_phases(
                unified.get("pregame_probes") or (),
                t_dropship_start=t_ds,
                t_landing=t_land,
                video_path=video,
                known_squad_legends=known_legs or None,
                caps=replay_video_decoder.probe_ffmpeg_caps(),
                governor=gov,
                mode=eff_mode,
                match_roster=match_roster,
                vitals_ticks=unified.get("vitals_ticks") or (),
            )
            unified.pop("pregame_probes", None)
            unified.pop("vitals_ticks", None)

        if audio_fut is not None:
            _report("audio", "正在等待破甲与缩圈音效分析…", 80)
            try:
                audio_events = list(audio_fut.result() or [])
            except Exception:
                audio_events = []

        _report("build", "正在汇总复盘数据…", 84)
        payload = build_replay_payload(
            raw_ticks=raw_ticks,
            segments=segments,
            events=sidecar_events,
            weapon_holds=weapon_holds,
            fullmap_anchors=fullmap_anchors,
            audio_events=audio_events,
            match_meta=match_meta,
            game_priors=priors_all,
            model_meta=engine.model_summary(),
            ended_at=sidecar.get("ended"),
            source="offline_video",
            spectate_tracks=spectate_tracks,
            pregame_phases=pregame_phases,
        )

        # 交火与承压高能窗口自动高频精解 精确捕捉瞬换甲 碎甲与甩枪朝向
        merged_vitals = list(scan_out.get("vitals_ticks") or ())
        micro_samples: list[dict[str, Any]] = []
        if with_map_track and high_freq_combat and unified is not None:
            pre_vitals_sum = None
            if merged_vitals:
                try:
                    mh_pre = try_load_micro_hud()
                    if mh_pre is not None:
                        _, brks, _ = mh_pre.solve_vitals_timeline(merged_vitals, payload.get("fights") or ())
                        pre_vitals_sum = {"self_shield_breaks": brks}
                except Exception:
                    pre_vitals_sum = None
            hf_wins = _collect_high_freq_windows(
                payload.get("fights") or (),
                payload.get("events") or (),
                pre_vitals_sum,
                float(payload.get("duration") or span_est),
            )
            if hf_wins:
                cur_prof = gov.current_profile()
                _report("micro", f"正在对 {len(hf_wins)} 个交火窗口执行 {int(cur_prof.high_freq_hz)}Hz 精解…", 88)
                hf_res = replay_video_decoder.decode_high_freq_windows(
                    video,
                    hf_wins,
                    fps=cur_prof.high_freq_hz,
                    game_ratio=eff_ratio,
                    t0_win=t0_win,
                    segments=segments if len(segments) > 1 else None,
                    inferencer=engine,
                    governor=gov,
                )
                micro_samples = list(hf_res.get("micro_samples") or [])
                hf_vitals = list(hf_res.get("vitals_ticks") or [])
                if hf_vitals:
                    # 合并底座与高频血甲并按时间排序 去重相近 0.03s 内帧
                    combined_v = sorted(merged_vitals + hf_vitals, key=lambda x: float(getattr(x, "t", 0.0)))
                    dedup_v: list[Any] = []
                    for vt in combined_v:
                        if not dedup_v or abs(float(getattr(vt, "t", 0.0)) - float(getattr(dedup_v[-1], "t", 0.0))) >= 0.03:
                            dedup_v.append(vt)
                    merged_vitals = dedup_v
                decode_meta["high_freq_hz"] = float(hf_res.get("hf_fps") or cur_prof.high_freq_hz)
                decode_meta["high_freq_windows"] = int(hf_res.get("windows_count") or 0)
                decode_meta["micro_samples_count"] = len(micro_samples)

        if with_map_track and (
            merged_vitals
            or scan_out.get("blobs_per_frame")
            or scan_out.get("frames_bgr_96")
            or scan_out.get("frames_bgr_160")
            or reg_meta.get("fused_objs")
        ):
            eff_fused_objs = _stabilize_knocked_fused_objs(
                reg_meta.get("fused_objs") or (),
                payload.get("events") or (),
                vitals_ticks=merged_vitals,
                map_calib=reg_meta.get("map_calib"),
            )
            micro = synthesize_micro_hud_analytics(
                vitals_ticks=merged_vitals,
                blobs_per_frame=scan_out.get("blobs_per_frame") or (),
                fights=payload.get("fights") or (),
                fused_objs=eff_fused_objs,
                vo_steps=scan_out.get("vo_steps") or (),
                anchors_objs=reg_meta.get("anchors_objs") or (),
                fullmap_anchors=fullmap_anchors,
                atlas_ref=reg_meta.get("atlas_ref"),
                map_calib=reg_meta.get("map_calib"),
                headings_deg=scan_out.get("headings_deg"),
                minimap_rotate=priors_all.get("detected_minimap_rotate"),
                events=payload.get("events") or (),
                frames_bgr_96=scan_out.get("frames_bgr_96") or (),
                frames_bgr_160=scan_out.get("frames_bgr_160") or (),
            )
            # 微视觉分析完成后释放一百六十与九十六彩色帧数组
            scan_out.pop("frames_bgr_160", None)
            scan_out.pop("frames_bgr_96", None)
            fv_map = micro.get("fight_vitals_by_id") or {}
            for fw in payload.get("fights") or ():
                fv_row = fv_map.get(int(fw.get("fight_id", 0)))
                if fv_row:
                    fw["entry_hp"] = fv_row["entry_hp"]
                    fw["entry_shield"] = fv_row["entry_shield"]
                    fw["damage_taken"] = fv_row["damage_taken"]
                    fw["trade_ratio"] = fv_row["trade_ratio"]
            payload["vitals_summary"] = micro.get("vitals_summary")
            payload["squad_spread"] = micro.get("squad_spread")
            payload["death_diagnosis"] = micro.get("death_diagnosis") or []
            if spectate_tracks and reg_meta.get("spectate_frame_ctx"):
                try:
                    import replay_spectate_mates

                    spectate_tracks = replay_spectate_mates.enrich_spectate_tracks_with_dart160(
                        spectate_tracks,
                        reg_meta.get("spectate_frame_ctx"),
                        reg_meta.get("map_calib"),
                        map_atlas_bgr=reg_meta.get("atlas_ref"),
                        match_meta=match_meta,
                        slot_hues=(payload.get("squad_spread") or {}).get("slot_hues_deg"),
                        vitals_ticks=merged_vitals,
                        minimap_rotate=priors_all.get("detected_minimap_rotate"),
                    )
                    payload["spectate_tracks"] = spectate_tracks
                except Exception:
                    pass
            # 观战燕尾标补全后释放观战上下文与底图引用
            reg_meta.pop("spectate_frame_ctx", None)
            reg_meta.pop("atlas_ref", None)
            # 合并传参避免重复求解压力曲线
            payload = normalize_replay_payload(payload, vitals_ticks=merged_vitals)
        if micro_samples:
            payload["micro_samples"] = micro_samples
        if decode_meta:
            payload["decode_meta"] = decode_meta
        if eff_slug and not payload.get("map_slug"):
            payload["map_slug"] = eff_slug
        if write_sidecar:
            out_sidecar = replay_path_for_video(video, prefer_gz=compress)
            atomic_write_replay(out_sidecar, payload, compress=compress, base_dir=base_dir)
        _report("done", "分析完成", 100)
        return payload
    finally:
        try:
            from replay_vision import clear_atlas_pyramid_cache

            clear_atlas_pyramid_cache()
        except Exception:
            pass
        if audio_pool is not None:
            audio_pool.shutdown(wait=False)
        if own_gov:
            gov.stop()


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evo 赛后离线单视频复盘分析 CLI（零 PyTorch）")
    parser.add_argument("video", help="已封装的赛后 MP4 录像路径")
    parser.add_argument("--fps", type=float, default=2.0, help="HUD 抽帧帧率（默认 2.0）")
    parser.add_argument("--with-map-track", action="store_true", help="开启第二路小地图 VO / 跳伞掩码 / M 键大地图扫描")
    parser.add_argument("--with-audio-events", action="store_true", help="开启游戏分离音轨零模型频谱事件扫描（破甲/拉电/缩圈警报）")
    parser.add_argument("--map-fps", type=float, default=1.0, help="地图轨迹扫描帧率（默认 1.0）")
    parser.add_argument("--map", dest="map_slug", default=None, help="可选地图标识（如 worlds_edge / storm_point / kings_canyon）")
    parser.add_argument("--aspect", default=None, help="可选游戏画面比例（如 16:9 / 4:3 / 1.3333，默认自动检测）")
    parser.add_argument("--start", type=float, default=None, help="可选切片起始秒（用于多局合并录像单场验收）")
    parser.add_argument("--end", type=float, default=None, help="可选切片结束秒")
    parser.add_argument("--out", default=None, help="可选自定义 .replay.json 输出路径")
    parser.add_argument("--no-write", action="store_true", help="仅打印摘要不写盘")
    args = parser.parse_args(list(argv) if argv is not None else None)

    parsed_aspect: float | None = None
    if args.aspect:
        raw_a = str(args.aspect).strip()
        if ":" in raw_a:
            p0, p1 = raw_a.split(":", 1)
            parsed_aspect = float(p0) / float(p1)
        else:
            parsed_aspect = float(raw_a)

    t0 = time.perf_counter()
    payload = analyze_video_to_replay(
        args.video,
        fps=args.fps,
        game_ratio=parsed_aspect,
        write_sidecar=(not args.no_write and not args.out),
        with_map_track=args.with_map_track,
        map_fps=args.map_fps,
        map_slug=args.map_slug,
        with_audio_events=args.with_audio_events,
        start_sec=args.start,
        end_sec=args.end,
    )
    if args.out and not args.no_write:
        atomic_write_json(Path(args.out), payload)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    summary = payload.get("summary") or {}
    anchors = payload.get("fullmap_anchors") or []
    report = {
        "ok": True,
        "video": Path(args.video).name,
        "elapsed_ms": elapsed_ms,
        "duration": payload.get("duration"),
        "map_slug": payload.get("map_slug"),
        "detected_minimap_rotate": (payload.get("game_priors") or {}).get("detected_minimap_rotate"),
        "final_damage": summary.get("final_damage"),
        "final_kills": summary.get("final_kills"),
        "fights_count": summary.get("fights_count"),
        "trajectory_mode": summary.get("trajectory_mode"),
        "samples_count": len(payload.get("samples") or []),
        "fullmap_anchors_count": len(anchors),
        "safe_zone_rounds": sorted({int(a["safe_zone"]["round"]) for a in anchors if isinstance(a.get("safe_zone"), dict) and a["safe_zone"].get("round") is not None}),
        "fullmap_frames_buffered": (payload.get("game_priors") or {}).get("fullmap_frames_buffered", 0),
        "audio_events_count": len(payload.get("audio_events") or []),
        "vitals_valid_count": (payload.get("vitals_summary") or {}).get("valid_count", 0),
        "squad_spread_median_m": (payload.get("squad_spread") or {}).get("median_nearest_m"),
        "death_diagnosis_count": len(payload.get("death_diagnosis") or []),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
