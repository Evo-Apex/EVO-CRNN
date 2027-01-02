"""离线复盘单次多核流式 FFmpeg 解码引擎 统一真实 PTS 零漂移与微批低内存提取"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

import hud as hud_mod
import layout
import recorder
import replay_crops
from crnn_runtime import CrnnInferencer, InkMaskDiff, parse_clock_seconds
from replay_governor import AnalyzeResourceGovernor

_CAPS_LOCK = threading.Lock()
_CAPS_CACHE: dict[str, "FfmpegCaps"] = {}
_MICRO_BATCH_FRAMES = 64
_CRNN_CHUNK_SIZE = 256
_CRNN_INFER_WIDTH = 128
_SELF_COMBAT_FIELDS = ("kills", "assists", "participation", "damage", "rp_delta")
_GLOBAL_HUD_FIELDS = ("squads_left", "players_left")
_PREGAME_PROBE_MAX_SEC = 120.0
_PREGAME_PROBE_INTERVAL_SEC = 1.0


def _debounce_spectated_legends(slots: list[dict[str, Any]]) -> None:
    """对按时间排序的观战槽位执行两帧防抖 仅连续两帧一致时切换当前观战传奇"""
    confirmed: str | None = None
    pending: str | None = None
    for slot in slots:
        raw = slot.get("spectated_legend_raw")
        if raw:
            if raw == confirmed:
                pending = None
            elif raw == pending:
                confirmed = raw
                pending = None
            else:
                pending = raw
        else:
            pending = None
        slot["spectated_legend"] = confirmed


def _lazy_load_legend_detector() -> Any:
    """懒加载纯边缘模板传奇检测器 零识别引擎 不可用时安全降级为空"""
    try:
        import legends as legends_mod

        det = legends_mod.LegendDetector()
        return det if det.templates else None
    except Exception:
        return None


@dataclass(frozen=True)
class FfmpegCaps:
    """FFmpeg 滤镜与硬件解码真实能力快照"""

    path: Path
    has_fps: bool = False
    has_crop: bool = False
    has_split: bool = False
    has_hstack: bool = False
    has_vstack: bool = False
    has_pad: bool = False
    has_rawvideo: bool = True
    hwaccel: str | None = None

    @property
    def can_pack_rois(self) -> bool:
        return bool(
            self.has_rawvideo
            and self.has_crop
            and self.has_split
            and self.has_hstack
            and self.has_vstack
            and self.has_pad
        )


def _run_quick_cmd(cmd: list[str], timeout: float = 6.0) -> tuple[int, str]:
    creation = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=timeout,
            creationflags=creation,
        )
        return int(res.returncode), res.stdout or ""
    except Exception:
        return -1, ""


def probe_ffmpeg_caps(ffmpeg_path: Path | str | None = None) -> FfmpegCaps | None:
    """进程级单次探测当前 FFmpeg 的滤镜与可用硬解能力 缺项自动降级"""
    fp = Path(ffmpeg_path) if ffmpeg_path else recorder.find_ffmpeg()
    if fp is None or not Path(fp).is_file():
        return None
    key = str(Path(fp).resolve())
    with _CAPS_LOCK:
        cached = _CAPS_CACHE.get(key)
        if cached is not None:
            return cached

    rc_f, out_f = _run_quick_cmd([key, "-hide_banner", "-filters"])
    filters: set[str] = set()
    if rc_f == 0:
        for line in out_f.splitlines():
            parts = line.split()
            if len(parts) >= 2 and len(parts[0]) <= 4:
                filters.add(parts[1].strip().lower())

    rc_m, out_m = _run_quick_cmd([key, "-hide_banner", "-muxers"])
    has_raw = "rawvideo" in (out_m.lower() if rc_m == 0 else "rawvideo")

    rc_hw, out_hw = _run_quick_cmd([key, "-hide_banner", "-hwaccels"])
    hw_names = {ln.strip().lower() for ln in out_hw.splitlines()} if rc_hw == 0 else set()
    rc_dec, out_dec = _run_quick_cmd([key, "-hide_banner", "-decoders"])
    dec_low = out_dec.lower() if rc_dec == 0 else ""

    picked_hw: str | None = None
    # 仅当编译列表与硬解加速名同时具备时启用 优先跨显卡通用的 d3d11va
    for cand in ("d3d11va", "cuda", "qsv", "amf"):
        if cand in hw_names:
            if cand == "d3d11va":
                picked_hw = "d3d11va"
                break
            if cand == "cuda" and ("hevc_cuvid" in dec_low or "h264_cuvid" in dec_low):
                picked_hw = "cuda"
                break
            if cand == "qsv" and ("hevc_qsv" in dec_low or "h264_qsv" in dec_low):
                picked_hw = "qsv"
                break
            if cand == "amf":
                picked_hw = "amf"
                break

    caps = FfmpegCaps(
        path=Path(fp),
        has_fps="fps" in filters,
        has_crop="crop" in filters,
        has_split="split" in filters,
        has_hstack="hstack" in filters,
        has_vstack="vstack" in filters,
        has_pad="pad" in filters,
        has_rawvideo=has_raw,
        hwaccel=picked_hw,
    )
    with _CAPS_LOCK:
        _CAPS_CACHE[key] = caps
    return caps


def probe_video_gop(caps: FfmpegCaps, video_path: Path, *, sample_sec: float = 20.0) -> float | None:
    """用 nokey 扫描片头探测关键帧中位间隔 低于 2.5 秒时可开启极速关键帧主扫"""
    cmd = [
        str(caps.path),
        "-hide_banner",
        "-loglevel",
        "info",
        "-skip_frame",
        "nokey",
        "-t",
        f"{max(6.0, float(sample_sec)):.1f}",
        "-i",
        str(video_path),
        "-an",
        "-sn",
        "-vf",
        "showinfo",
        "-f",
        "null",
        "-",
    ]
    rc, out = _run_quick_cmd(cmd, timeout=8.0)
    if rc != 0 or "pts_time:" not in out:
        return None
    pts_list: list[float] = []
    for line in out.splitlines():
        if "pts_time:" in line:
            try:
                tok = line.split("pts_time:", 1)[1].split()[0]
                pts_list.append(float(tok))
            except ValueError:
                continue
    if len(pts_list) < 4:
        return None
    diffs = [pts_list[i + 1] - pts_list[i] for i in range(len(pts_list) - 1) if pts_list[i + 1] > pts_list[i] + 0.05]
    if len(diffs) < 3:
        return None
    return float(np.median(diffs))


_RE_FF_DUR = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_RE_FF_VIDEO = re.compile(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:\b|,)")
_RE_FF_FPS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)\b")


def _probe_video_info_ffmpeg(video_path: Path) -> tuple[int, int, float, float] | None:
    """打包版剔除 OpenCV 视频解码库时改用内置 ffmpeg 探测宽高 时长与帧率"""
    ff = recorder.find_ffmpeg()
    if not ff:
        return None
    _, out = _run_quick_cmd([str(ff), "-hide_banner", "-i", str(video_path)], timeout=8.0)
    if not out:
        return None
    m_vid = _RE_FF_VIDEO.search(out)
    if not m_vid:
        return None
    w, h = int(m_vid.group(1)), int(m_vid.group(2))
    dur = 0.0
    m_dur = _RE_FF_DUR.search(out)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))
    src_fps = 60.0
    v_line = next((ln for ln in out.splitlines() if "Video:" in ln), out)
    m_fps = _RE_FF_FPS.search(v_line)
    if m_fps:
        val = float(m_fps.group(1))
        if 1.0 <= val <= 480.0:
            src_fps = val
    if w <= 0 or h <= 0:
        return None
    return (w, h, dur, src_fps)


def probe_video_info(video_path: Path) -> tuple[int, int, float, float] | None:
    """快速探测视频宽高 时长与标称帧率 缺 OpenCV 视频库时自动回退内置 ffmpeg"""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
            fcnt = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            dur = (fcnt / src_fps) if (fcnt > 0 and src_fps > 0) else 0.0
            if w > 0 and h > 0:
                return (w, h, dur, src_fps)
    finally:
        cap.release()
    return _probe_video_info_ffmpeg(video_path)


def _find_ffprobe(caps: FfmpegCaps) -> Path | None:
    name = "ffprobe.exe" if caps.path.suffix.lower() == ".exe" else "ffprobe"
    sib = caps.path.with_name(name)
    if sib.is_file():
        return sib
    found = shutil.which("ffprobe")
    return Path(found) if found else None


def _probe_keyframe_pts(
    caps: FfmpegCaps,
    video_path: Path,
    *,
    governor: AnalyzeResourceGovernor | None = None,
) -> list[float]:
    """仅读取容器包索引提取真实关键帧时间戳 零视频解码"""
    # 通过容器包索引读取真实关键帧时间戳 无解码开销
    ffp = _find_ffprobe(caps)
    if ffp is None:
        return []
    cmd = [
        str(ffp),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time,flags",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    flags = governor.creation_flags() if governor else int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="ignore",
            creationflags=flags,
        )
    except OSError:
        return []
    if governor:
        governor.register_process(proc)
    pts: list[float] = []
    try:
        out, _ = proc.communicate(timeout=12.0)
        if proc.returncode == 0 and out:
            for line in out.splitlines():
                if "," not in line:
                    continue
                parts = line.split(",")
                if len(parts) < 2 or "K" not in parts[1]:
                    continue
                try:
                    pts.append(float(parts[0]))
                except ValueError:
                    continue
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass
        return []
    finally:
        if governor:
            governor.unregister_process(proc)
    if not pts:
        return []
    pts.sort()
    dedup: list[float] = [pts[0]]
    for val in pts[1:]:
        if val - dedup[-1] > 1e-4:
            dedup.append(val)
    return dedup


def _build_packed_layout(
    vw: int,
    vh: int,
    game_ratio: float | None,
    *,
    include_probe: bool = True,
) -> tuple[str, int, int, dict[str, tuple[int, int, int, int]], dict[str, tuple[int, int, int, int]]]:
    """构建单次 FFmpeg 多区域紧凑拼图滤镜链 返回滤镜文本 总宽高 源坐标与拼图坐标"""
    src_boxes = replay_crops.compute_video_roi_boxes(vw, vh, game_ratio=game_ratio)
    tr_x0, tr_y0, tr_x1, tr_y1 = src_boxes["top_right"]
    trs_x0, trs_y0, trs_x1, trs_y1 = src_boxes["top_right_spec"]
    tl_x0, tl_y0, tl_x1, tl_y1 = src_boxes["top_left"]
    cp_x0, cp_y0, cp_x1, cp_y1 = src_boxes["compass"]
    bl_x0, bl_y0, bl_x1, bl_y1 = src_boxes["bottom_left"]

    tr_w, tr_h = 585, 120
    tl_w, tl_h = tl_x1 - tl_x0, tl_y1 - tl_y0
    cp_w, cp_h = cp_x1 - cp_x0, cp_y1 - cp_y0
    bl_w, bl_h = bl_x1 - bl_x0, bl_y1 - bl_y0
    pr_w, pr_h = 160, 90

    # 行 1 并排放置存活右上 指南针 探针与观战右上 行 2 放置左上与左下
    row1_h = max(tr_h, cp_h, pr_h if include_probe else 0)
    spec_x = tr_w + cp_w + (pr_w if include_probe else 0)
    row1_w = spec_x + tr_w
    row2_h = max(tl_h, bl_h)
    row2_w = tl_w + bl_w
    pack_w = ((max(row1_w, row2_w) + 1) // 2) * 2
    pack_h = ((row1_h + row2_h + 1) // 2) * 2

    n_split = 6 if include_probe else 5
    splits = "".join(f"[s{i}]" for i in range(n_split))
    parts = [
        f"[base]split={n_split}{splits}",
        f"[s0]crop={tr_x1-tr_x0}:{tr_y1-tr_y0}:{tr_x0}:{tr_y0},scale={tr_w}:{tr_h}:flags=fast_bilinear,pad={tr_w}:{row1_h}:0:0[p0]",
        f"[s1]crop={cp_w}:{cp_h}:{cp_x0}:{cp_y0},pad={cp_w}:{row1_h}:0:0[p1]",
    ]
    if include_probe:
        parts.append(f"[s2]scale={pr_w}:{pr_h}:flags=fast_bilinear,pad={pr_w}:{row1_h}:0:0[p2]")
        parts.append(
            f"[s5]crop={trs_x1-trs_x0}:{trs_y1-trs_y0}:{trs_x0}:{trs_y0},"
            f"scale={tr_w}:{tr_h}:flags=fast_bilinear,pad={tr_w}:{row1_h}:0:0[p5]"
        )
        parts.append(f"[p0][p1][p2][p5]hstack=inputs=4,pad={pack_w}:{row1_h}:0:0[r1]")
        tl_tag, bl_tag = "s3", "s4"
    else:
        parts.append(
            f"[s4]crop={trs_x1-trs_x0}:{trs_y1-trs_y0}:{trs_x0}:{trs_y0},"
            f"scale={tr_w}:{tr_h}:flags=fast_bilinear,pad={tr_w}:{row1_h}:0:0[p5]"
        )
        parts.append(f"[p0][p1][p5]hstack=inputs=3,pad={pack_w}:{row1_h}:0:0[r1]")
        tl_tag, bl_tag = "s2", "s3"
    parts.append(f"[{tl_tag}]crop={tl_w}:{tl_h}:{tl_x0}:{tl_y0},pad={tl_w}:{row2_h}:0:0[p3]")
    parts.append(f"[{bl_tag}]crop={bl_w}:{bl_h}:{bl_x0}:{bl_y0},pad={bl_w}:{row2_h}:0:0[p4]")
    parts.append(f"[p3][p4]hstack=inputs=2,pad={pack_w}:{row2_h}:0:0[r2]")
    parts.append(f"[r1][r2]vstack=inputs=2,pad={pack_w}:{pack_h}:0:0[out]")

    pack_boxes: dict[str, tuple[int, int, int, int]] = {
        "top_right": (0, 0, tr_w, tr_h),
        "compass": (tr_w, 0, tr_w + cp_w, cp_h),
        "top_right_spec": (spec_x, 0, spec_x + tr_w, tr_h),
        "top_left": (0, row1_h, tl_w, row1_h + tl_h),
        "bottom_left": (tl_w, row1_h, tl_w + bl_w, row1_h + bl_h),
    }
    if include_probe:
        pack_boxes["probe"] = (tr_w + cp_w, 0, tr_w + cp_w + pr_w, pr_h)
    return ";".join(parts), pack_w, pack_h, src_boxes, pack_boxes


def _build_shard_cmd(
    caps: FfmpegCaps,
    video_path: Path,
    *,
    t_start: float,
    t_dur: float,
    fps: float,
    threads: int,
    use_hwaccel: bool,
    use_noref: bool,
    pack_chain: str | None,
    skip_mode: str | None = None,
    native_pts: bool = False,
) -> list[str]:
    cmd = [str(caps.path), "-hide_banner", "-loglevel", "error", "-threads", str(max(1, int(threads)))]
    if skip_mode:
        cmd.extend(["-skip_frame", skip_mode])
    elif use_hwaccel and caps.hwaccel:
        cmd.extend(["-hwaccel", caps.hwaccel])
    elif use_noref:
        # 软解跳过非参考 B 帧 保持全部参考帧且不破坏容器 PTS
        cmd.extend(["-skip_frame", "noref"])
    if t_start > 0.0:
        cmd.extend(["-ss", f"{t_start:.6f}" if native_pts else f"{t_start:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if t_dur > 0.0:
        cmd.extend(["-t", f"{t_dur:.3f}"])
    cmd.extend(["-an", "-sn"])

    if pack_chain and caps.can_pack_rois:
        if native_pts:
            fc = f"[0:v]format=bgr24[base];{pack_chain}"
            cmd.extend(["-fps_mode", "passthrough", "-filter_complex", fc, "-map", "[out]"])
        elif caps.has_fps:
            fc = f"[0:v]fps={fps:g}:start_time=0,format=bgr24[base];{pack_chain}"
            cmd.extend(["-filter_complex", fc, "-map", "[out]"])
        else:
            fc = f"[0:v]format=bgr24[base];{pack_chain}"
            cmd.extend(["-r", f"{fps:g}", "-fps_mode", "cfr", "-filter_complex", fc, "-map", "[out]"])
    else:
        if native_pts:
            cmd.extend(["-fps_mode", "passthrough"])
        elif caps.has_fps:
            cmd.extend(["-vf", f"fps={fps:g}:start_time=0"])
        else:
            cmd.extend(["-r", f"{fps:g}", "-fps_mode", "cfr"])

    cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
    return cmd


def _make_fake_snip(strip_bgr: np.ndarray, hud: hud_mod.Hud) -> hud_mod.Snip:
    top_box = hud.cfg["top_right"]["box"]
    base = tuple(hud.cfg["base_resolution"])
    fake_shape = (int(base[1]), int(base[0]), 3)
    snip = hud_mod.Snip.__new__(hud_mod.Snip)
    snip.map = layout.Mapping(fake_shape, base, hud.cfg["top_right"].get("anchor"))
    snip.custom = False
    snip.sx = 1.0
    snip.box, snip.base = top_box, base
    snip.x0, snip.y0 = int(top_box[0]), int(top_box[1])
    snip.img = strip_bgr
    snip.regions = {}
    snip._thumb = None
    return snip


def _segment_for_time(t_val: float, segments: Sequence[dict[str, Any]] | None) -> int | None:
    if not segments:
        return 0
    for seg in segments:
        if float(seg["t_start"]) - 0.5 <= t_val <= float(seg["t_end"]) + 0.5:
            return int(seg["segment_id"])
    return None


def grab_fullmap_frame_512(
    caps: FfmpegCaps | None,
    video_path: Path,
    t_abs: float,
    *,
    game_ratio: float | None = None,
    governor: AnalyzeResourceGovernor | None = None,
    video_info: tuple[int, int, float] | None = None,
) -> bytes | None:
    """对探针命中的大地图时刻单帧精准抓取并核验 512x512 JPEG"""
    frame: np.ndarray | None = None
    if caps is not None:
        if video_info is not None:
            vw, vh, total_d = video_info
        else:
            info = probe_video_info(video_path)
            if info is None:
                vw, vh, total_d = 0, 0, 0.0
            else:
                vw, vh, total_d, _ = info
        if vw > 0 and vh > 0:
            safe_t = max(0.0, min(t_abs, max(0.0, total_d - 0.05))) if total_d > 0.1 else max(0.0, t_abs)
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
                assert proc.stdout is not None
                raw = proc.stdout.read(vw * vh * 3)
                if len(raw) == vw * vh * 3:
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((vh, vw, 3)).copy()
            finally:
                if proc.stdout:
                    proc.stdout.close()
                if frame is None and proc.poll() is None:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass
                if governor:
                    governor.unregister_process(proc)
    if frame is None:
        cap = cv2.VideoCapture(str(video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_abs) * 1000.0)
            ok, f = cap.read()
            if ok:
                frame = f
        finally:
            cap.release()
    if frame is None:
        return None
    if not replay_crops.is_fullmap_open(frame, game_ratio=game_ratio):
        return None
    return replay_crops.extract_fullmap_512_jpeg(frame, game_ratio=game_ratio)


def _decode_one_shard_stream(
    shard_idx: int,
    t_abs_start: float,
    t_dur: float,
    t0_win: float,
    *,
    video_path: Path,
    vw: int,
    vh: int,
    fps: float,
    game_ratio: float | None,
    caps: FfmpegCaps,
    governor: AnalyzeResourceGovernor,
    with_map_track: bool,
    minimap_rotate: bool | None,
    segments: Sequence[dict[str, Any]] | None,
    pack_cfg: tuple[str, int, int, dict[str, tuple[int, int, int, int]], dict[str, tuple[int, int, int, int]]] | None,
    use_hwaccel: bool,
    use_nokey: bool = False,
    keyframe_pts: Sequence[float] | None = None,
) -> dict[str, Any]:
    """流式解码单个时间分片 按微批立刻提取数字与小图并丢弃原始整帧像素"""
    hud = hud_mod.Hud(engine=None)
    mh = replay_crops.try_load_micro_hud() if with_map_track else None
    ink_diff = InkMaskDiff()

    use_pack = pack_cfg is not None and caps.can_pack_rois
    if use_pack:
        assert pack_cfg is not None
        pack_chain, frame_w, frame_h, src_boxes, pack_boxes = pack_cfg
        canvas = np.zeros((vh, vw, 3), dtype=np.uint8) if with_map_track else None
    else:
        pack_chain, frame_w, frame_h = None, vw, vh
        src_boxes, pack_boxes = {}, {}
        canvas = None

    top_cfg = hud.cfg["top_right"]
    prev_aspect = layout.game_aspect()
    try:
        if game_ratio is not None:
            layout.set_game_aspect(float(game_ratio))
        tmap = layout.Mapping((vh, vw), tuple(hud.cfg["base_resolution"]), top_cfg.get("anchor"))
        tx0, ty0, tx1, ty1 = tmap.box(top_cfg["box"])
    finally:
        if game_ratio is not None:
            layout.set_game_aspect(prev_aspect)
    tx0, ty0 = max(0, tx0), max(0, ty0)
    tx1, ty1 = min(vw, max(tx0 + 16, tx1)), min(vh, max(ty0 + 16, ty1))

    # 极速关键帧通道优先走 nokey 若异常返回空流自动回退常规解码
    attempts: list[tuple[bool, bool, str | None]] = []
    if use_nokey:
        attempts.append((False, False, "nokey"))
    elif use_hwaccel and caps.hwaccel:
        attempts.append((True, False, None))
    attempts.append((False, True, None))
    attempts.append((False, False, None))

    raw_ticks: list[dict[str, Any]] = []
    hud_crop_refs: list[tuple[int, str, np.ndarray]] = []
    mm_slots: list[dict[str, Any]] = []
    spectate_mm_slots: list[dict[str, Any]] = []
    pregame_probes: list[tuple[float, np.ndarray]] = []
    vitals_ticks: list[Any] = []
    fullmap_candidates: list[tuple[float, float, int, bool]] = []
    frames_decoded = 0
    first_alive_start = min((float(s["t_start"]) for s in segments), default=0.0) if segments else 0.0
    spectate_box = ((hud.cfg.get("spectate") or {}).get("player_box")) if isinstance(hud.cfg, dict) else None
    spec_dy = int(round(replay_crops.SPECTATE_TOP_HUD_DY_1080 * vh / 1080.0))
    tr_h_px = max(16, ty1 - ty0)
    spec_ty0 = min(max(0, vh - tr_h_px), ty0 + spec_dy)
    spec_ty1 = min(vh, spec_ty0 + tr_h_px)
    spec_full_buf: np.ndarray | None = None
    legend_det: Any = False
    shard_kpts = [float(x) for x in keyframe_pts] if keyframe_pts else []

    for try_hw, try_noref, try_skip in attempts:
        prof = governor.current_profile()
        use_native_pts = try_skip == "nokey" and bool(shard_kpts)
        if use_native_pts:
            seek_t = max(0.0, shard_kpts[0] - 0.001) if shard_kpts[0] > 0.001 else 0.0
            cmd_dur = max(0.05, (shard_kpts[-1] - seek_t) + 0.5)
        else:
            seek_t = t_abs_start
            cmd_dur = t_dur
        cmd = _build_shard_cmd(
            caps,
            video_path,
            t_start=seek_t,
            t_dur=cmd_dur,
            fps=fps,
            threads=prof.ffmpeg_threads,
            use_hwaccel=try_hw and prof.allow_hwaccel,
            use_noref=try_noref,
            pack_chain=pack_chain if use_pack else None,
            skip_mode=try_skip,
            native_pts=use_native_pts,
        )
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=governor.creation_flags(),
        )
        governor.register_process(proc)

        frame_bytes = frame_w * frame_h * 3
        raw_ticks.clear()
        hud_crop_refs.clear()
        mm_slots.clear()
        spectate_mm_slots.clear()
        pregame_probes.clear()
        vitals_ticks.clear()
        fullmap_candidates.clear()
        ink_diff = InkMaskDiff()
        last_bgr_t = -1e9
        last_spec_bgr_t = -1e9
        last_phase_t = -1e9
        last_swatch_t = -1e9
        last_fm_t = -1e9
        last_probe_t = -1e9
        prev_mm_gray: np.ndarray | None = None
        prev_spec_mm_gray: np.ndarray | None = None
        prev_closing: bool | None = None
        prev_spectating: bool | None = None
        last_alive_seg = 0
        fidx = 0

        stream_eof = False
        try:
            assert proc.stdout is not None
            while True:
                if use_native_pts and fidx >= len(shard_kpts):
                    break
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    stream_eof = True
                    break
                f_raw = np.frombuffer(buf, dtype=np.uint8).reshape((frame_h, frame_w, 3))
                t_abs = shard_kpts[fidx] if use_native_pts else (t_abs_start + (fidx / float(fps)))
                t_sec = max(0.0, t_abs - t0_win)
                seg_cur = _segment_for_time(t_sec, segments)
                if seg_cur is not None:
                    last_alive_seg = int(seg_cur)
                is_spectating = bool(segments) and seg_cur is None and (t_sec > first_alive_start + 0.5)
                if prev_spectating is not None and prev_spectating != is_spectating:
                    ink_diff = InkMaskDiff()
                prev_spectating = is_spectating
                fidx += 1

                spec_strip: np.ndarray | None = None
                if use_pack:
                    px0, py0, px1, py1 = pack_boxes["top_right"]
                    strip = f_raw[py0:py1, px0:px1].copy()
                    if is_spectating and "top_right_spec" in pack_boxes:
                        spx0, spy0, spx1, spy1 = pack_boxes["top_right_spec"]
                        spec_strip = f_raw[spy0:spy1, spx0:spx1].copy()
                    if with_map_track and canvas is not None:
                        for rk in ("top_left", "compass", "bottom_left"):
                            sx0, sy0, sx1, sy1 = src_boxes[rk]
                            kx0, ky0, kx1, ky1 = pack_boxes[rk]
                            if is_spectating and spec_dy > 0 and rk in ("top_left", "compass") and (ky1 - ky0) > spec_dy:
                                # 观战顶栏会将左上小地图与指南针整体下移四十八像素 按上移对齐常规裁框
                                h_use = (ky1 - ky0) - spec_dy
                                canvas[sy0 : sy0 + h_use, sx0:sx1] = f_raw[ky0 + spec_dy : ky1, kx0:kx1]
                                canvas[sy0 + h_use : sy1, sx0:sx1] = 0
                            else:
                                canvas[sy0:sy1, sx0:sx1] = f_raw[ky0:ky1, kx0:kx1]
                        work_frame = canvas
                        if is_spectating and spec_dy > 0 and not replay_crops.has_minimap_frame(work_frame, game_ratio=game_ratio):
                            # 无观战顶栏偏移时自动回退原始未移位坐标
                            for rk in ("top_left", "compass"):
                                sx0, sy0, sx1, sy1 = src_boxes[rk]
                                kx0, ky0, kx1, ky1 = pack_boxes[rk]
                                canvas[sy0:sy1, sx0:sx1] = f_raw[ky0:ky1, kx0:kx1]
                    else:
                        work_frame = None
                    probe_img = None
                    if with_map_track and "probe" in pack_boxes:
                        rx0, ry0, rx1, ry1 = pack_boxes["probe"]
                        probe_img = f_raw[ry0:ry1, rx0:rx1]
                else:
                    work_frame = f_raw
                    if is_spectating and spec_dy > 0 and with_map_track and not replay_crops.has_minimap_frame(work_frame, game_ratio=game_ratio):
                        if spec_full_buf is None or spec_full_buf.shape != f_raw.shape:
                            spec_full_buf = np.zeros_like(f_raw)
                        spec_full_buf[: vh - spec_dy] = f_raw[spec_dy:]
                        spec_full_buf[vh - spec_dy :] = f_raw[vh - spec_dy :]
                        if replay_crops.has_minimap_frame(spec_full_buf, game_ratio=game_ratio):
                            work_frame = spec_full_buf
                    strip = cv2.resize(f_raw[ty0:ty1, tx0:tx1], (585, 120), interpolation=cv2.INTER_AREA)
                    if is_spectating and spec_dy > 0:
                        spec_strip = cv2.resize(f_raw[spec_ty0:spec_ty1, tx0:tx1], (585, 120), interpolation=cv2.INTER_AREA)
                    probe_img = None

                if (
                    with_map_track
                    and probe_img is not None
                    and t_sec <= _PREGAME_PROBE_MAX_SEC
                    and (t_sec - last_probe_t) >= _PREGAME_PROBE_INTERVAL_SEC - 1e-6
                ):
                    pregame_probes.append((round(t_sec, 3), probe_img.copy()))
                    last_probe_t = t_sec

                # 右上角 HUD 经门控筛选 观战态严禁采集本人伤害击杀助攻参与分与分数变化
                tick_idx = len(raw_ticks)
                seg_tag = int(seg_cur) if seg_cur is not None else int(last_alive_seg)
                tick_entry: dict[str, Any] = {
                    "t": round(t_sec, 3),
                    "segment_id": seg_tag,
                    "is_spectating": is_spectating,
                    "ring_closing": None,
                }
                if is_spectating:
                    for ckey in _SELF_COMBAT_FIELDS:
                        tick_entry[ckey] = None
                raw_ticks.append(tick_entry)

                if is_spectating:
                    # 观战态优先读取下移右上条带 仅提取全局队数与人数
                    first_strip = spec_strip if spec_strip is not None else strip
                    snip = _make_fake_snip(first_strip, hud)
                    field_crops = {
                        k: v
                        for k, v in replay_crops.extract_hud_field_crops(hud, snip).items()
                        if k in _GLOBAL_HUD_FIELDS
                    }
                    # 观战下移条带无命中时回退常规右上框 仍严禁本人战斗字段
                    if not field_crops and spec_strip is not None:
                        fb_snip = _make_fake_snip(strip, hud)
                        field_crops = {
                            k: v
                            for k, v in replay_crops.extract_hud_field_crops(hud, fb_snip).items()
                            if k in _GLOBAL_HUD_FIELDS
                        }
                else:
                    snip = _make_fake_snip(strip, hud)
                    field_crops = replay_crops.extract_hud_field_crops(hud, snip)
                if field_crops:
                    dirty_names, _ = ink_diff.dirty_fields(field_crops)
                    for fname in dirty_names:
                        hud_crop_refs.append((tick_idx, fname, field_crops[fname].copy()))

                if not with_map_track:
                    continue

                # 优先用缩略探针或全帧检测大地图 观战态同样保留大地图安全区候选
                has_mm = replay_crops.has_minimap_frame(work_frame, game_ratio=game_ratio)
                tick_entry["has_minimap"] = bool(has_mm)
                fm_hit = False
                if replay_crops._FULLMAP_DETECTOR_OVERRIDE is not None:
                    fm_hit = replay_crops.is_fullmap_open(work_frame, game_ratio=game_ratio)
                elif not has_mm:
                    if probe_img is not None:
                        fm_hit = replay_crops.is_fullmap_open_probe_160x90(probe_img)
                    else:
                        fm_hit = replay_crops.is_fullmap_open(work_frame, game_ratio=game_ratio)
                if fm_hit:
                    if (t_sec - last_fm_t) >= replay_crops.FULLMAP_MIN_INTERVAL_SEC - 1e-6:
                        fullmap_candidates.append((round(t_abs, 3), round(t_sec, 3), seg_tag, is_spectating))
                        last_fm_t = t_sec
                    continue

                clock_bgr: np.ndarray | None = None
                ring_closing = False
                ring_phase: int | None = None
                mm_blobs: list[Any] = []
                mm_frame: np.ndarray | None = None
                mm_bgr_160: np.ndarray | None = None

                if is_spectating:
                    prev_mm_gray = None
                    if has_mm:
                        mm_bgr, mm_bgr_160 = replay_crops.extract_minimap_96_and_160_bgr(work_frame, game_ratio=game_ratio)
                        if mm_bgr is not None:
                            mm_gray = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2GRAY)
                            dt_bgr = t_sec - last_spec_bgr_t
                            want_bgr = (dt_bgr >= replay_crops.MINIMAP_BGR_MAX_INTERVAL_SEC - 1e-6) or (
                                dt_bgr >= replay_crops.MINIMAP_BGR_MIN_INTERVAL_SEC - 1e-6
                                and replay_crops.is_minimap_steady(prev_spec_mm_gray, mm_gray)
                            )
                            mm_frame = mm_bgr if want_bgr else mm_gray
                            if want_bgr:
                                last_spec_bgr_t = t_sec
                            prev_spec_mm_gray = mm_gray
                        clock_bgr, ring_closing = replay_crops.extract_clock_crop(work_frame, game_ratio=game_ratio)
                        tick_entry["ring_closing"] = ring_closing
                        if not ring_closing and (
                            (t_sec - last_phase_t) >= replay_crops.RING_PHASE_SAMPLE_INTERVAL_SEC - 1e-6
                            or prev_closing is True
                        ):
                            rp, _ = replay_crops.read_ring_phase_badge(work_frame, game_ratio=game_ratio, ring_closing=False)
                            if rp is not None:
                                ring_phase = rp
                                tick_entry["ring_phase"] = rp
                                last_phase_t = t_sec
                        prev_closing = ring_closing
                    else:
                        prev_spec_mm_gray = None
                    cmp_bgr = replay_crops.extract_compass_heading_crop(work_frame, game_ratio=game_ratio) if has_mm else None
                    spec_leg_raw: str | None = None
                    if spectate_box is not None:
                        if legend_det is False:
                            legend_det = _lazy_load_legend_detector()
                        if legend_det is not None:
                            prev_leg_asp = layout.game_aspect()
                            try:
                                if game_ratio is not None:
                                    layout.set_game_aspect(float(game_ratio))
                                spec_leg_raw = legend_det.identify(work_frame, box=spectate_box)
                            except Exception:
                                spec_leg_raw = None
                            finally:
                                if game_ratio is not None:
                                    layout.set_game_aspect(prev_leg_asp)
                    spectate_mm_slots.append(
                        {
                            "t": round(t_sec, 3),
                            "segment_id": seg_tag,
                            "frame_96": mm_frame,
                            "mm_bgr_160": mm_bgr_160,
                            "has_minimap": bool(has_mm and mm_frame is not None),
                            "compass_bgr": cmp_bgr,
                            "clock_bgr": clock_bgr,
                            "ring_closing": ring_closing if has_mm else None,
                            "ring_phase": ring_phase,
                            "spectated_legend_raw": spec_leg_raw,
                            "is_spectating": True,
                        }
                    )
                    continue

                if seg_cur is None:
                    prev_mm_gray = None
                    continue

                if has_mm:
                    mm_bgr, mm_bgr_160 = replay_crops.extract_minimap_96_and_160_bgr(work_frame, game_ratio=game_ratio)
                    if mm_bgr is not None:
                        if mh is not None:
                            mm_blobs = mh.extract_minimap_teammate_blobs_96(mm_bgr, is_rot=bool(minimap_rotate))
                        mm_gray = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2GRAY)
                        dt_bgr = t_sec - last_bgr_t
                        want_bgr = (dt_bgr >= replay_crops.MINIMAP_BGR_MAX_INTERVAL_SEC - 1e-6) or (
                            dt_bgr >= replay_crops.MINIMAP_BGR_MIN_INTERVAL_SEC - 1e-6
                            and replay_crops.is_minimap_steady(prev_mm_gray, mm_gray)
                        )
                        mm_frame = mm_bgr if want_bgr else mm_gray
                        if want_bgr:
                            last_bgr_t = t_sec
                        prev_mm_gray = mm_gray
                    clock_bgr, ring_closing = replay_crops.extract_clock_crop(work_frame, game_ratio=game_ratio)
                    tick_entry["ring_closing"] = ring_closing
                    if not ring_closing and (
                        (t_sec - last_phase_t) >= replay_crops.RING_PHASE_SAMPLE_INTERVAL_SEC - 1e-6
                        or prev_closing is True
                    ):
                        rp, _ = replay_crops.read_ring_phase_badge(work_frame, game_ratio=game_ratio, ring_closing=False)
                        if rp is not None:
                            ring_phase = rp
                            last_phase_t = t_sec
                    prev_closing = ring_closing
                    if mh is not None:
                        want_sw = (t_sec - last_swatch_t) >= replay_crops.VITALS_SWATCH_INTERVAL_SEC - 1e-6
                        vt = mh.extract_squad_vitals_1d(
                            work_frame,
                            t_sec=t_sec,
                            segment_id=int(seg_cur),
                            aspect=game_ratio,
                            bars=(0.0, 0.0, 0.0, 0.0) if use_pack else "auto",
                            read_teammates=True,
                            sample_swatches=want_sw,
                        )
                        if vt.valid:
                            vitals_ticks.append(vt)
                            if want_sw and (vt.mate1_hue is not None or vt.mate2_hue is not None):
                                last_swatch_t = t_sec
                else:
                    prev_mm_gray = None

                cmp_bgr = replay_crops.extract_compass_heading_crop(work_frame, game_ratio=game_ratio) if has_mm else None
                mm_slots.append(
                    {
                        "t": round(t_sec, 3),
                        "segment_id": int(seg_cur),
                        "frame_96": mm_frame,
                        "mm_bgr_160": mm_bgr_160,
                        "has_minimap": bool(has_mm and mm_frame is not None),
                        "compass_bgr": cmp_bgr,
                        "clock_bgr": clock_bgr,
                        "ring_closing": ring_closing if has_mm else None,
                        "ring_phase": ring_phase,
                        "blobs": mm_blobs,
                    }
                )
        finally:
            if proc.stdout:
                proc.stdout.close()
            if not stream_eof and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
            governor.unregister_process(proc)

        frames_decoded = fidx
        if frames_decoded > 0:
            break

    del canvas
    del spec_full_buf
    return {
        "shard_idx": shard_idx,
        "raw_ticks": raw_ticks,
        "hud_crop_refs": hud_crop_refs,
        "mm_slots": mm_slots,
        "spectate_mm_slots": spectate_mm_slots,
        "pregame_probes": pregame_probes,
        "vitals_ticks": vitals_ticks,
        "fullmap_candidates": fullmap_candidates,
        "frames_decoded": frames_decoded,
    }


def decode_video_unified(
    video_path: Path,
    *,
    fps: float = 2.0,
    game_ratio: float | None = None,
    with_map_track: bool = True,
    minimap_rotate: bool | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    segments: Sequence[dict[str, Any]] | None = None,
    inferencer: CrnnInferencer | None = None,
    governor: AnalyzeResourceGovernor | None = None,
    progress_cb: Callable[[str, str, int], None] | None = None,
) -> dict[str, Any] | None:
    """单次多核分片流式统一解码主入口 返回标准化的 HUD 读数 小地图槽位 血甲与大地图帧"""
    caps = probe_ffmpeg_caps()
    info = probe_video_info(video_path)
    if caps is None or info is None:
        return None
    vw, vh, total_dur, _ = info
    t0_win = float(start_sec or 0.0)
    t1_win = float(end_sec) if (end_sec is not None and end_sec > t0_win) else total_dur
    span = max(0.0, t1_win - t0_win)
    if span <= 0.1:
        return None

    own_gov = governor is None
    gov = governor or AnalyzeResourceGovernor()
    if own_gov:
        gov.start()

    t_bench0 = time.perf_counter()
    try:
        prof = gov.current_profile(duration_sec=span)
        # 长视频先探测关键帧间隔 若为常见 1-2s GOP 则启用极速关键帧主扫 提速十倍以上
        gop_sec = probe_video_gop(caps, video_path) if span >= 60.0 else None
        use_nokey_fast = bool(gop_sec is not None and 0.25 <= gop_sec <= 2.5)
        eff_fps = (
            min(float(fps), max(0.5, round(1.0 / float(gop_sec), 3)))
            if use_nokey_fast and gop_sec is not None
            else float(fps)
        )
        n_shards = min(6, max(1, int(prof.shards))) if use_nokey_fast else min(6, max(1, int(prof.shards)))
        keyframe_pts: list[float] = _probe_keyframe_pts(caps, video_path, governor=gov) if use_nokey_fast else []
        shard_specs: list[tuple[int, float, float, list[float] | None]] = []
        if use_nokey_fast and keyframe_pts:
            # 按真实关键帧时间戳切分分片 消除边界重叠与相位漂移
            kpts_win = [p for p in keyframe_pts if t0_win - 1e-4 <= p <= t1_win + 1e-4]
            if kpts_win:
                eff_chunks = min(n_shards, len(kpts_win))
                for i in range(eff_chunks):
                    lo = (i * len(kpts_win)) // eff_chunks
                    hi = ((i + 1) * len(kpts_win)) // eff_chunks
                    sub = kpts_win[lo:hi]
                    if not sub:
                        continue
                    s_abs = sub[0]
                    e_abs = kpts_win[hi] if hi < len(kpts_win) else max(sub[-1] + 0.5, t1_win)
                    shard_specs.append((len(shard_specs), s_abs, max(0.05, e_abs - s_abs), sub))
        if not shard_specs:
            # 按实际采样步长对齐分片边界 消除相邻分片时间戳重影与缺口
            step_sec = 1.0 / max(0.25, float(eff_fps))
            raw_chunk = span / float(n_shards)
            for i in range(n_shards):
                s_rel = round((i * raw_chunk) / step_sec) * step_sec
                e_rel = span if i == n_shards - 1 else round(((i + 1) * raw_chunk) / step_sec) * step_sec
                if e_rel <= s_rel + 0.05:
                    continue
                shard_specs.append((i, t0_win + s_rel, e_rel - s_rel, None))

        pack_cfg = _build_packed_layout(vw, vh, game_ratio, include_probe=with_map_track) if caps.can_pack_rois else None

        shard_results: list[dict[str, Any]] = []
        done_cnt = 0
        # 实测大段全解纯 CPU 多分片快于 PCIe 全帧拷回 故主扫优先 nokey 或 CPU 并行
        max_workers = max(1, min(len(shard_specs), n_shards))
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="replay-dec") as pool:
            futs = []
            for idx_i, (sidx, s_abs, s_dur, s_kpts) in enumerate(shard_specs):
                futs.append(
                    pool.submit(
                        _decode_one_shard_stream,
                        sidx,
                        s_abs,
                        s_dur,
                        t0_win,
                        video_path=video_path,
                        vw=vw,
                        vh=vh,
                        fps=eff_fps,
                        game_ratio=game_ratio,
                        caps=caps,
                        governor=gov,
                        with_map_track=with_map_track,
                        minimap_rotate=minimap_rotate,
                        segments=segments,
                        pack_cfg=pack_cfg,
                        use_hwaccel=False,
                        use_nokey=use_nokey_fast,
                        keyframe_pts=s_kpts,
                    )
                )
            for fut in as_completed(futs):
                shard_results.append(fut.result())
                done_cnt += 1
                if callable(progress_cb):
                    pct = 10 + int(round(36.0 * done_cnt / max(1, len(shard_specs))))
                    cur_p = gov.current_profile()
                    progress_cb("decode", f"正在并行解码与提取帧数据（{cur_p.label} {done_cnt}/{len(shard_specs)}）…", pct)

        shard_results.sort(key=lambda r: int(r["shard_idx"]))

        # 合并分片时间轴 按时间排序并去重极近边界帧
        raw_ticks: list[dict[str, Any]] = []
        batch_crops: list[np.ndarray] = []
        batch_fields: list[str] = []
        batch_refs: list[tuple[int, str]] = []
        mm_slots: list[dict[str, Any]] = []
        spectate_mm_slots: list[dict[str, Any]] = []
        pregame_probes: list[tuple[float, np.ndarray]] = []
        vitals_ticks: list[Any] = []
        fm_cands: list[tuple[float, float, int, bool]] = []
        total_frames = 0

        for sr in shard_results:
            total_frames += int(sr["frames_decoded"])
            base_idx = len(raw_ticks)
            raw_ticks.extend(sr["raw_ticks"])
            for local_i, fname, crop in sr["hud_crop_refs"]:
                batch_crops.append(crop)
                batch_fields.append(fname)
                batch_refs.append((base_idx + local_i, fname))
            mm_slots.extend(sr["mm_slots"])
            spectate_mm_slots.extend(sr.get("spectate_mm_slots") or ())
            pregame_probes.extend(sr.get("pregame_probes") or ())
            vitals_ticks.extend(sr["vitals_ticks"])
            fm_cands.extend(sr["fullmap_candidates"])

        spectate_mm_slots.sort(key=lambda s: float(s["t"]))
        if spectate_mm_slots:
            _debounce_spectated_legends(spectate_mm_slots)
        pregame_probes.sort(key=lambda x: float(x[0]))

        if not raw_ticks:
            return None

        # 批量推理经门控筛选后的右上角 HUD 数字块 并前向沿用未变化帧读数
        if inferencer is not None and batch_crops:
            if callable(progress_cb):
                progress_cb("hud", "正在识别伤害与对局数字…", 50)
            for start in range(0, len(batch_crops), _CRNN_CHUNK_SIZE):
                sub_crops = batch_crops[start : start + _CRNN_CHUNK_SIZE]
                sub_fields = batch_fields[start : start + _CRNN_CHUNK_SIZE]
                sub_refs = batch_refs[start : start + _CRNN_CHUNK_SIZE]
                decoded = inferencer.infer_crops(sub_crops, fields=sub_fields, width=_CRNN_INFER_WIDTH)
                for (tidx, fname), dec in zip(sub_refs, decoded):
                    if dec.rejected:
                        continue
                    if fname == "ring_clock":
                        raw_ticks[tidx]["ring_clock_sec"] = parse_clock_seconds(dec.text)
                    else:
                        try:
                            raw_ticks[tidx][fname] = int(dec.text)
                        except ValueError:
                            pass

        # 对未变帧按通道前向补齐 观战态严禁补齐本人战斗数字
        last_seen_global: dict[str, int] = {}
        last_seen_self: dict[str, int] = {}
        last_seg: int | None = None
        for rt in raw_ticks:
            is_spec = bool(rt.get("is_spectating"))
            for fk in _GLOBAL_HUD_FIELDS:
                if fk in rt and rt[fk] is not None:
                    last_seen_global[fk] = int(rt[fk])
                elif fk in last_seen_global:
                    rt[fk] = last_seen_global[fk]
            if is_spec:
                for fk in _SELF_COMBAT_FIELDS:
                    rt[fk] = None
                continue
            cur_s = int(rt.get("segment_id") or 0)
            if last_seg is not None and cur_s != last_seg:
                last_seen_self.clear()
            last_seg = cur_s
            for fk in _SELF_COMBAT_FIELDS:
                if fk in rt and rt[fk] is not None:
                    last_seen_self[fk] = int(rt[fk])
                elif fk in last_seen_self:
                    rt[fk] = last_seen_self[fk]

        # 对探针命中的大地图候选按五秒去重并发精准抓帧 并保留观战标记
        fullmap_frames: list[dict[str, Any]] = []
        if with_map_track and fm_cands:
            fm_cands.sort(key=lambda x: x[1])
            dedup_cands: list[tuple[float, float, int, bool]] = []
            for t_abs, t_sec, seg_id, is_spec_fm in fm_cands:
                if not dedup_cands or (t_sec - dedup_cands[-1][1]) >= replay_crops.FULLMAP_MIN_INTERVAL_SEC - 1e-6:
                    dedup_cands.append((t_abs, t_sec, seg_id, bool(is_spec_fm)))
            if len(dedup_cands) > replay_crops.MAX_FULLMAP_FRAMES:
                step_k = max(1, len(dedup_cands) // replay_crops.MAX_FULLMAP_FRAMES)
                dedup_cands = dedup_cands[::step_k][: replay_crops.MAX_FULLMAP_FRAMES]
            with ThreadPoolExecutor(max_workers=min(4, len(dedup_cands)), thread_name_prefix="replay-fm") as fm_pool:
                fm_futs = {
                    fm_pool.submit(
                        grab_fullmap_frame_512,
                        caps,
                        video_path,
                        t_abs,
                        game_ratio=game_ratio,
                        governor=gov,
                        video_info=(vw, vh, total_dur),
                    ): (t_sec, seg_id, is_spec_fm)
                    for t_abs, t_sec, seg_id, is_spec_fm in dedup_cands
                }
                for fut in as_completed(fm_futs):
                    t_sec, seg_id, is_spec_fm = fm_futs[fut]
                    jpg = fut.result()
                    if jpg:
                        fullmap_frames.append(
                            {
                                "t": round(t_sec, 3),
                                "segment_id": seg_id,
                                "jpeg": jpg,
                                "is_spectating": bool(is_spec_fm),
                            }
                        )
            fullmap_frames.sort(key=lambda x: float(x["t"]))

        elapsed = max(0.01, time.perf_counter() - t_bench0)
        speed_x = round(span / elapsed, 1)
        final_prof = gov.current_profile(duration_sec=span)
        return {
            "vw": vw,
            "vh": vh,
            "duration": span,
            "raw_ticks": raw_ticks,
            "mm_slots": mm_slots,
            "spectate_mm_slots": spectate_mm_slots,
            "pregame_probes": pregame_probes,
            "vitals_ticks": vitals_ticks,
            "fullmap_frames": fullmap_frames,
            "decode_meta": {
                "engine": (
                    "ffmpeg_unified_nokey_packed"
                    if (use_nokey_fast and pack_cfg is not None)
                    else ("ffmpeg_unified_packed" if pack_cfg is not None else "ffmpeg_unified_full")
                ),
                "shards": len(shard_specs),
                "fps": float(eff_fps),
                "gop_sec": round(float(gop_sec), 3) if gop_sec is not None else None,
                "hwaccel": caps.hwaccel if (prof.allow_hwaccel and caps.hwaccel) else None,
                "power_mode": final_prof.power_mode,
                "decode_sec": round(elapsed, 2),
                "speed_x": speed_x,
                "frames_decoded": total_frames,
            },
        }
    finally:
        if own_gov:
            gov.stop()


def decode_high_freq_windows(
    video_path: Path,
    windows: Sequence[tuple[float, float]],
    *,
    fps: float = 20.0,
    game_ratio: float | None = None,
    t0_win: float = 0.0,
    segments: Sequence[dict[str, Any]] | None = None,
    inferencer: CrnnInferencer | None = None,
    governor: AnalyzeResourceGovernor | None = None,
) -> dict[str, Any]:
    """对交火与承压高能窗口并行执行高频精解 仅提取血甲 指南针与门控伤害"""
    caps = probe_ffmpeg_caps()
    info = probe_video_info(video_path)
    if caps is None or info is None or not windows:
        return {"micro_samples": [], "vitals_ticks": [], "hf_fps": float(fps), "windows_count": 0}
    vw, vh, total_dur, _ = info

    # 合并重叠窗口 避免重复解码同一段画面
    norm_wins: list[tuple[float, float]] = []
    for a, b in sorted((max(0.0, float(x)), min(total_dur, float(y))) for x, y in windows):
        if b - a < 0.4:
            continue
        if norm_wins and a <= norm_wins[-1][1] + 1.0:
            norm_wins[-1] = (norm_wins[-1][0], max(norm_wins[-1][1], b))
        else:
            norm_wins.append((a, b))
    if not norm_wins:
        return {"micro_samples": [], "vitals_ticks": [], "hf_fps": float(fps), "windows_count": 0}

    own_gov = governor is None
    gov = governor or AnalyzeResourceGovernor()
    if own_gov:
        gov.start()

    try:
        prof = gov.current_profile()
        pack_cfg = _build_packed_layout(vw, vh, game_ratio, include_probe=False) if caps.can_pack_rois else None
        use_pack = pack_cfg is not None and caps.can_pack_rois
        hud = hud_mod.Hud(engine=None)
        mh = replay_crops.try_load_micro_hud()
        top_cfg = hud.cfg["top_right"]
        prev_aspect = layout.game_aspect()
        try:
            if game_ratio is not None:
                layout.set_game_aspect(float(game_ratio))
            tmap = layout.Mapping((vh, vw), tuple(hud.cfg["base_resolution"]), top_cfg.get("anchor"))
            tx0, ty0, tx1, ty1 = tmap.box(top_cfg["box"])
        finally:
            if game_ratio is not None:
                layout.set_game_aspect(prev_aspect)
        tx0, ty0 = max(0, tx0), max(0, ty0)
        tx1, ty1 = min(vw, max(tx0 + 16, tx1)), min(vh, max(ty0 + 16, ty1))

        def _scan_one_window(w_idx: int, wa: float, wb: float) -> dict[str, Any]:
            w_ticks: list[dict[str, Any]] = []
            w_crops: list[tuple[int, str, np.ndarray]] = []
            w_vitals: list[Any] = []
            if use_pack:
                assert pack_cfg is not None
                p_chain, fw, fh, s_boxes, p_boxes = pack_cfg
                canvas = np.zeros((vh, vw, 3), dtype=np.uint8)
            else:
                p_chain, fw, fh = None, vw, vh
                s_boxes, p_boxes = {}, {}
                canvas = None

            ink = InkMaskDiff()
            cur_p = gov.current_profile()
            cmd = _build_shard_cmd(
                caps,
                video_path,
                t_start=t0_win + wa,
                t_dur=max(0.5, wb - wa),
                fps=fps,
                threads=cur_p.ffmpeg_threads,
                use_hwaccel=bool(cur_p.allow_hwaccel and caps.hwaccel and w_idx < 2),
                use_noref=False,
                pack_chain=p_chain if use_pack else None,
            )
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=gov.creation_flags())
            gov.register_process(proc)
            fbytes = fw * fh * 3
            fidx = 0
            stream_eof = False
            try:
                assert proc.stdout is not None
                while True:
                    buf = proc.stdout.read(fbytes)
                    if len(buf) < fbytes:
                        stream_eof = True
                        break
                    f_raw = np.frombuffer(buf, dtype=np.uint8).reshape((fh, fw, 3))
                    t_sec = max(0.0, wa + fidx / float(fps))
                    fidx += 1
                    seg_cur = _segment_for_time(t_sec, segments)
                    if seg_cur is None:
                        continue
                    if use_pack:
                        assert canvas is not None
                        px0, py0, px1, py1 = p_boxes["top_right"]
                        strip = f_raw[py0:py1, px0:px1].copy()
                        for rk in ("top_left", "compass", "bottom_left"):
                            sx0, sy0, sx1, sy1 = s_boxes[rk]
                            kx0, ky0, kx1, ky1 = p_boxes[rk]
                            canvas[sy0:sy1, sx0:sx1] = f_raw[ky0:ky1, kx0:kx1]
                        w_frame = canvas
                    else:
                        w_frame = f_raw
                        strip = cv2.resize(f_raw[ty0:ty1, tx0:tx1], (585, 120), interpolation=cv2.INTER_AREA)

                    idx_t = len(w_ticks)
                    row: dict[str, Any] = {"t": round(t_sec, 3), "segment_id": int(seg_cur)}
                    w_ticks.append(row)

                    snip = _make_fake_snip(strip, hud)
                    fc = replay_crops.extract_hud_field_crops(hud, snip)
                    cand_crops: dict[str, np.ndarray] = {}
                    for fname in ("damage", "kills", "assists"):
                        crop = fc.get(fname)
                        if crop is not None:
                            cand_crops[fname] = crop
                    cmp_crop = replay_crops.extract_compass_heading_crop(w_frame, game_ratio=game_ratio)
                    if cmp_crop is not None:
                        cand_crops["compass_heading"] = cmp_crop
                    if cand_crops:
                        dirty_names, _ = ink.dirty_fields(cand_crops)
                        for fname in dirty_names:
                            w_crops.append((idx_t, fname, cand_crops[fname].copy()))

                    if mh is not None:
                        vt = mh.extract_squad_vitals_1d(
                            w_frame,
                            t_sec=t_sec,
                            segment_id=int(seg_cur),
                            aspect=game_ratio,
                            bars=(0.0, 0.0, 0.0, 0.0) if use_pack else "auto",
                            read_teammates=True,
                            sample_swatches=False,
                        )
                        if vt.valid:
                            w_vitals.append(vt)
                            row["self_hp"] = vt.self_hp
                            row["self_shield"] = vt.self_shield
                            row["self_state"] = vt.self_state
                            row["mate1_hp"] = vt.mate1_hp
                            row["mate1_shield"] = vt.mate1_shield
                            row["mate1_state"] = vt.mate1_state
                            row["mate2_hp"] = vt.mate2_hp
                            row["mate2_shield"] = vt.mate2_shield
                            row["mate2_state"] = vt.mate2_state
            finally:
                if proc.stdout:
                    proc.stdout.close()
                if not stream_eof and proc.poll() is None:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass
                gov.unregister_process(proc)
            del canvas
            return {"idx": w_idx, "ticks": w_ticks, "crops": w_crops, "vitals": w_vitals}

        workers = max(1, min(len(norm_wins), prof.shards))
        w_results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="replay-hf") as pool:
            futs = [pool.submit(_scan_one_window, i, a, b) for i, (a, b) in enumerate(norm_wins)]
            for fut in as_completed(futs):
                w_results.append(fut.result())
        w_results.sort(key=lambda r: int(r["idx"]))

        all_ticks: list[dict[str, Any]] = []
        all_vitals: list[Any] = []
        crops_buf: list[np.ndarray] = []
        fields_buf: list[str] = []
        refs_buf: list[tuple[int, str]] = []
        for wr in w_results:
            base_i = len(all_ticks)
            all_ticks.extend(wr["ticks"])
            all_vitals.extend(wr["vitals"])
            for li, fn, crp in wr["crops"]:
                crops_buf.append(crp)
                fields_buf.append(fn)
                refs_buf.append((base_i + li, fn))

        if inferencer is not None and crops_buf:
            for st in range(0, len(crops_buf), _CRNN_CHUNK_SIZE):
                decs = inferencer.infer_crops(
                    crops_buf[st : st + _CRNN_CHUNK_SIZE],
                    fields=fields_buf[st : st + _CRNN_CHUNK_SIZE],
                    width=_CRNN_INFER_WIDTH,
                )
                for (ti, fn), dec in zip(refs_buf[st : st + _CRNN_CHUNK_SIZE], decs):
                    if dec.rejected:
                        continue
                    try:
                        val = int(dec.text)
                    except ValueError:
                        continue
                    if fn == "compass_heading":
                        if 0 <= val <= 359:
                            all_ticks[ti]["heading_deg"] = float(val)
                    else:
                        all_ticks[ti][fn] = val

        # 高频层仅保留状态发生变化的稀疏关键帧 杜绝 20Hz 下无变化帧膨胀体积
        sparse_micro: list[dict[str, Any]] = []
        prev_sig: tuple[Any, ...] | None = None
        for row in all_ticks:
            sig = (
                row.get("segment_id"),
                row.get("damage"),
                row.get("kills"),
                row.get("assists"),
                row.get("self_hp"),
                row.get("self_shield"),
                row.get("self_state"),
                row.get("mate1_hp"),
                row.get("mate1_shield"),
                row.get("mate1_state"),
                row.get("mate2_hp"),
                row.get("mate2_shield"),
                row.get("mate2_state"),
                row.get("heading_deg"),
            )
            if prev_sig is None or sig != prev_sig:
                compact = {k: v for k, v in row.items() if v is not None}
                sparse_micro.append(compact)
                prev_sig = sig

        return {
            "micro_samples": sparse_micro,
            "vitals_ticks": all_vitals,
            "hf_fps": float(fps),
            "windows_count": len(norm_wins),
        }
    finally:
        if own_gov:
            gov.stop()
