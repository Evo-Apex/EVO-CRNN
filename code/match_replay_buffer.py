"""局内黑盒静默采集缓存与严防中途泄漏的终局原子封存器。

核心安全契约：
1. 局内（alive / knocked / dead 观战队友 / 切后台）全程只写进程私有内存，零磁盘落盘、零面板接口暴露；
2. 仅在明确收到终局信号（champion / summary / xp / 确认全队淘汰 / lobby / match_start / next_match）后
   才批量执行 ConvCTCv2 推理（通常 < 0.2s）并以原子 rename 发布 sealed=True 的 .replay.json；
3. 支持 15 秒伪结算撤回与靶场静默丢弃（绝不污染“上一局复盘”）。
"""

from __future__ import annotations

from collections import deque
import copy
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

import hud as hud_mod
import layout
import minimap_vo
from crnn_runtime import (
    CrnnInferencer,
    InkMaskDiff,
    get_shared_crnn_inferencer,
    parse_clock_seconds,
    read_game_priors,
)
from in_match import STATE_ALIVE, STATE_DEAD, STATE_KNOCKED
from replay_analysis import (
    CRNN_INFER_WIDTH,
    FULLMAP_JPEG_QUALITY,
    FULLMAP_MIN_INTERVAL_SEC,
    LATEST_INDEX_NAME,
    MAX_FULLMAP_FRAMES,
    MINIMAP_BGR_MAX_INTERVAL_SEC,
    MINIMAP_BGR_MIN_INTERVAL_SEC,
    REPLAY_SUFFIX,
    RING_PHASE_SAMPLE_INTERVAL_SEC,
    VITALS_SWATCH_INTERVAL_SEC,
    _filter_ring_clocks,
    atomic_write_json,
    build_replay_payload,
    extract_clock_crop,
    extract_compass_heading_crop,
    extract_fullmap_512_jpeg,
    extract_hud_field_crops,
    extract_minimap_96_bgr,
    has_minimap_frame,
    is_fullmap_open,
    is_minimap_steady,
    link_replay_to_match,
    normalize_replay_payload,
    prune_old_replays,
    read_ring_phase_badge,
    register_sealed_trajectory,
    replays_root,
    resolve_map_info,
    synthesize_micro_hud_analytics,
    try_load_micro_hud,
)

_UNSET = object()
_ENCODE_CRCB_FN: Any = _UNSET


def _encode_minimap_crcb_48(mm_bgr: np.ndarray) -> np.ndarray | None:
    """惰性加载队友模块 压缩小地图色度缓冲"""
    global _ENCODE_CRCB_FN
    if _ENCODE_CRCB_FN is _UNSET:
        try:
            import replay_teammates

            _ENCODE_CRCB_FN = getattr(replay_teammates, "encode_minimap_crcb_48", None)
        except Exception:
            _ENCODE_CRCB_FN = None
    fn = _ENCODE_CRCB_FN
    if fn is None:
        return None
    try:
        return fn(mm_bgr)
    except Exception:
        return None

# 严禁包含 alive / knocked / spectating / alt_tab 等任何非终局理由
SEAL_ALLOWED_REASONS = frozenset(
    ("champion", "summary", "xp", "eliminated", "squad_out", "lobby", "match_start", "next_match")
)

STATE_TO_SEG = {
    STATE_ALIVE: "alive",
    STATE_KNOCKED: "knocked",
    STATE_DEAD: "dead",
}

def _build_replay_metrics(
    *,
    seal_s: float,
    payload: dict[str, Any],
    reg_meta: dict[str, Any],
    aligned_steps: list[Any],
) -> dict[str, Any]:
    """提取单局封存性能与视觉质量摘要 不改动既有载荷键"""
    non_skip = [st for st in aligned_steps if getattr(st, "state", None) != "skydive"]
    locked_n = sum(1 for st in non_skip if getattr(st, "state", None) == "locked")
    vo_lock_rate = round(locked_n / len(non_skip), 4) if non_skip else None
    spread = payload.get("squad_spread") if isinstance(payload.get("squad_spread"), dict) else {}
    spread_pts = spread.get("points") if isinstance(spread.get("points"), list) else []
    mate_detector = spread.get("detector")
    dart160_cov: float | None = None
    if mate_detector == "dart160_v2" and spread_pts:
        hit_n = sum(
            1
            for pt in spread_pts
            if isinstance(pt, dict)
            and any(isinstance(m, dict) and m.get("source") == "dart160_v2" for m in (pt.get("mates") or ()))
        )
        dart160_cov = round(hit_n / len(spread_pts), 4)
    span_m = payload.get("map_span_meters")
    jump_gt80_cnt: int | None = None
    if isinstance(span_m, (int, float)) and float(span_m) > 0:
        jumps = 0
        prev_seg: int | None = None
        prev_xy: tuple[float, float] | None = None
        for s in payload.get("samples") or ():
            if not isinstance(s, dict):
                continue
            xy = s.get("minimap_xy")
            seg = s.get("segment_id")
            if isinstance(xy, (list, tuple)) and len(xy) == 2 and s.get("minimap_state") not in ("lost", "skydive"):
                cur_xy = (float(xy[0]), float(xy[1]))
                if prev_xy is not None and prev_seg == seg:
                    dist_m = ((cur_xy[0] - prev_xy[0]) ** 2 + (cur_xy[1] - prev_xy[1]) ** 2) ** 0.5 * float(span_m)
                    if dist_m > 80.0:
                        jumps += 1
                prev_xy = cur_xy
                prev_seg = seg
            else:
                prev_xy = None
                prev_seg = seg
        jump_gt80_cnt = jumps
    return {
        "seal_s": round(float(seal_s), 3),
        "map_id": payload.get("map_slug"),
        "blind_map": bool(reg_meta.get("map_id_score") is not None),
        "vo_lock_rate": vo_lock_rate,
        "hue_raw_deg": reg_meta.get("hue_raw_deg"),
        "hue_eff_deg": spread.get("slot_hues_deg"),
        "hue_fallback": reg_meta.get("hue_fallback"),
        "hue_reason": reg_meta.get("hue_reason"),
        "mate_detector": mate_detector,
        "dart160_cov": dart160_cov,
        "jump_gt80_cnt": jump_gt80_cnt,
    }


MAX_BUFFERED_TICKS = 480  # 局内右上角条带以 JPEG 轻压缓存 480 帧约 3.5 MB
MAX_MINIMAP_FRAMES = 1600  # 96x96 灰度小地图环形缓冲上限约 14.1 MB
_SNIP_JPEG_QUALITY = 92
MINIMAP_CRUISE_SEC = 1.0  # 平跑 1 Hz
MINIMAP_COMBAT_SEC = 0.5  # 交战/HUD 变化后 8 秒内 2 Hz
MINIMAP_COMBAT_BURST_SEC = 8.0
HEARTBEAT_SEC = 3.0


def _shrink_strip_if_tall(img: np.ndarray | None, max_h: int = 48, target_h: int = 36) -> np.ndarray | None:
    """将高分辨率条带等比缩小至常规高度 控制 4K 缓冲内存占用"""
    if img is None or img.size == 0 or img.shape[0] <= max_h:
        return img
    new_w = max(1, int(round(img.shape[1] * (float(target_h) / float(img.shape[0])))))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


def _lower_current_thread_priority() -> None:
    """在 Windows 下降低后台封存线程优先级 避免抢占新开局主循环"""
    try:
        if sys.platform == "win32":
            import ctypes

            k32 = ctypes.windll.kernel32
            k32.SetThreadPriority(k32.GetCurrentThread(), -1)
    except Exception:
        pass


class _FrozenHudSnapshot:
    """冻结赛后封存所需的只读 HUD 配置与模板 与主线程状态隔离"""

    def __init__(self, hud: Any) -> None:
        self.cfg = copy.deepcopy(getattr(hud, "cfg", {}))
        field_rois = getattr(hud, "field_rois", None)
        self.field_rois = copy.deepcopy(field_rois) if field_rois is not None else None
        self.match_mode = getattr(hud, "match_mode", None)
        outline = getattr(hud, "_icon_outline", None)
        self._icon_outline = outline.copy() if outline is not None and hasattr(outline, "copy") else outline
        kp_outlines = getattr(hud, "_kp_outlines", None)
        if isinstance(kp_outlines, dict):
            self._kp_outlines = {
                k: (v.copy() if v is not None and hasattr(v, "copy") else v)
                for k, v in kp_outlines.items()
            }
        else:
            self._kp_outlines = {}
        kps = getattr(hud, "_kp_templates", None)
        if isinstance(kps, dict):
            self._kp_templates = {
                k: (v.copy() if v is not None and hasattr(v, "copy") else v) for k, v in kps.items()
            }
        elif isinstance(kps, (list, tuple)):
            self._kp_templates = [v.copy() if v is not None and hasattr(v, "copy") else v for v in kps]
        else:
            self._kp_templates = kps
        self._fallback_kp_icons = None if isinstance(hud, hud_mod.Hud) else getattr(hud, "_kp_icons", None)

    def _kp_icons(self, snip: Any, row: Any) -> Any:
        if self._fallback_kp_icons is not None:
            return self._fallback_kp_icons(snip, row)
        if not self._kp_outlines:
            return {}
        return hud_mod.Hud._kp_icons(self, snip, row)


class SealedMatchBuffer:
    """局内全内存黑盒缓存 终局瞬间 <0.5s 原子封存发布。"""

    def __init__(
        self,
        *,
        out_root: Path | None = None,
        inferencer: CrnnInferencer | None = None,
        heartbeat_sec: float = HEARTBEAT_SEC,
        max_ticks: int = MAX_BUFFERED_TICKS,
    ) -> None:
        self._out_root = out_root
        self._inferencer = inferencer
        self._heartbeat_sec = float(heartbeat_sec)
        self._max_ticks = max(8, int(max_ticks))
        self._lock = threading.Lock()
        self._publish_lock = threading.Lock()
        self._seal_queue: deque[dict[str, Any]] = deque()
        self._seal_queue_lock = threading.Lock()
        self._seal_worker: threading.Thread | None = None
        self._seal_active = False
        self._seal_idle_event = threading.Event()
        self._seal_idle_event.set()
        self._epoch = 0
        self._last_sealed_info: dict[str, Any] | None = None
        self._pending_match_id: int | None = None
        self._gate = InkMaskDiff()
        self._reset_locked()

    def _reset_locked(self) -> None:
        self._active = False
        self._t0: float | None = None
        self._last_t: float = 0.0
        self._last_hb_t: float = -1e9
        self._segment_id: int = 0
        self._current_seg: dict[str, Any] | None = None
        self._segments: list[dict[str, Any]] = []
        self._ticks: list[dict[str, Any]] = []
        self._minimap_frames: list[dict[str, Any]] = []
        self._vitals_ticks: list[Any] = []
        self._last_minimap_t: float = -1e9
        self._last_bgr_t: float = -1e9
        self._prev_mm_gray: np.ndarray | None = None
        self._last_ring_phase_t: float = -1e9
        self._last_swatch_t: float = -1e9
        self._prev_ring_closing: bool | None = None
        self._fullmap_frames: list[dict[str, Any]] = []
        self._last_fullmap_t: float = -1e9
        self._combat_burst_until: float = -1e9
        self._events: list[dict[str, Any]] = []
        self._fullmap_anchors: list[dict[str, Any]] = []
        self._game_ratio: float | None = None
        self._provisional_end_reason: str | None = None
        self._gate.reset()

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._active

    @property
    def buffered_ticks(self) -> int:
        with self._lock:
            return len(self._ticks)

    @property
    def buffered_minimap_frames(self) -> int:
        with self._lock:
            return len(self._minimap_frames)

    @property
    def buffered_fullmap_frames(self) -> int:
        with self._lock:
            return len(self._fullmap_frames)

    def _transition_segment_locked(self, seg_state: str, t_rel: float) -> int:
        if self._current_seg is None:
            self._current_seg = {
                "segment_id": self._segment_id,
                "state": seg_state,
                "t_start": round(t_rel, 3),
                "t_end": round(t_rel, 3),
            }
            self._segments.append(self._current_seg)
            return self._segment_id

        prev_state = self._current_seg["state"]
        self._current_seg["t_end"] = round(t_rel, 3)
        if prev_state == seg_state:
            return self._segment_id

        # 成盒观战与复活必须切出新 segment_id 防止赛后轨迹跨图假连线
        if prev_state in ("dead", "spectating") and seg_state in ("alive", "knocked"):
            self._segment_id += 1
            self._events.append({"t": round(t_rel, 3), "type": "respawned", "segment_id": self._segment_id})
        elif seg_state in ("dead", "spectating") and prev_state in ("alive", "knocked"):
            self._segment_id += 1
            self._events.append({"t": round(t_rel, 3), "type": "dead", "segment_id": self._segment_id})
        elif prev_state == "alive" and seg_state == "knocked":
            self._events.append({"t": round(t_rel, 3), "type": "knocked", "segment_id": self._segment_id})
        elif prev_state == "knocked" and seg_state == "alive":
            self._events.append({"t": round(t_rel, 3), "type": "revived", "segment_id": self._segment_id})

        self._current_seg = {
            "segment_id": self._segment_id,
            "state": seg_state,
            "t_start": round(t_rel, 3),
            "t_end": round(t_rel, 3),
        }
        self._segments.append(self._current_seg)
        return self._segment_id

    def note_event(self, t_mono: float, event_type: str, **extra: Any) -> None:
        with self._lock:
            if not self._active or self._t0 is None:
                return
            t_rel = max(0.0, float(t_mono) - self._t0)
            self._events.append({"t": round(t_rel, 3), "type": event_type, "segment_id": self._segment_id, **extra})

    def record_tick(
        self,
        t_mono: float,
        frame: np.ndarray | None,
        hud: Any,
        *,
        state: str | None,
        spectating: bool = False,
        game_ratio: float | None = None,
        field_rois: dict[str, Any] | None = None,
        bars: Any = _UNSET,
        top_snip: Any = None,
    ) -> bool:
        """局内单帧静默采样 像素门控与编码全部放在锁外执行"""
        with self._lock:
            if not self._active:
                self._active = True
                self._epoch += 1
                self._t0 = float(t_mono)
                self._last_t = 0.0
                self._last_hb_t = -1e9
            assert self._t0 is not None
            epoch = self._epoch
            t_rel = max(0.0, float(t_mono) - self._t0)
            self._last_t = max(self._last_t, t_rel)
            if game_ratio is not None:
                self._game_ratio = float(game_ratio)
            eff_ratio = self._game_ratio

            if spectating:
                self._transition_segment_locked("spectating", t_rel)
                return False
            seg_state = STATE_TO_SEG.get(state or "", "alive")
            seg_id = self._transition_segment_locked(seg_state, t_rel)
            if seg_state not in ("alive", "knocked") or frame is None or frame.size == 0 or hud is None:
                return False

            eff_bars = layout.bars() if bars is _UNSET else bars
            last_fm_t = self._last_fullmap_t
            last_hb_t = self._last_hb_t
            last_phase_t = self._last_ring_phase_t
            prev_ring_closing = self._prev_ring_closing
            combat_burst_until = self._combat_burst_until
            last_mm_t = self._last_minimap_t
            last_bgr_t = self._last_bgr_t
            prev_mm_gray = self._prev_mm_gray
            last_swatch_t = self._last_swatch_t
            prev_gate_masks = dict(self._gate._prev_masks)

        # 热路径锁外检测全屏地图 透传黑边参数走倒置短路快路
        if is_fullmap_open(frame, game_ratio=eff_ratio, bars=eff_bars):
            if (t_rel - last_fm_t) >= FULLMAP_MIN_INTERVAL_SEC - 1e-6:
                jpg = extract_fullmap_512_jpeg(
                    frame,
                    quality=FULLMAP_JPEG_QUALITY,
                    game_ratio=eff_ratio,
                    bars=eff_bars,
                )
                if jpg:
                    with self._lock:
                        if not self._active or self._epoch != epoch:
                            return False
                        self._last_fullmap_t = t_rel
                        if len(self._fullmap_frames) >= MAX_FULLMAP_FRAMES:
                            self._fullmap_frames = self._fullmap_frames[::2]
                        self._fullmap_frames.append({"t": t_rel, "segment_id": seg_id, "jpeg": jpg})
            return False

        # 复用同帧已有右上角条带 避免重复裁切复制
        eff_top_snip = top_snip if (top_snip is not None and field_rois is None) else hud.top_snip(frame, field_rois=field_rois)
        clock_bgr, ring_closing = extract_clock_crop(frame, game_ratio=eff_ratio)
        ring_phase: int | None = None
        if not ring_closing and (
            (t_rel - last_phase_t) >= RING_PHASE_SAMPLE_INTERVAL_SEC - 1e-6
            or prev_ring_closing is True
        ):
            rp, _ = read_ring_phase_badge(frame, game_ratio=eff_ratio, ring_closing=False)
            if rp is not None:
                ring_phase = rp
        gate_crops: dict[str, np.ndarray] = {}
        if eff_top_snip is not None and eff_top_snip.img.size:
            gate_crops["top_right"] = eff_top_snip.img
        if clock_bgr is not None and clock_bgr.size:
            gate_crops["ring_clock"] = clock_bgr
        if not gate_crops:
            return False

        force_hb = (t_rel - last_hb_t) >= self._heartbeat_sec
        dirty: list[str] = []
        updated_masks: dict[str, np.ndarray] = {}
        for name, bgr in gate_crops.items():
            mask = self._gate.ink_mask(bgr)
            prev_m = prev_gate_masks.get(name)
            score = 255.0 if prev_m is None else self._gate.block_max_diff(mask, prev_m)
            if force_hb or prev_m is None or score > self._gate.trigger_thresh:
                dirty.append(name)
                updated_masks[name] = mask

        eff_burst_until = max(combat_burst_until, t_rel + MINIMAP_COMBAT_BURST_SEC) if (dirty and not force_hb) else combat_burst_until
        mm_interval = MINIMAP_COMBAT_SEC if t_rel <= eff_burst_until else MINIMAP_CRUISE_SEC
        sample_mm = (t_rel - last_mm_t) >= mm_interval - 1e-6

        # 仅在脏帧或小地图采样帧提取指南针朝向 避免空闲帧冗余拷贝
        compass_bgr = (
            _shrink_strip_if_tall(extract_compass_heading_crop(frame, game_ratio=eff_ratio))
            if (dirty or sample_mm)
            else None
        )
        clock_bgr_store = _shrink_strip_if_tall(clock_bgr)

        mm_entry: dict[str, Any] | None = None
        new_prev_mm_gray: np.ndarray | None = None
        did_want_bgr = False
        new_vt: Any = None
        swatch_hit = False
        if sample_mm:
            mh = try_load_micro_hud()
            has_mm = has_minimap_frame(frame, game_ratio=eff_ratio)
            mm_blobs: list[Any] = []
            mm_crcb_48: np.ndarray | None = None
            if has_mm:
                mm_bgr = extract_minimap_96_bgr(frame, game_ratio=eff_ratio)
                if mm_bgr is not None:
                    if mh is not None:
                        mm_blobs = mh.extract_minimap_teammate_blobs_96(mm_bgr, is_rot=False)
                    mm_gray = cv2.cvtColor(mm_bgr, cv2.COLOR_BGR2GRAY)
                    dt_bgr = t_rel - last_bgr_t
                    want_bgr = (dt_bgr >= MINIMAP_BGR_MAX_INTERVAL_SEC - 1e-6) or (
                        dt_bgr >= MINIMAP_BGR_MIN_INTERVAL_SEC - 1e-6 and is_minimap_steady(prev_mm_gray, mm_gray)
                    )
                    # BGR 关键帧已包含完整色度 仅灰度帧保存 48x48 CrCb 缓冲
                    mm_crcb_48 = None if want_bgr else _encode_minimap_crcb_48(mm_bgr)
                    mm_frame = mm_bgr if want_bgr else mm_gray
                    did_want_bgr = want_bgr
                    new_prev_mm_gray = mm_gray
                else:
                    mm_frame = None
                if mh is not None:
                    want_sw = (t_rel - last_swatch_t) >= VITALS_SWATCH_INTERVAL_SEC - 1e-6
                    vt = mh.extract_squad_vitals_1d(
                        frame,
                        t_sec=t_rel,
                        segment_id=seg_id,
                        aspect=eff_ratio,
                        bars=eff_bars,
                        read_teammates=True,
                        sample_swatches=want_sw,
                    )
                    if vt.valid:
                        new_vt = vt
                        swatch_hit = bool(want_sw and (vt.mate1_hue is not None or vt.mate2_hue is not None))
            else:
                mm_frame = None
            mm_entry = {
                "t": t_rel,
                "segment_id": seg_id,
                "frame_96": mm_frame,
                "mm_crcb_48": mm_crcb_48,
                "has_minimap": bool(has_mm and mm_frame is not None),
                "compass_bgr": compass_bgr if has_mm else None,
                "blobs": mm_blobs,
            }

        snip_jpg: bytes | None = None
        snip_meta: dict[str, Any] | None = None
        if dirty and eff_top_snip is not None and getattr(eff_top_snip, "img", None) is not None and eff_top_snip.img.size:
            ok_enc, buf_enc = cv2.imencode(".jpg", eff_top_snip.img, [int(cv2.IMWRITE_JPEG_QUALITY), _SNIP_JPEG_QUALITY])
            if ok_enc:
                snip_jpg = buf_enc.tobytes()
                snip_meta = {
                    "box": eff_top_snip.box,
                    "base": eff_top_snip.base,
                    "x0": eff_top_snip.x0,
                    "y0": eff_top_snip.y0,
                    "sx": eff_top_snip.sx,
                    "custom": getattr(eff_top_snip, "custom", False),
                    "map": eff_top_snip.map,
                }

        with self._lock:
            if not self._active or self._epoch != epoch:
                return False
            if updated_masks:
                self._gate._prev_masks.update(updated_masks)
            if ring_phase is not None:
                self._last_ring_phase_t = t_rel
            self._prev_ring_closing = ring_closing
            if dirty and not force_hb:
                self._combat_burst_until = max(self._combat_burst_until, t_rel + MINIMAP_COMBAT_BURST_SEC)
            if sample_mm and mm_entry is not None:
                self._last_minimap_t = t_rel
                if did_want_bgr:
                    self._last_bgr_t = t_rel
                self._prev_mm_gray = new_prev_mm_gray
                if new_vt is not None:
                    if len(self._vitals_ticks) >= MAX_MINIMAP_FRAMES:
                        self._vitals_ticks = self._vitals_ticks[::2]
                    self._vitals_ticks.append(new_vt)
                    if swatch_hit:
                        self._last_swatch_t = t_rel
                if len(self._minimap_frames) >= MAX_MINIMAP_FRAMES:
                    self._minimap_frames = self._minimap_frames[::2]
                self._minimap_frames.append(mm_entry)
            if not dirty:
                return False
            if force_hb:
                self._last_hb_t = t_rel
            if len(self._ticks) >= self._max_ticks:
                self._ticks = self._ticks[::2]
            self._ticks.append(
                {
                    "t": t_rel,
                    "segment_id": seg_id,
                    "top_snip": None if snip_jpg is not None else eff_top_snip,
                    "top_snip_jpg": snip_jpg,
                    "top_snip_meta": snip_meta,
                    "clock_bgr": clock_bgr_store,
                    "ring_closing": ring_closing,
                    "ring_phase": ring_phase,
                    "compass_bgr": compass_bgr,
                }
            )
            return True

    def mark_provisional_end(self, reason: str) -> None:
        with self._lock:
            self._provisional_end_reason = reason

    def cancel_provisional_end(self) -> None:
        """误判结算 15 秒内恢复存活时撤回待封存标记。"""
        with self._lock:
            self._provisional_end_reason = None

    def discard(self) -> None:
        """靶场或无效段直接清空内存 绝不落盘。"""
        with self._lock:
            self._epoch += 1
            self._reset_locked()

    def take_snapshot(self, reason: str) -> dict[str, Any] | None:
        """0.05ms 纯内存双缓冲切槽：在锁内瞬间取出本局快照并复位缓冲，下一局可立即录制绝不串局。"""
        if reason not in SEAL_ALLOWED_REASONS:
            return None
        with self._lock:
            if not self._active or (not self._ticks and not self._segments):
                return None
            snap = {
                "reason": reason,
                "ticks": list(self._ticks),
                "mm_frames": list(self._minimap_frames),
                "vitals_ticks": list(self._vitals_ticks),
                "fullmap_frames": list(self._fullmap_frames),
                "segments": [dict(s) for s in self._segments],
                "events": list(self._events),
                "anchors": list(self._fullmap_anchors),
                "ratio": self._game_ratio,
                "last_t": self._last_t,
            }
            self._epoch += 1
            self._reset_locked()
            return snap

    def seal_snapshot(
        self,
        snapshot: dict[str, Any],
        *,
        hud: Any = None,
        match_meta: dict[str, Any] | None = None,
        weapon_holds: list[dict[str, Any]] | None = None,
        extra_events: list[dict[str, Any]] | None = None,
        inferencer: CrnnInferencer | None = None,
        priors: dict[str, Any] | None = None,
        ended_at: str | None = None,
        file_stem: str | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        """在锁外对已切槽快照执行推理 配准与原子落盘"""
        t_seal_start = time.perf_counter()
        try:
            return self._seal_snapshot_inner(
                snapshot,
                t_seal_start=t_seal_start,
                hud=hud,
                match_meta=match_meta,
                weapon_holds=weapon_holds,
                extra_events=extra_events,
                inferencer=inferencer,
                priors=priors,
                ended_at=ended_at,
                file_stem=file_stem,
            )
        finally:
            try:
                from replay_vision import clear_atlas_pyramid_cache

                clear_atlas_pyramid_cache()
            except Exception:
                pass

    def _seal_snapshot_inner(
        self,
        snapshot: dict[str, Any],
        *,
        t_seal_start: float,
        hud: Any = None,
        match_meta: dict[str, Any] | None = None,
        weapon_holds: list[dict[str, Any]] | None = None,
        extra_events: list[dict[str, Any]] | None = None,
        inferencer: CrnnInferencer | None = None,
        priors: dict[str, Any] | None = None,
        ended_at: str | None = None,
        file_stem: str | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        reason = str(snapshot["reason"])
        ticks = list(snapshot["ticks"])
        mm_frames = list(snapshot["mm_frames"])
        vitals_ticks = list(snapshot.get("vitals_ticks") or ())
        fullmap_frames = list(snapshot["fullmap_frames"])
        segments = list(snapshot["segments"])
        events = list(snapshot["events"])
        anchors = list(snapshot["anchors"])
        ratio = snapshot["ratio"]
        last_t = float(snapshot["last_t"])

        if reason == "champion":
            events.append({"t": round(last_t, 3), "type": "champion", "segment_id": segments[-1]["segment_id"] if segments else 0})
        if extra_events:
            events.extend(extra_events)

        engine = inferencer or self._inferencer or get_shared_crnn_inferencer()
        raw_ticks: list[dict[str, Any]] = []
        batch_crops: list[np.ndarray] = []
        batch_fields: list[str] = []
        batch_refs: list[tuple[int, str]] = []

        for idx, item in enumerate(ticks):
            clk = item.get("clock_bgr")
            cmp_bgr = item.get("compass_bgr")
            raw_entry: dict[str, Any] = {
                "t": item["t"],
                "segment_id": item["segment_id"],
                "ring_closing": item.get("ring_closing"),
                "ring_phase": item.get("ring_phase"),
            }
            raw_ticks.append(raw_entry)
            if engine is None:
                continue
            snip = item.get("top_snip")
            if snip is None and item.get("top_snip_jpg") is not None and hud is not None:
                raw_jpg = np.frombuffer(item["top_snip_jpg"], dtype=np.uint8)
                dec_img = cv2.imdecode(raw_jpg, cv2.IMREAD_COLOR)
                meta = item.get("top_snip_meta") or {}
                if dec_img is not None and dec_img.size:
                    snip = hud_mod.Snip.__new__(hud_mod.Snip)
                    snip.map = meta.get("map")
                    snip.custom = bool(meta.get("custom", False))
                    snip.sx = float(meta.get("sx", 1.0))
                    snip.box = meta.get("box")
                    snip.base = meta.get("base")
                    snip.x0 = int(meta.get("x0", 0))
                    snip.y0 = int(meta.get("y0", 0))
                    snip.img = dec_img
                    snip.regions = {}
                    snip._thumb = None
            if hud is not None and snip is not None:
                field_crops = extract_hud_field_crops(hud, snip)
                for fname, crop in field_crops.items():
                    batch_crops.append(crop)
                    batch_fields.append(fname)
                    batch_refs.append((idx, fname))
            if clk is not None and clk.size:
                batch_crops.append(clk)
                batch_fields.append("ring_clock")
                batch_refs.append((idx, "ring_clock"))
            if cmp_bgr is not None and cmp_bgr.size:
                batch_crops.append(cmp_bgr)
                batch_fields.append("compass_heading")
                batch_refs.append((idx, "compass_heading"))

        if engine is not None and batch_crops:
            chunk_size = 64
            for start in range(0, len(batch_crops), chunk_size):
                decoded = engine.infer_crops(
                    batch_crops[start : start + chunk_size],
                    fields=batch_fields[start : start + chunk_size],
                    width=CRNN_INFER_WIDTH,
                )
                for (tick_idx, fname), dec in zip(batch_refs[start : start + chunk_size], decoded):
                    if dec.rejected:
                        continue
                    if fname == "ring_clock":
                        raw_ticks[tick_idx]["ring_clock_sec"] = parse_clock_seconds(dec.text)
                    elif fname == "compass_heading":
                        try:
                            raw_ticks[tick_idx]["heading_deg"] = float(int(dec.text))
                        except ValueError:
                            pass
                    else:
                        try:
                            raw_ticks[tick_idx][fname] = int(dec.text)
                        except ValueError:
                            pass

        priors_all = dict(priors if priors is not None else read_game_priors())
        if ratio is not None:
            priors_all["game_aspect_ratio"] = round(ratio, 4)
        priors_all["seal_reason"] = reason
        priors_all["fullmap_frames_buffered"] = len(fullmap_frames)

        # 终局在锁外执行零 PyTorch 双路里程计（LK + 2D FFT）与 map_register 全局配准
        reg_meta: dict[str, Any] = {}
        aligned_steps: list[minimap_vo.VoStep] = []
        aligned_frames: list[np.ndarray] = []
        aligned_crcb_48: list[np.ndarray | None] = []
        aligned_headings: list[float | None] = []
        blobs_per_frame: list[list[Any]] = []
        match_meta_eff = dict(match_meta or {})
        if mm_frames or fullmap_frames:
            valid_idx = [
                i
                for i, mf in enumerate(mm_frames)
                if mf.get("has_minimap") and (mf.get("frame_96") is not None or mf.get("gray_96") is not None)
            ]
            mm_headings: list[float | None] = [None] * len(valid_idx)
            if engine is not None and valid_idx:
                cmp_crops: list[np.ndarray] = []
                cmp_pos: list[int] = []
                for pos, mi in enumerate(valid_idx):
                    cb = mm_frames[mi].get("compass_bgr")
                    if cb is not None and cb.size:
                        cmp_crops.append(cb)
                        cmp_pos.append(pos)
                for start in range(0, len(cmp_crops), 64):
                    sub = cmp_crops[start : start + 64]
                    decs = engine.infer_crops(sub, fields=["compass_heading"] * len(sub), width=CRNN_INFER_WIDTH)
                    for pos, dec in zip(cmp_pos[start : start + 64], decs):
                        if not dec.rejected:
                            try:
                                mm_headings[pos] = float(int(dec.text))
                            except ValueError:
                                pass

            vo_valid = (
                minimap_vo.estimate_trajectory_odometry(
                    [mm_frames[i].get("frame_96") if mm_frames[i].get("frame_96") is not None else mm_frames[i].get("gray_96") for i in valid_idx],
                    [mm_frames[i]["t"] for i in valid_idx],
                    [mm_frames[i]["segment_id"] for i in valid_idx],
                    headings_deg=mm_headings,
                    minimap_rotate=priors_all.get("minimap_rotate"),
                )
                if valid_idx
                else []
            )
            vo_by_idx = {slot_i: (st, hdg) for slot_i, st, hdg in zip(valid_idx, vo_valid, mm_headings)}
            skydive_mask: list[bool] = []
            zero_frame = np.zeros((minimap_vo.VO_SIZE, minimap_vo.VO_SIZE), dtype=np.uint8)
            last_cum_x, last_cum_y = 0.0, 0.0
            last_seg_id: int | None = None
            for i, mf in enumerate(mm_frames):
                cur_seg = int(mf["segment_id"])
                if last_seg_id != cur_seg:
                    last_cum_x, last_cum_y = 0.0, 0.0
                    last_seg_id = cur_seg
                blobs_per_frame.append(list(mf.get("blobs") or []))
                if i in vo_by_idx:
                    st_i, hdg_i = vo_by_idx[i]
                    last_cum_x, last_cum_y = float(st_i.cum_x_px), float(st_i.cum_y_px)
                    f96 = mf.get("frame_96") if mf.get("frame_96") is not None else mf.get("gray_96")
                    aligned_steps.append(st_i)
                    aligned_frames.append(f96)
                    aligned_crcb_48.append(mf.get("mm_crcb_48"))
                    aligned_headings.append(hdg_i if hdg_i is not None else st_i.heading_deg)
                    skydive_mask.append(False)
                else:
                    aligned_steps.append(
                        minimap_vo.VoStep(
                            t=float(mf["t"]),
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
                    aligned_crcb_48.append(None)
                    aligned_headings.append(None)
                    skydive_mask.append(True)

            map_slug, _ = resolve_map_info({"match": match_meta_eff})
            clk_solved = _filter_ring_clocks(
                [(float(rt["t"]), rt.get("ring_clock_sec"), rt.get("ring_closing")) for rt in raw_ticks]
            )
            ring_t_live = [float(rt["t"]) for rt in raw_ticks]
            ring_clk_live = [c[0] for c in clk_solved]
            # 使用 RANSAC 时钟滤波确认后的 ring_closing（未确认闪烁帧保持 None），避免缩圈中途偶发闪烁误拆轮次
            ring_cls_live = [c[2] for c in clk_solved]
            ring_ph_live = [rt.get("ring_phase") for rt in raw_ticks]
            fused_pts, reg_anchors = register_sealed_trajectory(
                frames_96=aligned_frames,
                vo_steps=aligned_steps,
                fullmap_frames=fullmap_frames,
                skydive_mask=skydive_mask,
                headings_deg=aligned_headings,
                minimap_rotate=priors_all.get("minimap_rotate"),
                ring_t_secs=ring_t_live,
                ring_clock_secs=ring_clk_live,
                ring_closings=ring_cls_live,
                ring_phases=ring_ph_live,
                map_slug=map_slug,
                base_dir=self._out_root,
                out_meta=reg_meta,
            )
            if reg_meta.get("resolved_map_slug"):
                match_meta_eff.setdefault("map", str(reg_meta["resolved_map_slug"]))
                priors_all["resolved_map_slug"] = str(reg_meta["resolved_map_slug"])
            if reg_anchors:
                anchors.extend(reg_anchors)

            # 按同 segment 最近时间将里程计位姿（以及可选全局配准坐标）回填到 raw_ticks
            by_seg: dict[int, list[tuple[float, minimap_vo.VoStep]]] = {}
            for st in aligned_steps:
                by_seg.setdefault(st.segment_id, []).append((st.t, st))
            fused_by_seg: dict[int, list[tuple[float, dict[str, Any]]]] = {}
            for fp in fused_pts:
                fused_by_seg.setdefault(int(fp["segment_id"]), []).append((float(fp["t"]), fp))

            for rt in raw_ticks:
                seg_key = int(rt.get("segment_id", 0))
                t_rt = float(rt["t"])
                cand_list = by_seg.get(seg_key)
                if cand_list:
                    best_t_s, best_st = min(cand_list, key=lambda row: abs(row[0] - t_rt))
                    if abs(best_t_s - t_rt) <= 2.5:
                        rt["minimap_state"] = best_st.state
                        rt["minimap_conf"] = best_st.confidence
                        if best_st.state != "skydive":
                            rt["vo_dx_px"] = best_st.dx_px
                            rt["vo_dy_px"] = best_st.dy_px
                            rt["vo_cum_x_px"] = best_st.cum_x_px
                            rt["vo_cum_y_px"] = best_st.cum_y_px
                            rt["vo_method"] = best_st.method
                        if best_st.heading_deg is not None and rt.get("heading_deg") is None:
                            rt["heading_deg"] = best_st.heading_deg
                fused_cands = fused_by_seg.get(seg_key)
                if fused_cands:
                    best_t_f, best_fp = min(fused_cands, key=lambda row: abs(row[0] - t_rt))
                    if abs(best_t_f - t_rt) <= 2.5:
                        rt["minimap_xy"] = best_fp["minimap_xy"]
                        rt["minimap_state"] = best_fp["minimap_state"]
                        if best_fp.get("minimap_conf") is not None:
                            rt["minimap_conf"] = best_fp["minimap_conf"]
                        if best_fp.get("ring_phase") is not None and rt.get("ring_phase") is None:
                            rt["ring_phase"] = best_fp["ring_phase"]

        now_iso = ended_at or datetime.now().isoformat(timespec="seconds")
        has_micro = bool(
            vitals_ticks or blobs_per_frame or any(c is not None for c in aligned_crcb_48) or reg_meta.get("fused_objs")
        )
        payload = build_replay_payload(
            raw_ticks=raw_ticks,
            segments=segments,
            events=events,
            weapon_holds=weapon_holds,
            fullmap_anchors=anchors,
            match_meta=match_meta_eff,
            game_priors=priors_all,
            model_meta=engine.model_summary() if engine is not None else {},
            ended_at=now_iso,
            source="live_sealed",
            defer_normalize=has_micro,
        )
        if has_micro:
            micro = synthesize_micro_hud_analytics(
                vitals_ticks=vitals_ticks,
                blobs_per_frame=blobs_per_frame,
                fights=payload.get("fights") or (),
                fused_objs=reg_meta.get("fused_objs") or (),
                vo_steps=aligned_steps,
                anchors_objs=reg_meta.get("anchors_objs") or (),
                fullmap_anchors=anchors,
                atlas_ref=reg_meta.get("atlas_ref"),
                map_calib=reg_meta.get("map_calib"),
                headings_deg=aligned_headings or None,
                minimap_rotate=priors_all.get("minimap_rotate"),
                events=payload.get("events") or (),
                frames_96=aligned_frames,
                frames_crcb_48=aligned_crcb_48,
            )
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
            # 延后归一并传入 vitals_ticks 避免重复计算压力分析
            payload = normalize_replay_payload(payload, vitals_ticks=vitals_ticks)
        if reg_meta.get("resolved_map_slug") and not payload.get("map_slug"):
            payload["map_slug"] = str(reg_meta["resolved_map_slug"])
        payload["replay_metrics"] = _build_replay_metrics(
            seal_s=time.perf_counter() - t_seal_start,
            payload=payload,
            reg_meta=reg_meta,
            aligned_steps=aligned_steps,
        )

        root = replays_root(self._out_root)
        stem = file_stem or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = root / f"{stem}{REPLAY_SUFFIX}"
        with self._publish_lock:
            atomic_write_json(out_path, payload)
            atomic_write_json(
                root / LATEST_INDEX_NAME,
                {
                    "schema_version": payload["schema_version"],
                    "sealed": True,
                    "ended_at": payload["ended_at"],
                    "file": out_path.name,
                    "match": payload.get("match") or {},
                    "summary": payload.get("summary") or {},
                },
            )
            self._last_sealed_info = {
                "path": out_path,
                "match": payload.get("match") or {},
                "summary": payload.get("summary") or {},
            }
            if self._pending_match_id is not None:
                link_replay_to_match(
                    self._pending_match_id,
                    out_path,
                    base_dir=self._out_root,
                    summary=payload.get("summary") or {},
                    match_meta=payload.get("match") or {},
                )
                self._pending_match_id = None
            prune_old_replays(root)
        return out_path, payload

    def link_last_sealed_to_match(self, match_id: int) -> Path | None:
        """将刚封存（或正在后台封存）的上一局复盘关联到战绩 match_id（零 evo.db 改动）。"""
        try:
            mid = int(match_id)
        except (TypeError, ValueError):
            return None
        if mid <= 0:
            return None
        with self._publish_lock:
            with self._seal_queue_lock:
                bg_alive = (
                    self._seal_active
                    or bool(self._seal_queue)
                    or (self._seal_worker is not None and self._seal_worker.is_alive())
                )
            if bg_alive:
                self._pending_match_id = mid
                return None
            info = self._last_sealed_info
            if info is None or not Path(info["path"]).is_file():
                self._pending_match_id = mid
                return None
            return link_replay_to_match(
                mid,
                info["path"],
                base_dir=self._out_root,
                summary=info.get("summary") or {},
                match_meta=info.get("match") or {},
            )

    def seal_and_publish(
        self,
        reason: str,
        *,
        hud: Any = None,
        match_meta: dict[str, Any] | None = None,
        weapon_holds: list[dict[str, Any]] | None = None,
        extra_events: list[dict[str, Any]] | None = None,
        inferencer: CrnnInferencer | None = None,
        priors: dict[str, Any] | None = None,
        ended_at: str | None = None,
        file_stem: str | None = None,
    ) -> tuple[Path, dict[str, Any]] | None:
        """明确收到终局信号后 同步批量推理并原子发布 sealed=True 的上一局复盘。"""
        snap = self.take_snapshot(reason)
        if snap is None:
            return None
        return self.seal_snapshot(
            snap,
            hud=hud,
            match_meta=match_meta,
            weapon_holds=weapon_holds,
            extra_events=extra_events,
            inferencer=inferencer,
            priors=priors,
            ended_at=ended_at,
            file_stem=file_stem,
        )

    def _run_seal_worker(self) -> None:
        """单线程 FIFO 串行消费后台封存队列 防止并发争抢共享模型与底图缓存"""
        _lower_current_thread_priority()
        while True:
            with self._seal_queue_lock:
                if not self._seal_queue:
                    self._seal_active = False
                    self._seal_worker = None
                    self._seal_idle_event.set()
                    return
                self._seal_active = True
                job = self._seal_queue.popleft()
            try:
                out_path, payload = self.seal_snapshot(
                    job["snap"],
                    hud=job["hud"],
                    match_meta=job["match_meta"],
                    weapon_holds=job["weapon_holds"],
                    extra_events=job["extra_events"],
                    inferencer=job["inferencer"],
                    priors=job["priors"],
                    ended_at=job["ended_at"],
                    file_stem=job["file_stem"],
                )
                on_done = job["on_done"]
                if on_done is not None:
                    on_done(out_path, payload)
            except Exception as err:
                on_error = job["on_error"]
                if on_error is not None:
                    on_error(err)

    def seal_and_publish_async(
        self,
        reason: str,
        *,
        hud: Any = None,
        match_meta: dict[str, Any] | None = None,
        weapon_holds: list[dict[str, Any]] | None = None,
        extra_events: list[dict[str, Any]] | None = None,
        inferencer: CrnnInferencer | None = None,
        priors: dict[str, Any] | None = None,
        ended_at: str | None = None,
        file_stem: str | None = None,
        on_done: Callable[[Path, dict[str, Any]], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> bool:
        """亚毫秒同步切槽拿快照并交由单线程串行队列写盘 防并发竞争与串局"""
        snap = self.take_snapshot(reason)
        if snap is None:
            return False
        hud_frozen = _FrozenHudSnapshot(hud) if hud is not None else None
        job = {
            "snap": snap,
            "hud": hud_frozen,
            "match_meta": dict(match_meta) if match_meta else None,
            "weapon_holds": [dict(h) for h in weapon_holds] if weapon_holds else None,
            "extra_events": [dict(e) for e in extra_events] if extra_events else None,
            "inferencer": inferencer,
            "priors": dict(priors) if priors is not None else None,
            "ended_at": ended_at,
            "file_stem": file_stem,
            "on_done": on_done,
            "on_error": on_error,
        }
        with self._seal_queue_lock:
            self._seal_queue.append(job)
            self._seal_idle_event.clear()
            if self._seal_worker is None or not self._seal_worker.is_alive():
                th = threading.Thread(target=self._run_seal_worker, name="replay-seal", daemon=True)
                self._seal_worker = th
                th.start()
        return True

    def wait_pending(self, timeout: float = 5.0) -> bool:
        """收尾阶段在总超时预算内等待后台封存队列落盘完成 并返回是否全部结束"""
        return self._seal_idle_event.wait(timeout=max(0.1, float(timeout)))
