"""局内黑盒静默采集缓存与严防中途泄漏的终局原子封存器。

核心安全契约：
1. 局内（alive / knocked / dead 观战队友 / 切后台）全程只写进程私有内存，零磁盘落盘、零面板接口暴露；
2. 仅在明确收到终局信号（champion / summary / xp / 确认全队淘汰 / lobby / match_start / next_match）后
   才批量执行 ConvCTCv2 推理（通常 < 0.2s）并以原子 rename 发布 sealed=True 的 .replay.json；
3. 支持 15 秒伪结算撤回与靶场静默丢弃（绝不污染“上一局复盘”）。
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from crnn_runtime import (
    CrnnInferencer,
    InkMaskDiff,
    load_hot_inferencer,
    parse_clock_seconds,
    read_game_priors,
)
from in_match import STATE_ALIVE, STATE_DEAD, STATE_KNOCKED
from replay_analysis import (
    LATEST_INDEX_NAME,
    REPLAY_SUFFIX,
    atomic_write_json,
    build_replay_payload,
    extract_clock_crop,
    extract_compass_heading_crop,
    extract_hud_field_crops,
    prune_old_replays,
    replays_root,
)

# 严禁包含 alive / knocked / spectating / alt_tab 等任何非终局理由
SEAL_ALLOWED_REASONS = frozenset(
    ("champion", "summary", "xp", "eliminated", "squad_out", "lobby", "match_start", "next_match")
)

STATE_TO_SEG = {
    STATE_ALIVE: "alive",
    STATE_KNOCKED: "knocked",
    STATE_DEAD: "dead",
}

MAX_BUFFERED_TICKS = 480  # 单局内存硬上限 约 6 MB
HEARTBEAT_SEC = 3.0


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
    ) -> bool:
        """局内单帧静默采样：仅做 0.05ms 像素门控与纯内存缓存 绝不跑推理绝不写盘。"""
        with self._lock:
            if not self._active:
                self._active = True
                self._t0 = float(t_mono)
                self._last_t = 0.0
                self._last_hb_t = -1e9
            assert self._t0 is not None
            t_rel = max(0.0, float(t_mono) - self._t0)
            self._last_t = max(self._last_t, t_rel)
            if game_ratio is not None:
                self._game_ratio = float(game_ratio)

            if spectating:
                self._transition_segment_locked("spectating", t_rel)
                return False
            seg_state = STATE_TO_SEG.get(state or "", "alive")
            seg_id = self._transition_segment_locked(seg_state, t_rel)
            if seg_state not in ("alive", "knocked") or frame is None or frame.size == 0 or hud is None:
                return False

            top_snip = hud.top_snip(frame, field_rois=field_rois)
            clock_bgr, ring_closing = extract_clock_crop(frame, game_ratio=self._game_ratio)
            compass_bgr = extract_compass_heading_crop(frame, game_ratio=self._game_ratio)
            gate_crops: dict[str, np.ndarray] = {}
            if top_snip is not None and top_snip.img.size:
                gate_crops["top_right"] = top_snip.img
            if clock_bgr is not None and clock_bgr.size:
                gate_crops["ring_clock"] = clock_bgr
            if not gate_crops:
                return False

            force_hb = (t_rel - self._last_hb_t) >= self._heartbeat_sec
            dirty, _ = self._gate.dirty_fields(gate_crops, force_all=force_hb)
            if not dirty:
                return False
            if force_hb:
                self._last_hb_t = t_rel

            if len(self._ticks) >= self._max_ticks:
                # 满额后按偶数稀疏抽稀旧帧 保留整局头尾覆盖
                self._ticks = self._ticks[::2]

            self._ticks.append(
                {
                    "t": t_rel,
                    "segment_id": seg_id,
                    "top_snip": top_snip,
                    "clock_bgr": clock_bgr,
                    "ring_closing": ring_closing,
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
            self._reset_locked()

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
        """明确收到终局信号后 批量推理并原子发布 sealed=True 的上一局复盘。"""
        if reason not in SEAL_ALLOWED_REASONS:
            return None

        # with lock 内仅做纯内存快照提取与复位 严禁在锁内做模型推理或磁盘 IO
        with self._lock:
            if not self._active or (not self._ticks and not self._segments):
                return None
            ticks = list(self._ticks)
            segments = [dict(s) for s in self._segments]
            events = list(self._events)
            anchors = list(self._fullmap_anchors)
            ratio = self._game_ratio
            last_t = self._last_t
            self._reset_locked()

        if reason == "champion":
            events.append({"t": round(last_t, 3), "type": "champion", "segment_id": segments[-1]["segment_id"] if segments else 0})
        if extra_events:
            events.extend(extra_events)

        engine = inferencer or self._inferencer or load_hot_inferencer()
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
            }
            raw_ticks.append(raw_entry)
            if engine is None:
                continue
            snip = item.get("top_snip")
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
            chunk_size = 256
            for start in range(0, len(batch_crops), chunk_size):
                decoded = engine.infer_crops(
                    batch_crops[start : start + chunk_size],
                    fields=batch_fields[start : start + chunk_size],
                    width=96,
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

        now_iso = ended_at or datetime.now().isoformat(timespec="seconds")
        payload = build_replay_payload(
            raw_ticks=raw_ticks,
            segments=segments,
            events=events,
            weapon_holds=weapon_holds,
            fullmap_anchors=anchors,
            match_meta=match_meta,
            game_priors=priors_all,
            model_meta=engine.model_summary() if engine is not None else {},
            ended_at=now_iso,
            source="live_sealed",
        )

        root = replays_root(self._out_root)
        stem = file_stem or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = root / f"{stem}{REPLAY_SUFFIX}"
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
        prune_old_replays(root)
        return out_path, payload
