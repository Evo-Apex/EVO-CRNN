"""Zero-PyTorch dual-path streaming HUD & real-time DPS engine.

Designed to run identically on:
  1. Live passive capture streams (Evo GameCamera: dxcam / WGC / OBS at 3.33-5 Hz)
  2. Offline 4K60 fast-scan video streams (FFmpeg d3d11va + ROI-Atlas pipe)

Strictly deterministic: NO internal `time.monotonic()` calls — all hysteresis,
fight-gap timeouts, and rolling DPS windows operate exclusively on `t_sec`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class StreamEvent:
    kind: str
    t_sec: float
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "t_sec": round(self.t_sec, 4), **self.payload}


@dataclass(frozen=True)
class FightWindow:
    fight_id: int
    t_start: float
    t_last: float
    total_damage: int
    hits_count: int
    kills_gained: int
    assists_gained: int
    peak_dps_3s: float
    effective_dps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InkMaskDiff:
    """Translucent-HUD-immune high-pass change gate (~0.05 ms CPU per tick).

    Suppresses smooth semi-transparent background terrain/sky motion behind Apex's
    frosted HUD via 5x5 local high-pass + deadzone (`tau_bg=22`), then applies 4x4
    block-max pooling so even a single-digit change (188 -> 189) triggers reliably
    while 180-deg camera flicks stay silent.
    """

    def __init__(
        self,
        deadzone: float = 22.0,
        trigger_thresh: float = 14.0,
        downsample: int = 2,
    ) -> None:
        self.deadzone = float(deadzone)
        self.trigger_thresh = float(trigger_thresh)
        self.downsample = max(1, int(downsample))
        self._prev_masks: dict[str, np.ndarray] = {}

    def ink_mask(self, bgr: np.ndarray) -> np.ndarray:
        if bgr is None or bgr.size == 0 or bgr.shape[0] == 0 or bgr.shape[1] == 0:
            return np.zeros((0, 0), dtype=np.float32)
        if bgr.ndim == 3:
            c = bgr.shape[2]
            if c == 1:
                gray = bgr[:, :, 0]
            elif c == 4:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGRA2GRAY)
            else:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = bgr
        h, w = gray.shape[:2]
        if self.downsample > 1 and h >= 12 and w >= 12:
            gray = cv2.resize(
                gray,
                (max(4, w // self.downsample), max(4, h // self.downsample)),
                interpolation=cv2.INTER_AREA,
            )
        gf = gray.astype(np.float32)
        blur = cv2.boxFilter(gf, ddepth=-1, ksize=(5, 5), borderType=cv2.BORDER_REPLICATE)
        return np.maximum(0.0, np.abs(gf - blur) - self.deadzone)

    def block_max_diff(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        if mask_a.size == 0 or mask_b.size == 0:
            return 0.0
        if mask_a.shape != mask_b.shape:
            return 255.0
        diff = np.abs(mask_a - mask_b)
        h, w = diff.shape[:2]
        pooled = cv2.blur(diff, (2, 2)) if (h >= 2 and w >= 2) else diff
        return float(pooled.max()) if pooled.size else 0.0

    def dirty_fields(
        self,
        crops: dict[str, np.ndarray],
        *,
        force_all: bool = False,
        force_fields: set[str] | None = None,
    ) -> tuple[list[str], dict[str, float]]:
        dirty: list[str] = []
        scores: dict[str, float] = {}
        forced = force_fields or set()
        for name, bgr in crops.items():
            mask = self.ink_mask(bgr)
            prev = self._prev_masks.get(name)
            score = 255.0 if prev is None else self.block_max_diff(mask, prev)
            scores[name] = round(score, 2)
            if force_all or (name in forced) or prev is None or score > self.trigger_thresh:
                dirty.append(name)
                self._prev_masks[name] = mask
        return dirty, scores

    def reset(self) -> None:
        self._prev_masks.clear()


class DamageStreamTracker:
    """Two-waterline monotonic ratchet for glitch-free streaming HUD counters.

    Eliminates both downward occlusion glitches (1118 -> 11) AND the fatal upward
    ratchet trap (a 1-frame 245 -> 845 misread permanently locking the floor):
      - delta < 0: rejected immediately
      - delta == 0: discards any unconfirmed pending upward spike (emits rollback)
      - 0 < delta <= instant_cap (220): 0-tick provisional emit; promotes to committed
        as soon as the next valid own-HUD reading is >= candidate
      - instant_cap < delta <= hold_cap (650): holds 1 tick before committing
      - delta > hold_cap: requires 2 consecutive agreeing own-HUD readings (reconnect catch-up)
    """

    def __init__(
        self,
        instant_cap: int = 220,
        hold_cap: int = 650,
        agree_tol: int = 150,
    ) -> None:
        self.instant_cap = int(instant_cap)
        self.hold_cap = int(hold_cap)
        self.agree_tol = int(agree_tol)
        self.reset()

    def reset(self) -> None:
        self.damage_committed: int = 0
        self.kills_committed: int = 0
        self.assists_committed: int = 0
        self.participation_committed: int = 0
        self._pending_dmg: tuple[float, int, bool] | None = None  # (t_sec, val, emitted_provisional)
        self._big_jump_hist: list[tuple[float, int]] = []
        self._pending_counters: dict[str, tuple[float, int]] = {}
        self.last_valid_t: float | None = None

    def pending_fields(self) -> set[str]:
        """Fields holding unconfirmed upward jumps that require a genuine 2nd OCR tick."""
        out: set[str] = set(self._pending_counters.keys())
        if self._pending_dmg is not None or self._big_jump_hist:
            out.add("damage")
        return out

    def _update_small_counter(
        self,
        name: str,
        raw_val: int | None,
        t_sec: float,
        committed: int,
    ) -> tuple[int, int]:
        if raw_val is None or raw_val < committed:
            return committed, 0
        delta = raw_val - committed
        if delta == 0:
            self._pending_counters.pop(name, None)
            return committed, 0
        if delta <= 3:
            prev = self._pending_counters.get(name)
            if prev is not None and raw_val >= prev[1]:
                confirmed = prev[1]
                if raw_val == confirmed:
                    self._pending_counters.pop(name, None)
                else:
                    # Commit 2-frame-confirmed lower bound and hold higher reading pending
                    self._pending_counters[name] = (t_sec, raw_val)
                return confirmed, confirmed - committed
            self._pending_counters[name] = (t_sec, raw_val)
            return committed, 0
        # Large counter jump (>3 in one tick) needs 2 confirming ticks
        prev = self._pending_counters.get(name)
        if prev is not None and abs(raw_val - prev[1]) <= 2:
            confirmed = min(raw_val, prev[1])
            self._pending_counters.pop(name, None)
            return confirmed, confirmed - committed
        self._pending_counters[name] = (t_sec, raw_val)
        return committed, 0

    def update(
        self,
        t_sec: float,
        *,
        damage: int | None = None,
        kills: int | None = None,
        assists: int | None = None,
        participation: int | None = None,
        own_hud: bool = True,
        spectating: bool = False,
    ) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        if not own_hud or spectating:
            return events
        self.last_valid_t = float(t_sec)

        # Update kills / assists / participation ratchets
        k_new, dk = self._update_small_counter("kills", kills, t_sec, self.kills_committed)
        a_new, da = self._update_small_counter("assists", assists, t_sec, self.assists_committed)
        p_new, dp = self._update_small_counter("participation", participation, t_sec, self.participation_committed)
        self.kills_committed, self.assists_committed, self.participation_committed = k_new, a_new, p_new
        if dk or da or dp:
            events.append(
                StreamEvent(
                    kind="kp.committed",
                    t_sec=t_sec,
                    payload={
                        "kills": self.kills_committed,
                        "assists": self.assists_committed,
                        "participation": self.participation_committed,
                        "delta_kills": dk,
                        "delta_assists": da,
                        "delta_participation": dp,
                    },
                )
            )

        if damage is None:
            return events

        d_raw = int(damage)
        delta = d_raw - self.damage_committed

        # Check if an earlier pending candidate is now confirmed or reverted
        if self._pending_dmg is not None:
            p_t, p_val, was_emitted = self._pending_dmg
            if d_raw >= p_val:
                # Previous candidate confirmed! Promote p_val to committed.
                inc = p_val - self.damage_committed
                self.damage_committed = p_val
                self._pending_dmg = None
                self._big_jump_hist.clear()
                events.append(
                    StreamEvent(
                        kind="damage.committed",
                        t_sec=p_t,
                        payload={"damage": self.damage_committed, "delta": inc, "confirmed_at": round(t_sec, 4)},
                    )
                )
                delta = d_raw - self.damage_committed
            elif d_raw == self.damage_committed:
                # Reverted cleanly -> neutralize single-frame upward spike!
                self._pending_dmg = None
                if was_emitted:
                    events.append(
                        StreamEvent(
                            kind="damage.rollback",
                            t_sec=t_sec,
                            payload={"damage": self.damage_committed, "discarded": p_val},
                        )
                    )
                return events
            elif d_raw < self.damage_committed:
                # Transient downward occlusion; keep pending state untouched for 1 tick
                return events
            else:
                # d_raw is between committed and p_val: treat d_raw as the safer lower bound
                inc = d_raw - self.damage_committed
                self.damage_committed = d_raw
                self._pending_dmg = None
                events.append(
                    StreamEvent(
                        kind="damage.committed",
                        t_sec=t_sec,
                        payload={"damage": self.damage_committed, "delta": inc, "adjusted_from": p_val},
                    )
                )
                return events

        if delta <= 0:
            self._big_jump_hist.clear()
            return events

        if delta <= self.instant_cap:
            self._pending_dmg = (t_sec, d_raw, True)
            self._big_jump_hist.clear()
            events.append(
                StreamEvent(
                    kind="damage.provisional",
                    t_sec=t_sec,
                    payload={"damage": d_raw, "delta": delta},
                )
            )
        elif delta <= self.hold_cap:
            self._pending_dmg = (t_sec, d_raw, False)
            self._big_jump_hist.clear()
        else:
            # Implausible single-tick burst (>650): require 2 consecutive agreeing valid frames
            self._big_jump_hist.append((t_sec, d_raw))
            if len(self._big_jump_hist) >= 2:
                prev_t, prev_v = self._big_jump_hist[-2]
                if abs(d_raw - prev_v) <= self.agree_tol and d_raw >= prev_v:
                    inc = d_raw - self.damage_committed
                    self.damage_committed = d_raw
                    self._big_jump_hist.clear()
                    events.append(
                        StreamEvent(
                            kind="damage.committed",
                            t_sec=prev_t,
                            payload={"damage": self.damage_committed, "delta": inc, "reconnect_catchup": True},
                        )
                    )
                else:
                    self._big_jump_hist = [(t_sec, d_raw)]
        return events


class FightSegmenter:
    """Real-time sliding-window DPS (3s/5s) + discrete combat engagement segmenter."""

    def __init__(self, gap_timeout: float = 6.0, tick_dt: float = 0.25) -> None:
        self.gap_timeout = float(gap_timeout)
        self.tick_dt = float(tick_dt)
        self.reset()

    def reset(self) -> None:
        self._ring: deque[tuple[float, int]] = deque()
        self._fight_id: int = 0
        self._active: dict[str, Any] | None = None
        self.completed_fights: list[FightWindow] = []

    def _prune(self, now: float) -> None:
        cutoff = now - 15.0
        while self._ring and self._ring[0][0] < cutoff:
            self._ring.popleft()

    def rolling_dps(self, now: float, window_sec: float = 3.0) -> float:
        self._prune(now)
        lo = now - window_sec
        dmg = sum(d for t, d in self._ring if t > lo)
        return round(dmg / max(window_sec, 0.5), 2)

    def _close_active(self) -> StreamEvent | None:
        if self._active is None:
            return None
        a = self._active
        dur = max((a["t_last"] - a["t_start"]) + self.tick_dt, 1.0)
        fw = FightWindow(
            fight_id=a["fight_id"],
            t_start=round(a["t_start"], 3),
            t_last=round(a["t_last"], 3),
            total_damage=a["total_damage"],
            hits_count=a["hits_count"],
            kills_gained=a["kills_gained"],
            assists_gained=a["assists_gained"],
            peak_dps_3s=round(a["peak_dps_3s"], 2),
            effective_dps=round(a["total_damage"] / dur, 2),
        )
        self.completed_fights.append(fw)
        self._active = None
        return StreamEvent(kind="fight.ended", t_sec=fw.t_last, payload=fw.to_dict())

    def ingest(
        self,
        t_sec: float,
        *,
        delta_damage: int = 0,
        delta_kills: int = 0,
        delta_assists: int = 0,
    ) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        if self._active is not None and (t_sec - self._active["t_last"]) >= self.gap_timeout:
            ev = self._close_active()
            if ev is not None:
                events.append(ev)

        if delta_damage > 0 or delta_kills > 0 or delta_assists > 0:
            if delta_damage > 0:
                self._ring.append((t_sec, int(delta_damage)))
            dps3 = self.rolling_dps(t_sec, 3.0)
            dps5 = self.rolling_dps(t_sec, 5.0)
            if self._active is None:
                self._fight_id += 1
                self._active = {
                    "fight_id": self._fight_id,
                    "t_start": t_sec,
                    "t_last": t_sec,
                    "total_damage": int(delta_damage),
                    "hits_count": 1 if delta_damage > 0 else 0,
                    "kills_gained": int(delta_kills),
                    "assists_gained": int(delta_assists),
                    "peak_dps_3s": dps3,
                }
                events.append(
                    StreamEvent(
                        kind="fight.started",
                        t_sec=t_sec,
                        payload={"fight_id": self._fight_id, "dps_3s": dps3, "dps_5s": dps5},
                    )
                )
            else:
                self._active["t_last"] = t_sec
                self._active["total_damage"] += int(delta_damage)
                if delta_damage > 0:
                    self._active["hits_count"] += 1
                self._active["kills_gained"] += int(delta_kills)
                self._active["assists_gained"] += int(delta_assists)
                self._active["peak_dps_3s"] = max(self._active["peak_dps_3s"], dps3)
                events.append(
                    StreamEvent(
                        kind="fight.updated",
                        t_sec=t_sec,
                        payload={
                            "fight_id": self._active["fight_id"],
                            "total_damage": self._active["total_damage"],
                            "dps_3s": dps3,
                            "dps_5s": dps5,
                        },
                    )
                )
        return events

    def flush(self) -> list[StreamEvent]:
        ev = self._close_active()
        return [ev] if ev is not None else []


class StreamingHudPipeline:
    """协同字墨差分门控 窄框分桶批推理 跨帧对数后验融合与交火追踪"""

    def __init__(
        self,
        inferencer: Any,
        *,
        hud_width: int = 96,
        min_conf: float | None = None,
        min_valid_prob: float | None = None,
        heartbeat_sec: float = 3.0,
        combat_hold_sec: float = 6.0,
        auto_width_buckets: bool = True,
        enable_logit_ema: bool = True,
        ema_alpha: float = 0.60,
        heartbeat_max_fields: int = 2,
    ) -> None:
        self.inferencer = inferencer
        self.hud_width = int(hud_width)
        cal = (getattr(inferencer, "meta", None) or {}).get("calibrated_thresholds") or {}
        self.min_conf = float(cal.get("min_conf", 0.65)) if min_conf is None else float(min_conf)
        self.min_valid_prob = (
            float(cal.get("min_valid_prob", 0.45))
            if min_valid_prob is None
            else float(min_valid_prob)
        )
        self.heartbeat_sec = float(heartbeat_sec)
        self.combat_hold_sec = float(combat_hold_sec)
        self.auto_width_buckets = bool(auto_width_buckets)
        self.enable_logit_ema = bool(enable_logit_ema)
        self.ema_alpha = float(np.clip(ema_alpha, 0.1, 1.0))
        self.heartbeat_max_fields = int(heartbeat_max_fields)
        self.gate = InkMaskDiff()
        self.tracker = DamageStreamTracker()
        self.segmenter = FightSegmenter()
        self._last_heartbeat_t: float = -1e9
        self._last_change_t: float = -1e9
        self._hb_cursor: int = 0
        self._cached_fields: dict[str, int | str | None] = {}
        self._ema_state: dict[str, tuple[int, np.ndarray, float]] = {}

    def recommended_interval_sec(self, t_sec: float) -> float:
        """双档采样节律 交火期五赫兹 巡航期三点三赫兹"""
        return 0.20 if (t_sec - self._last_change_t) <= self.combat_hold_sec else 0.30

    def _pick_heartbeat_fields(self, field_names: list[str]) -> set[str]:
        if not field_names:
            return set()
        if self.heartbeat_max_fields <= 0 or self.heartbeat_max_fields >= len(field_names):
            return set(field_names)
        picked: set[str] = set()
        n_f = len(field_names)
        for offset in range(self.heartbeat_max_fields):
            picked.add(field_names[(self._hb_cursor + offset) % n_f])
        self._hb_cursor = (self._hb_cursor + self.heartbeat_max_fields) % n_f
        return picked

    def _infer_dirty_fields(
        self,
        dirty: list[str],
        crops_by_field: dict[str, np.ndarray],
        scores: dict[str, float],
        prev_known: set[str],
    ) -> dict[str, Any]:
        """按宽度分桶批量推理脏字段 并在字墨未突变且边缘置信度时执行跨帧后验融合"""
        has_raw = callable(getattr(self.inferencer, "infer_crops_v2_raw", None))
        if not has_raw:
            decs = self.inferencer.infer_crops_v2(
                [crops_by_field[f] for f in dirty],
                fields=dirty,
                width=self.hud_width,
                min_conf=self.min_conf,
                min_valid_prob=self.min_valid_prob,
            )
            return dict(zip(dirty, decs))

        from model.decode_v2 import decode_batch_v2, normalize_logits_to_tbc
        from model.infer_onnx import select_width_bucket

        use_buckets = self.auto_width_buckets and bool(getattr(self.inferencer, "dynamic_width", False))
        in_h = int(getattr(self.inferencer, "input_height", 32))
        charset = str(getattr(self.inferencer, "charset", "0123456789+-?:/"))

        # 按裁片等比缩放宽度分桶 避免一至两位数窄框陪绑九十六宽输入
        groups: dict[int, list[str]] = {}
        for fname in dirty:
            if use_buckets:
                bw = select_width_bucket([crops_by_field[fname]], height=in_h, max_width=self.hud_width)
            else:
                bw = self.hud_width
            groups.setdefault(bw, []).append(fname)

        out_decs: dict[str, Any] = {}
        stable_thresh = self.gate.trigger_thresh * 0.85
        alpha = self.ema_alpha
        beta = 1.0 - alpha

        for bw, fnames in groups.items():
            logits_raw, v_raw, used_w = self.inferencer.infer_crops_v2_raw(
                [crops_by_field[f] for f in fnames],
                width=bw,
            )
            tbc = normalize_logits_to_tbc(logits_raw).astype(np.float32, copy=False)
            v_arr = (
                np.asarray(v_raw, dtype=np.float32).reshape(-1)
                if v_raw is not None
                else np.full((len(fnames),), 8.0, dtype=np.float32)
            )
            cur_decs = decode_batch_v2(
                tbc,
                fields=fnames,
                valid_logits=v_arr,
                charset=charset,
                min_conf=self.min_conf,
                min_valid_prob=self.min_valid_prob,
            )
            for bi, (fname, cur_d) in enumerate(zip(fnames, cur_decs)):
                cur_lg = tbc[:, bi, :]
                cur_vl = float(v_arr[bi])
                is_ink_stable = (fname in prev_known) and (scores.get(fname, 255.0) <= stable_thresh)
                prev_ema = self._ema_state.get(fname)

                if (not self.enable_logit_ema) or (not is_ink_stable):
                    # 字墨突变或首次出现时立刻重置后验缓存 严防旧数字拖影
                    self._ema_state[fname] = (used_w, cur_lg.copy(), cur_vl)
                    out_decs[fname] = cur_d
                    continue

                if prev_ema is not None and prev_ema[0] == used_w and prev_ema[1].shape == cur_lg.shape:
                    fused_lg = alpha * cur_lg + beta * prev_ema[1]
                    fused_vl = alpha * cur_vl + beta * prev_ema[2]
                    # 仅对边缘置信度或轻微噪点帧启用融合结果 极高置信清晰帧直接保持原判
                    is_borderline = cur_d.rejected or (cur_d.confidence < 0.92)
                    if is_borderline:
                        fused_d = decode_batch_v2(
                            fused_lg[:, None, :],
                            fields=[fname],
                            valid_logits=np.array([fused_vl], dtype=np.float32),
                            charset=charset,
                            min_conf=self.min_conf,
                            min_valid_prob=self.min_valid_prob,
                        )[0]
                        if (not fused_d.rejected and cur_d.rejected) or (
                            not fused_d.rejected and fused_d.confidence > cur_d.confidence
                        ):
                            cur_d = fused_d
                    self._ema_state[fname] = (used_w, fused_lg, fused_vl)
                else:
                    self._ema_state[fname] = (used_w, cur_lg.copy(), cur_vl)
                out_decs[fname] = cur_d
        return out_decs

    def process_crops(
        self,
        t_sec: float,
        crops_by_field: dict[str, np.ndarray],
        *,
        own_hud: bool = True,
        spectating: bool = False,
    ) -> tuple[dict[str, Any], list[StreamEvent]]:
        prev_known = set(self.gate._prev_masks.keys())
        hb_due = (t_sec - self._last_heartbeat_t) >= self.heartbeat_sec
        forced = self.tracker.pending_fields() & set(crops_by_field.keys())
        if hb_due:
            self._last_heartbeat_t = t_sec
            forced = forced | self._pick_heartbeat_fields(list(crops_by_field.keys()))
        dirty, scores = self.gate.dirty_fields(
            crops_by_field,
            force_all=False,
            force_fields=forced,
        )

        visual_change = any(
            scores.get(f, 0.0) > self.gate.trigger_thresh
            for f in crops_by_field
            if f in prev_known
        )

        # 本帧拒识字段严禁回放缓存中的未确认旧值
        tick_readings: dict[str, int | str | None] = {}
        if dirty:
            dec_map = self._infer_dirty_fields(dirty, crops_by_field, scores, prev_known)
            for fname in dirty:
                d = dec_map[fname]
                if d.rejected:
                    tick_readings[fname] = None
                    self._cached_fields.pop(fname, None)
                    continue
                try:
                    val: int | str = int(d.text)
                except ValueError:
                    val = d.text
                tick_readings[fname] = val
                self._cached_fields[fname] = val

        pending = self.tracker.pending_fields() & set(crops_by_field.keys())

        def _val_for(field_name: str) -> int | None:
            if field_name in tick_readings:
                v = tick_readings[field_name]
                return v if isinstance(v, int) else None
            if field_name in pending:
                return None
            v = self._cached_fields.get(field_name)
            return v if isinstance(v, int) else None

        events = self.tracker.update(
            t_sec,
            damage=_val_for("damage"),
            kills=_val_for("kills"),
            assists=_val_for("assists"),
            participation=_val_for("participation"),
            own_hud=own_hud,
            spectating=spectating,
        )
        if visual_change or any(
            e.kind in ("damage.provisional", "damage.committed", "kp.committed") for e in events
        ):
            self._last_change_t = t_sec

        dd = sum(e.payload.get("delta", 0) for e in events if e.kind == "damage.committed")
        dk = sum(e.payload.get("delta_kills", 0) for e in events if e.kind == "kp.committed")
        da = sum(e.payload.get("delta_assists", 0) for e in events if e.kind == "kp.committed")
        events.extend(self.segmenter.ingest(t_sec, delta_damage=dd, delta_kills=dk, delta_assists=da))

        snapshot = {
            "t_sec": round(t_sec, 4),
            "dirty_count": len(dirty),
            "damage": self.tracker.damage_committed,
            "kills": self.tracker.kills_committed,
            "assists": self.tracker.assists_committed,
            "participation": self.tracker.participation_committed,
            "dps_3s": self.segmenter.rolling_dps(t_sec, 3.0),
            "dps_5s": self.segmenter.rolling_dps(t_sec, 5.0),
            "next_interval_sec": self.recommended_interval_sec(t_sec),
        }
        return snapshot, events


def build_ffmpeg_roi_atlas_filter(
    video_w: int,
    video_h: int,
    *,
    fps: float | None = None,
    use_d3d11va: bool = True,
    hud_out_w: int = 585,
    hud_out_h: int = 120,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | None = None,
) -> str:
    """Build an Evo-ffmpeg-whitelist-compatible ROI-Atlas filtergraph (exact top_right HUD).

    Uses ONLY filters verified in Evo's static `build_ffmpeg.py`:
    `fps`, `hwdownload`, `format`, `crop`, `scale`, `showinfo`.
    Places `fps` BEFORE `hwdownload` so unused D3D11 frames are dropped in VRAM.
    Even-aligns crop bounds for NV12 chroma safety and outputs the exact 585x120
    canonical strip expected by `HudPreprocessor`.
    """
    from preprocess.screen_cropper import HUD_TOP_ANCHOR, HUD_TOP_ROI, ScreenMapping, parse_aspect

    prefix_ops: list[str] = []
    if fps is not None and fps > 0:
        prefix_ops.append(f"fps={fps:g}:start_time=0")
    if use_d3d11va:
        prefix_ops.extend(["hwdownload", "format=nv12"])
    mapper = ScreenMapping.create((video_h, video_w), HUD_TOP_ANCHOR, parse_aspect(aspect), bars)
    x0, y0, x1, y1 = mapper.box(HUD_TOP_ROI, (video_h, video_w))
    # Even-align coordinates for NV12 4:2:0 subsampling
    cx = (x0 // 2) * 2
    cy = (y0 // 2) * 2
    cw = max(16, min(video_w - cx, ((x1 - cx + 1) // 2) * 2))
    ch = max(16, min(video_h - cy, ((y1 - cy + 1) // 2) * 2))
    prefix_ops.append(f"crop={cw}:{ch}:{cx}:{cy}")
    prefix_ops.append(f"scale={hud_out_w}:{hud_out_h}:flags=fast_bilinear")
    prefix_ops.append("showinfo")
    return ",".join(prefix_ops)
