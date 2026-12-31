from __future__ import annotations

import unittest

import cv2
import numpy as np

from model.decode_v2 import DecodedField, decode_batch_v2
from stream.hud_stream import (
    DamageStreamTracker,
    FightSegmenter,
    InkMaskDiff,
    StreamingHudPipeline,
    build_ffmpeg_roi_atlas_filter,
)


class StreamingHudTests(unittest.TestCase):
    def test_ink_mask_diff_ignores_translucent_bg_but_catches_digit_flip(self) -> None:
        gate = InkMaskDiff(deadzone=22.0, trigger_thresh=14.0, downsample=2)
        base_a = np.full((48, 120, 3), 55, dtype=np.uint8)
        cv2.putText(base_a, "188", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)

        # Simulate translucent background luminance sweep (+55) under same digits "188"
        base_b = np.full((48, 120, 3), 110, dtype=np.uint8)
        cv2.putText(base_b, "188", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)

        # Simulate single-digit change "188" -> "189" on same background
        base_c = np.full((48, 120, 3), 110, dtype=np.uint8)
        cv2.putText(base_c, "189", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (245, 245, 245), 2)

        d1, _ = gate.dirty_fields({"damage": base_a})
        self.assertEqual(d1, ["damage"])

        # Smooth background sweep should stay below trigger or much smaller than digit flip
        _, s_bg = gate.dirty_fields({"damage": base_b})
        d_digit, s_digit = gate.dirty_fields({"damage": base_c})
        self.assertEqual(d_digit, ["damage"])
        self.assertGreater(s_digit["damage"], s_bg["damage"])

    def test_damage_tracker_two_waterline_neutralizes_upward_and_downward_glitches(self) -> None:
        tr = DamageStreamTracker(instant_cap=220, hold_cap=650)

        # 0 -> 120 (provisional) -> 165 (confirms 120, provisional 165) -> 165 (confirms 165)
        ev1 = tr.update(1.0, damage=120)
        self.assertEqual([e.kind for e in ev1], ["damage.provisional"])
        self.assertEqual(tr.damage_committed, 0)

        ev2 = tr.update(1.2, damage=165)
        self.assertIn("damage.committed", [e.kind for e in ev2])
        self.assertEqual(tr.damage_committed, 120)

        ev3 = tr.update(1.4, damage=165)
        self.assertEqual(tr.damage_committed, 165)

        # Single-frame upward glitch: 165 -> 365 -> reverts to 165 (must NOT lock floor at 365!)
        ev_spike = tr.update(1.6, damage=365)
        self.assertEqual([e.kind for e in ev_spike], ["damage.provisional"])
        ev_rb = tr.update(1.8, damage=165)
        self.assertEqual([e.kind for e in ev_rb], ["damage.rollback"])
        self.assertEqual(tr.damage_committed, 165)

        # Downward occlusion glitch (165 -> 16) ignored cleanly
        ev_occ = tr.update(2.0, damage=16)
        self.assertEqual(ev_occ, [])
        self.assertEqual(tr.damage_committed, 165)

        # Spectator switch (damage=1420) hard-vetoed when spectating=True
        ev_spec = tr.update(2.2, damage=1420, spectating=True)
        self.assertEqual(ev_spec, [])
        self.assertEqual(tr.damage_committed, 165)

        # Reconnect large jump (>650): requires 2 consecutive agreeing own-HUD frames
        self.assertEqual(tr.update(10.0, damage=1150), [])
        self.assertEqual(tr.damage_committed, 165)
        ev_rec = tr.update(10.3, damage=1150)
        self.assertEqual([e.kind for e in ev_rec], ["damage.committed"])
        self.assertEqual(tr.damage_committed, 1150)

    def test_fight_segmenter_splits_engagements_and_computes_burst_dps(self) -> None:
        seg = FightSegmenter(gap_timeout=6.0, tick_dt=0.2)
        ev0 = seg.ingest(10.0, delta_damage=110)
        self.assertEqual([e.kind for e in ev0], ["fight.started"])
        seg.ingest(11.0, delta_damage=140, delta_kills=1)
        self.assertAlmostEqual(seg.rolling_dps(11.0, 3.0), 250.0 / 3.0, places=2)

        # 7.5s gap closes fight #1 and opens fight #2 cleanly
        ev_gap = seg.ingest(18.5, delta_damage=95)
        self.assertEqual([e.kind for e in ev_gap], ["fight.ended", "fight.started"])
        self.assertEqual(len(seg.completed_fights), 1)
        self.assertEqual(seg.completed_fights[0].total_damage, 250)
        self.assertEqual(seg.completed_fights[0].kills_gained, 1)

        ev_end = seg.flush()
        self.assertEqual(len(ev_end), 1)
        self.assertEqual(seg.completed_fights[1].effective_dps, 95.0)

    def test_ffmpeg_roi_atlas_filter_order(self) -> None:
        vf = build_ffmpeg_roi_atlas_filter(3840, 2160, fps=5, use_d3d11va=True)
        # fps MUST come before hwdownload so dropped frames stay in VRAM
        self.assertLess(vf.index("fps=5"), vf.index("hwdownload"))
        # Exact Evo top_right box (1466,46,439,90) x2 on 4K -> even-aligned (2932,92,878,180)
        self.assertIn("crop=878:180:2932:92", vf)
        self.assertIn("scale=585:120:flags=fast_bilinear", vf)
        self.assertTrue(vf.endswith("showinfo"))

    def test_ink_mask_handles_monochrome_bgra_empty_and_single_stroke(self) -> None:
        gate = InkMaskDiff(deadzone=22.0, trigger_thresh=14.0, downsample=2)
        self.assertEqual(gate.ink_mask(np.empty((0, 0, 3), dtype=np.uint8)).size, 0)
        mono = np.full((34, 40, 1), 60, dtype=np.uint8)
        self.assertEqual(gate.ink_mask(mono).ndim, 2)
        bgra = np.full((34, 40, 4), 60, dtype=np.uint8)
        self.assertEqual(gate.ink_mask(bgra).ndim, 2)

        # Single-stroke change "5" -> "6" at canonical HUD crop size (34x40) must trigger > 14.0
        a = np.full((34, 40, 3), 40, dtype=np.uint8)
        b = np.full((34, 40, 3), 40, dtype=np.uint8)
        cv2.putText(a, "5", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2)
        cv2.putText(b, "6", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 245, 245), 2)
        gate.dirty_fields({"kills": a})
        dirty, scores = gate.dirty_fields({"kills": b})
        self.assertEqual(dirty, ["kills"])
        self.assertGreater(scores["kills"], 14.0)

    def test_streaming_pipeline_blocks_stale_cached_replay_and_recovers_cruise_cadence(self) -> None:
        class _FakeInf:
            meta = {"calibrated_thresholds": {"min_conf": 0.8, "min_valid_prob": 0.5}}

            def __init__(self) -> None:
                self.calls = 0
                self.script = [
                    # Tick 1: genuine 165
                    [DecodedField("165", 0.99, 0.99, True, 0.0, False)],
                    # Tick 2: confirm 165
                    [DecodedField("165", 0.99, 0.99, True, 0.0, False)],
                    # Tick 3: 1-frame upward OCR spike -> 1150 (> hold_cap)
                    [DecodedField("1150", 0.90, 0.90, True, 0.0, False)],
                    # Tick 4: occluded/rejected crop (must NOT replay cached 1150!)
                    [DecodedField("1150", 0.30, 0.10, True, 0.0, True)],
                    # Tick 5: returns to real 165
                    [DecodedField("165", 0.99, 0.99, True, 0.0, False)],
                ]

            def infer_crops_v2(self, crops, **kwargs):
                idx = min(self.calls, len(self.script) - 1)
                self.calls += 1
                return self.script[idx]

        pipe = StreamingHudPipeline(_FakeInf(), heartbeat_sec=3.0, combat_hold_sec=6.0)
        self.assertAlmostEqual(pipe.min_conf, 0.8)
        self.assertAlmostEqual(pipe.min_valid_prob, 0.5)

        static_crop = np.full((37, 93, 3), 50, dtype=np.uint8)
        cv2.putText(static_crop, "165", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)

        pipe.process_crops(1.0, {"damage": static_crop})
        pipe.process_crops(1.3, {"damage": static_crop})
        self.assertEqual(pipe.tracker.damage_committed, 165)

        # Force spike on heartbeat tick t=4.2, then rejected on t=4.5, then clean 165 on t=4.8
        pipe.process_crops(4.2, {"damage": static_crop})
        pipe.process_crops(4.5, {"damage": static_crop})
        pipe.process_crops(4.8, {"damage": static_crop})
        self.assertEqual(pipe.tracker.damage_committed, 165)

        # After > combat_hold_sec of static heartbeats, must return to 3.33 Hz (0.30s) cruise
        snap, _ = pipe.process_crops(12.0, {"damage": static_crop})
        self.assertAlmostEqual(snap["next_interval_sec"], 0.30)

    def test_small_counter_commits_lower_bound_and_strict_dfa_rejects_leading_zeros(self) -> None:
        tr = DamageStreamTracker()
        # Tick 1 pending kills=1, Tick 2 misreads kills=3 -> must commit confirmed lower bound 1, NOT 3
        tr.update(1.0, kills=1)
        self.assertEqual(tr.kills_committed, 0)
        tr.update(1.3, kills=3)
        self.assertEqual(tr.kills_committed, 1)
        # Tick 3 reverts to 1 -> must NOT commit 3
        tr.update(1.6, kills=1)
        self.assertEqual(tr.kills_committed, 1)

        # Strict DFA rejects leading-zero hallucinations ("00", "05", "+0") and supports preset "v2"
        logits = np.full((4, 1, 16), -10.0, dtype=np.float32)
        logits[0, 0, 1] = 10.0  # '0'
        logits[1, 0, 0] = 10.0  # blank
        logits[2, 0, 6] = 10.0  # '5'
        logits[3, 0, 0] = 10.0
        dec = decode_batch_v2(logits, fields=["damage"], charset="v2")[0]
        self.assertEqual(dec.text, "05")
        self.assertFalse(dec.grammar_ok)
        self.assertTrue(dec.rejected)

    def test_streaming_width_bucket_and_logit_ema_rescue_with_instant_reset(self) -> None:
        from model.charset import CHARSET_V2

        cs = CHARSET_V2
        c1 = cs.index("1") + 1
        c6 = cs.index("6") + 1
        c5 = cs.index("5") + 1
        c9 = cs.index("9") + 1

        def _make_logits(digits: list[int], peak: float, noise: float = 0.0, t_len: int = 16) -> np.ndarray:
            arr = np.full((1, len(cs) + 1, 1, t_len), -3.0, dtype=np.float32)
            arr[0, 0, 0, :] = 2.0
            for k, d in enumerate(digits):
                pos = 2 + k * 3
                arr[0, 0, 0, pos] = -1.0
                arr[0, d, 0, pos] = peak
                if noise != 0.0:
                    arr[0, c9, 0, pos] = peak - noise
            return arr

        class _FakeRawInf:
            meta = {"calibrated_thresholds": {"min_conf": 0.85, "min_valid_prob": 0.60}}
            dynamic_width = True
            input_height = 32
            charset = cs

            def __init__(self) -> None:
                self.seen_widths: list[int] = []
                self.step = 0
                # 帧 0 清晰 165 帧 1 噪声边缘 165 单帧低于门限但跨帧融合救回 帧 2 真实字墨突变 195 立即重置无拖影
                self.raw_seq = [
                    (_make_logits([c1, c6, c5], peak=6.0), np.array([5.0], dtype=np.float32)),
                    (_make_logits([c1, c6, c5], peak=2.0, noise=0.9), np.array([1.2], dtype=np.float32)),
                    (_make_logits([c1, c9, c5], peak=5.5), np.array([4.5], dtype=np.float32)),
                ]

            def infer_crops_v2_raw(self, crops, *, width=None):
                self.seen_widths.append(int(width or 96))
                lg, vl = self.raw_seq[min(self.step, len(self.raw_seq) - 1)]
                self.step += 1
                return lg, vl, int(width or 96)

        inf = _FakeRawInf()
        pipe = StreamingHudPipeline(
            inf,
            hud_width=96,
            heartbeat_sec=2.0,
            auto_width_buckets=True,
            enable_logit_ema=True,
            ema_alpha=0.60,
        )
        crop_a = np.full((32, 48, 3), 45, dtype=np.uint8)
        cv2.putText(crop_a, "165", (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        crop_b = np.full((32, 48, 3), 45, dtype=np.uint8)
        cv2.putText(crop_b, "195", (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)

        # 帧 0 首次推理 48 像素裁片应落入六十四宽桶并产生临时读数 165
        pipe.process_crops(1.0, {"damage": crop_a})
        self.assertEqual(inf.seen_widths[-1], 64)
        # 帧 1 同图二次确认虽然单帧置信低于门限但跨帧对数融合后稳定确认 165
        pipe.process_crops(1.3, {"damage": crop_a})
        self.assertEqual(pipe.tracker.damage_committed, 165)
        # 帧 2 字墨真实突变为 195 必须立即清空旧缓存并发出临时读数 195
        _, evs = pipe.process_crops(1.6, {"damage": crop_b})
        self.assertIn("damage.provisional", [e.kind for e in evs])
        self.assertEqual(evs[0].payload["damage"], 195)


if __name__ == "__main__":
    unittest.main()
