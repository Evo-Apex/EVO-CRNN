"""严防局内泄漏的终局原子封存、离线复盘构建与面板路由契约测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import crnn_runtime as cr
import hud as hud_mod
import match_replay_buffer as mrb
import replay_analysis as ra
from in_match import STATE_ALIVE, STATE_DEAD, STATE_KNOCKED


class _StubInferencer:
    def __init__(self, script: dict[int, dict[str, str]]) -> None:
        self.script = script
        self.calls = 0

    def model_summary(self):
        return {"release_version": "stub-v2.1", "backend": "cv2", "input_mode": "1ch_bg_dist_zpad"}

    def infer_crops(self, crops_bgr, *, fields=None, width=96, **_kwargs):
        self.calls += 1
        out = []
        for idx, fname in enumerate(fields or []):
            text = self.script.get(idx, {}).get(fname or "", "")
            if text:
                out.append(cr.DecodedField(text=text, confidence=0.99, valid_prob=0.99, grammar_ok=True, grammar_delta=0.0, rejected=False))
            else:
                out.append(cr.DecodedField(text="", confidence=0.0, valid_prob=0.1, grammar_ok=False, grammar_delta=-5.0, rejected=True))
        return out


class TestPostMatchReplay(unittest.TestCase):
    def test_sealed_buffer_never_leaks_mid_match_and_seals_atomically(self):
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            hud = hud_mod.Hud(engine=None)
            stub = _StubInferencer({})
            buf = mrb.SealedMatchBuffer(out_root=out_root, inferencer=stub, heartbeat_sec=0.5)
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            frame[50:120, 1500:1880] = 200

            # 局内存活、倒地、先成盒观战队友、复活全过程绝对零落盘零推理
            buf.record_tick(100.0, frame, hud, state=STATE_ALIVE, spectating=False)
            buf.record_tick(101.0, frame, hud, state=STATE_KNOCKED, spectating=False)
            buf.record_tick(102.0, frame, hud, state=STATE_DEAD, spectating=True)
            buf.record_tick(105.0, frame, hud, state=STATE_ALIVE, spectating=False)

            self.assertEqual(stub.calls, 0)
            self.assertIsNone(ra.load_latest_replay(out_root))
            self.assertEqual(list(ra.replays_root(out_root).glob("*")), [])

            # 非终局理由强行调用 seal_and_publish 必须拒绝
            for bad_reason in ("alive", "knocked", "spectating", "alt_tab", ""):
                self.assertIsNone(buf.seal_and_publish(bad_reason, hud=hud))
            self.assertIsNone(ra.load_latest_replay(out_root))

            # 明确终局信号 summary 才原子发布 且正确切分复活前后的 segment_id
            published = buf.seal_and_publish(
                "summary",
                hud=hud,
                match_meta={"mode": "ranked", "map": "风暴点", "legend": "wraith"},
                weapon_holds=[{"weapon": "平行步枪", "start_s": 0.0, "end_s": 8.0}],
            )
            self.assertIsNotNone(published)
            assert published is not None
            path, payload = published
            self.assertTrue(path.is_file())
            self.assertTrue(payload["sealed"])
            self.assertEqual(payload["schema_version"], ra.SCHEMA_VERSION)
            self.assertFalse(buf.is_recording)

            # 确认成盒观战和复活触发了新 segment_id
            seg_ids = [s["segment_id"] for s in payload["segments"]]
            self.assertGreaterEqual(max(seg_ids), 2)
            ev_types = [e["type"] for e in payload["events"]]
            self.assertIn("knocked", ev_types)
            self.assertIn("dead", ev_types)
            self.assertIn("respawned", ev_types)

            # 切出后立刻可读 latest
            latest = ra.load_latest_replay(out_root)
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest["match"]["map"], "风暴点")

    def test_unsealed_or_part_file_never_loaded(self):
        with tempfile.TemporaryDirectory() as td:
            p_part = Path(td) / "demo.replay.json.part"
            p_part.write_text(json.dumps({"schema_version": 1, "sealed": True}), encoding="utf-8")
            self.assertIsNone(ra.load_replay_file(p_part))

            p_unsealed = Path(td) / "unsealed.replay.json"
            p_unsealed.write_text(json.dumps({"schema_version": 1, "sealed": False}), encoding="utf-8")
            self.assertIsNone(ra.load_replay_file(p_unsealed))

    def test_build_replay_payload_clock_filter_weapon_attribution_and_duo_synergy(self):
        raw_ticks = [
            {"t": 10.0, "segment_id": 0, "damage": 100, "kills": 0, "squads_left": 18, "ring_clock_sec": 120, "ring_closing": False},
            {"t": 11.0, "segment_id": 0, "damage": 100, "kills": 0, "squads_left": 18, "ring_clock_sec": 119, "ring_closing": False},
            {"t": 12.0, "segment_id": 0, "damage": 480, "kills": 1, "squads_left": 17, "ring_clock_sec": 999, "ring_closing": False},  # 坏时钟应被滤掉
            {"t": 13.0, "segment_id": 0, "damage": 480, "kills": 1, "squads_left": 17, "ring_clock_sec": 117, "ring_closing": False},
        ]
        payload = ra.build_replay_payload(
            raw_ticks=raw_ticks,
            segments=[{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 20.0}],
            weapon_holds=[{"weapon": "平行步枪", "start_s": 5.0, "end_s": 18.0}],
        )
        self.assertEqual(payload["samples"][0]["ring_clock"], "02:00")
        self.assertIsNone(payload["samples"][2]["ring_clock"])
        self.assertEqual(payload["samples"][3]["ring_clock"], "01:57")
        self.assertEqual(len(payload["fights"]), 1)
        self.assertEqual(payload["fights"][0]["primary_weapon"], "平行步枪")
        self.assertEqual(payload["summary"]["final_damage"], 480)

        # 双视角集火同步率
        syn = ra.compute_duo_synergy(payload, payload, offset_sec=0.0)
        self.assertEqual(syn["sync_ratio"], 1.0)
        self.assertEqual(len(syn["overlaps"]), 1)

    def test_ring_clock_filters_sub10s_scc_aliasing(self):
        # 模拟缩圈最后 10 秒 9.22/8.23/5.22 被误读为 9:22/8:23/5:22
        raw = [
            (358.0, 21, True),
            (359.0, 20, True),
            (360.0, 19, True),
            (370.0, 562, True),  # 9:22 -> >299 护栏一拦截
            (371.0, 503, True),  # 8:23 -> >299 护栏一拦截
            (374.0, 261, True),  # 4:21 -> 护栏二 -60s/s 拦截
            (375.0, 201, True),  # 3:21 -> 护栏二 -60s/s 拦截
            (376.0, 142, True),  # 2:22 -> 护栏二 -60s/s 拦截
        ]
        filtered = ra._filter_ring_clocks(raw)
        self.assertEqual(filtered[0][1], "0:21")
        self.assertEqual(filtered[1][1], "0:20")
        self.assertEqual(filtered[2][1], "0:19")
        for idx in range(3, 8):
            self.assertIsNone(filtered[idx][1])

    def test_minimap_vo_gray_bgr_bit_identical_and_segment_reset(self):
        import minimap_vo as mvo

        rng = np.random.default_rng(42)
        base = rng.integers(30, 180, size=(120, 120), dtype=np.uint8)
        f0 = base[12:108, 12:108]
        # 玩家向东移动 +3px 等价于地形向左移动 -3px
        f1 = base[12:108, 15:111]
        f2 = base[12:108, 18:114]
        gray_steps = mvo.estimate_trajectory_odometry([f0, f1, f2], [0.0, 0.5, 1.0], [0, 0, 1])
        bgr_frames = [np.stack([f, f, f], axis=2) for f in (f0, f1, f2)]
        bgr_steps = mvo.estimate_trajectory_odometry(bgr_frames, [0.0, 0.5, 1.0], [0, 0, 1])
        self.assertEqual(gray_steps, bgr_steps)
        self.assertEqual(gray_steps[1].state, "locked")
        self.assertIsNotNone(gray_steps[1].dx_px)
        self.assertAlmostEqual(gray_steps[1].dx_px, 3.0, delta=0.5)
        # 切换 segment_id=1 时自动重置累计位移
        self.assertEqual(gray_steps[2].cum_x_px, 0.0)
        self.assertEqual(gray_steps[2].method, "anchor")

    def test_discard_leaves_no_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            hud = hud_mod.Hud(engine=None)
            buf = mrb.SealedMatchBuffer(out_root=out_root)
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            buf.record_tick(1.0, frame, hud, state=STATE_ALIVE)
            self.assertTrue(buf.is_recording)
            buf.discard()
            self.assertFalse(buf.is_recording)
            self.assertIsNone(ra.load_latest_replay(out_root))


if __name__ == "__main__":
    unittest.main()
