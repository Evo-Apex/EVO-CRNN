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

    def test_minimap_vo_rotating_rigid_lk_bridges_compass_dropout(self):
        import cv2
        import minimap_vo as mvo

        rng = np.random.default_rng(123)
        world = np.full((240, 240), 75, dtype=np.uint8)
        for _ in range(90):
            x, y = int(rng.integers(20, 220)), int(rng.integers(20, 220))
            w, h = int(rng.integers(6, 18)), int(rng.integers(6, 18))
            val = int(rng.integers(120, 210))
            cv2.rectangle(world, (x, y), (x + w, y + h), val, -1)
        world = cv2.GaussianBlur(world, (3, 3), 0.8)
        cx, cy = 120.0, 120.0
        # 模拟旋转小地图：第 1 步移动并右转 +20°，第 2 步指南针丢帧 (None) 继续右转 +12°
        poses = [(0.0, 0.0, 0.0), (2.5, -1.5, 20.0), (5.0, -3.0, 32.0)]
        frames = []
        for dx, dy, hdg in poses:
            mat = cv2.getRotationMatrix2D((cx + dx, cy + dy), float(hdg), 1.0)
            mat[0, 2] += mvo.VO_CENTER - (cx + dx)
            mat[1, 2] += mvo.VO_CENTER - (cy + dy)
            patch = cv2.warpAffine(world, mat, (mvo.VO_SIZE, mvo.VO_SIZE), flags=cv2.INTER_LINEAR)
            frames.append(patch)

        steps = mvo.estimate_trajectory_odometry(
            frames,
            [0.0, 0.5, 1.0],
            [0, 0, 0],
            headings_deg=[0.0, 20.0, None],
            minimap_rotate=True,
        )
        self.assertEqual(steps[1].method, "lk_rigid")
        self.assertEqual(steps[2].method, "lk_rigid")
        self.assertNotEqual(steps[2].state, "lost")
        self.assertAlmostEqual(steps[2].cum_x_px, 5.0, delta=1.5)
        self.assertAlmostEqual(steps[2].cum_y_px, -3.0, delta=1.5)

    def test_discard_leaves_no_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            hud = hud_mod.Hud(engine=None)
            buf = mrb.SealedMatchBuffer(out_root=out_root)
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            buf.record_tick(1.0, frame, hud, state=STATE_ALIVE)
            self.assertTrue(buf.is_recording)
            self.assertGreaterEqual(buf.buffered_minimap_frames, 1)
            buf.discard()
            self.assertFalse(buf.is_recording)
            self.assertEqual(buf.buffered_minimap_frames, 0)
            self.assertIsNone(ra.load_latest_replay(out_root))

    def test_hotpath_minimap_vo_buffer_and_respawn_reset(self):
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            hud = hud_mod.Hud(engine=None)
            stub = _StubInferencer({})
            buf = mrb.SealedMatchBuffer(out_root=out_root, inferencer=stub, heartbeat_sec=0.5)

            rng = np.random.default_rng(7)
            tex = rng.integers(30, 190, size=(320, 320, 3), dtype=np.uint8)

            def make_frame(shift_x: int, *, with_minimap: bool = True) -> np.ndarray:
                f = np.full((1080, 1920, 3), 24, dtype=np.uint8)
                if with_minimap:
                    f[48:290, 49:293] = tex[20:262, 20 + shift_x : 264 + shift_x]
                    f[48, 49:293] = 240
                    f[289, 49:293] = 240
                    f[48:290, 292] = 240
                f[50:120, 1500:1880] = 180 + shift_x
                return f

            buf.record_tick(9.0, make_frame(0, with_minimap=False), hud, state=STATE_ALIVE)
            buf.record_tick(10.0, make_frame(0), hud, state=STATE_ALIVE)
            buf.record_tick(11.0, make_frame(8), hud, state=STATE_ALIVE)
            buf.record_tick(12.0, make_frame(16), hud, state=STATE_DEAD, spectating=True)
            buf.record_tick(14.0, make_frame(0), hud, state=STATE_ALIVE)
            buf.record_tick(15.0, make_frame(8), hud, state=STATE_ALIVE)

            self.assertGreaterEqual(buf.buffered_minimap_frames, 5)
            published = buf.seal_and_publish("summary", hud=hud)
            self.assertIsNotNone(published)
            assert published is not None
            _, payload = published
            self.assertTrue(payload["summary"]["has_trajectory"])
            self.assertEqual(payload["summary"]["trajectory_mode"], "vo_relative")
            # 无小地图边框的跳伞帧必须诚实标为 skydive 且不污染 VO 累计坐标
            self.assertEqual(payload["samples"][0]["minimap_state"], "skydive")
            self.assertNotIn("vo_cum_x_px", payload["samples"][0])
            # 确认复活后的 segment_id 累计里程计已从 0 重置
            seg_groups = {}
            for s in payload["samples"]:
                if s.get("vo_cum_x_px") is not None:
                    seg_groups.setdefault(s["segment_id"], []).append(s["vo_cum_x_px"])
            self.assertGreaterEqual(len(seg_groups), 2)
            for seg_id, xs in seg_groups.items():
                self.assertEqual(xs[0], 0.0, f"segment {seg_id} should reset vo_cum_x_px at start")

    @staticmethod
    def _make_synthetic_fullmap_frame(seed: int = 2026) -> np.ndarray:
        """构造贴近实机特征的 1080p M 键大地图帧（居中中暗地形纹理 + 底部纯黑按键栏与白字提示）。"""
        rng = np.random.default_rng(seed)
        fm = np.full((1080, 1920, 3), 6, dtype=np.uint8)
        map_h = int(round(1080 * 0.935))
        x0 = (1920 - map_h) // 2
        fm[0:map_h, x0 : x0 + map_h] = rng.integers(32, 118, size=(map_h, map_h, 3), dtype=np.uint8)
        # 底部纯黑按键条 + 约 6% 面积白色按键提示文字
        fm[map_h:, :] = 0
        fm[1040:1058, 300:620] = 225
        fm[1040:1058, 920:1140] = 225
        return fm

    def test_has_minimap_frame_and_fullmap_vs_tab_backpack(self):
        import cv2

        rng = np.random.default_rng(2026)

        # 1. 正常对局帧（含小地图白框）
        gameplay = np.full((1080, 1920, 3), 50, dtype=np.uint8)
        gameplay[48:290, 49:293] = rng.integers(30, 160, size=(242, 244, 3), dtype=np.uint8)
        gameplay[48, 49:293] = 240
        gameplay[289, 49:293] = 240
        gameplay[48:290, 292] = 240
        self.assertTrue(ra.has_minimap_frame(gameplay))
        self.assertFalse(ra.is_fullmap_open(gameplay))

        # 2. 纯黑过场帧
        black = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertFalse(ra.has_minimap_frame(black))
        self.assertFalse(ra.is_fullmap_open(black))

        # 3. M 键全屏大地图帧（无小地图 + 底部纯黑含白字按键栏 + 中央地图地形纹理）
        fullmap = self._make_synthetic_fullmap_frame(2026)
        self.assertFalse(ra.has_minimap_frame(fullmap))
        self.assertTrue(ra.is_fullmap_open(fullmap))

        # 4. Tab 背包帧（中央含高亮装备卡片/标签条 -> 必须拦截）
        tab_frame = fullmap.copy()
        tab_frame[180:360, 620:1300] = 245
        self.assertFalse(ra.is_fullmap_open(tab_frame))

        # 5. M 键 512x512 BGR 内存 JPEG Q88 编码校验
        jpg = ra.extract_fullmap_512_jpeg(fullmap)
        self.assertIsNotNone(jpg)
        assert jpg is not None
        decoded = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        assert decoded is not None
        self.assertEqual(decoded.shape, (512, 512, 3))

    def test_fullmap_hotpath_buffer_rate_limit_and_cap(self):
        fullmap = self._make_synthetic_fullmap_frame(11)

        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            hud = hud_mod.Hud(engine=None)
            buf = mrb.SealedMatchBuffer(out_root=out_root)
            # 1 秒间隔连发 6 帧：受 5s 限流仅应存下 t=0 和 t=5 两帧
            for sec in range(6):
                buf.record_tick(float(sec), fullmap, hud, state=STATE_ALIVE)
            self.assertEqual(buf.buffered_fullmap_frames, 2)
            # 按 6 秒间隔再送 20 帧：硬上限必须严格 <= MAX_FULLMAP_FRAMES=16（偶数抽稀保留后期 M 帧），且零落盘
            for k in range(1, 21):
                buf.record_tick(10.0 + k * 6.0, fullmap, hud, state=STATE_ALIVE)
            self.assertLessEqual(buf.buffered_fullmap_frames, ra.MAX_FULLMAP_FRAMES)
            self.assertGreaterEqual(buf.buffered_fullmap_frames, ra.MAX_FULLMAP_FRAMES // 2)
            self.assertGreater(buf._fullmap_frames[-1]["t"], 100.0)
            self.assertEqual(list(ra.replays_root(out_root).glob("*")), [])
            buf.discard()
            self.assertEqual(buf.buffered_fullmap_frames, 0)

    def test_map_calibration_and_pluggable_map_register_integration(self):
        import types
        import cv2

        self.assertEqual(ra.resolve_map_info({"match": {"map_code": "mp_rr_divided_moon_mu1"}}), ("broken_moon", "残月"))
        self.assertEqual(ra.resolve_map_info({"match": {"map_code": "mp_rr_district_mu1"}}), ("e_district", "电力区域"))

        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td)
            maps_dir = out_root / "maps"
            maps_dir.mkdir(parents=True, exist_ok=True)
            atlas = np.full((256, 256, 3), 80, dtype=np.uint8)
            cv2.imwrite(str(maps_dir / "worlds_edge.png"), atlas)
            calib = {
                "schema_version": 1,
                "maps": {
                    "worlds_edge": {
                        "map_code": "mp_rr_desertlands_mu5",
                        "map_name": "World's Edge",
                        "image_size": [256, 256],
                        "minimap_m_per_px96": 6.2,
                    }
                },
            }
            (maps_dir / "map_calibration.json").write_text(json.dumps(calib), encoding="utf-8")
            loaded_calib = ra.load_map_calibration("worlds_edge", base_dir=out_root)
            self.assertIsNotNone(loaded_calib)
            assert loaded_calib is not None
            self.assertEqual(loaded_calib["map_code"], "mp_rr_desertlands_mu5")

            # 注入符合 4 个约定签名的 stub map_register，验证热插拔联动与 safe_zone=None 诚实保留
            calls = {"extract": 0, "mosaic": 0, "fuse": 0}
            stub_mod = types.ModuleType("map_register")

            def _extract_fullmap_anchor(fullmap_512, t_sec, segment_id, map_atlas_bgr, map_calib):
                calls["extract"] += 1
                return {
                    "t": t_sec,
                    "segment_id": segment_id,
                    "player_xy": [0.42, 0.58],
                    "teammates_xy": [[0.45, 0.55]],
                    "safe_zone": None,  # 未观测到毒圈边缘时诚实输出 None
                    "zoomed": False,
                    "conf": 0.96,
                }

            def _register_vo_mosaic_to_map(frames_96, vo_steps, map_atlas_bgr, map_calib, *, max_anchors=6):
                calls["mosaic"] += 1
                return [{"t": vo_steps[-1].t, "segment_id": vo_steps[-1].segment_id, "player_xy": [0.44, 0.56], "safe_zone": None}]

            def _fuse_vo_and_anchors(vo_steps, anchors, map_calib, *, skydive_mask=None):
                calls["fuse"] += 1
                out = []
                for idx, st in enumerate(vo_steps):
                    is_sky = bool(skydive_mask[idx]) if skydive_mask is not None else False
                    out.append(
                        {
                            "t": st.t,
                            "segment_id": st.segment_id,
                            "minimap_xy": [0.40 + idx * 0.01, 0.55],
                            "minimap_conf": 0.92 if not is_sky else 0.5,
                            "minimap_state": "skydive" if is_sky else "locked",
                        }
                    )
                return out

            stub_mod.extract_fullmap_anchor = _extract_fullmap_anchor
            stub_mod.register_vo_mosaic_to_map = _register_vo_mosaic_to_map
            stub_mod.fuse_vo_and_anchors = _fuse_vo_and_anchors

            rng = np.random.default_rng(99)
            tex = rng.integers(30, 190, size=(320, 320, 3), dtype=np.uint8)
            gameplay = np.full((1080, 1920, 3), 24, dtype=np.uint8)
            gameplay[48:290, 49:293] = tex[20:262, 20:264]
            gameplay[48, 49:293] = 240
            gameplay[289, 49:293] = 240
            gameplay[48:290, 292] = 240
            gameplay[50:120, 1500:1880] = 200

            skydive_f = np.full((1080, 1920, 3), 30, dtype=np.uint8)
            skydive_f[50:120, 1500:1880] = 170

            fullmap = self._make_synthetic_fullmap_frame(99)

            ra.set_map_register_module(stub_mod)
            try:
                hud = hud_mod.Hud(engine=None)
                buf = mrb.SealedMatchBuffer(out_root=out_root, inferencer=_StubInferencer({}), heartbeat_sec=0.5)
                buf.record_tick(1.0, skydive_f, hud, state=STATE_ALIVE)
                buf.record_tick(2.0, gameplay, hud, state=STATE_ALIVE)
                buf.record_tick(3.0, fullmap, hud, state=STATE_ALIVE)
                buf.record_tick(4.0, gameplay, hud, state=STATE_ALIVE)

                self.assertEqual(buf.buffered_fullmap_frames, 1)
                published = buf.seal_and_publish(
                    "summary",
                    hud=hud,
                    match_meta={"map_code": "mp_rr_desertlands_mu5"},
                )
                self.assertIsNotNone(published)
                assert published is not None
                _, payload = published
                self.assertEqual(calls, {"extract": 1, "mosaic": 1, "fuse": 1})
                self.assertEqual(payload["map_slug"], "worlds_edge")
                self.assertEqual(payload["summary"]["trajectory_mode"], "world_xy")
                self.assertEqual(len(payload["fullmap_anchors"]), 1)
                self.assertIsNone(payload["fullmap_anchors"][0]["safe_zone"])
                self.assertEqual(payload["fullmap_anchors"][0]["teammates_xy"], [[0.45, 0.55]])
                self.assertEqual(payload["samples"][0]["minimap_state"], "skydive")
                self.assertEqual(payload["samples"][1]["minimap_state"], "locked")
                self.assertEqual(payload["samples"][1]["minimap_xy"], [0.41, 0.55])
            finally:
                ra.set_map_register_module(False)

    def test_offline_video_dual_path_map_scan(self):
        import cv2

        rng = np.random.default_rng(77)
        tex = rng.integers(30, 190, size=(320, 320, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            vid = Path(td) / "synthetic.avi"
            writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 1.0, (1920, 1080))
            if not writer.isOpened():
                self.skipTest("OpenCV VideoWriter MJPG unavailable")
            try:
                # 第 0 帧跳伞(无小地图)，第 1-2 帧带小地图平移，第 3 帧按 M 开大地图
                sky = np.full((1080, 1920, 3), 24, dtype=np.uint8)
                writer.write(sky)
                for shift in (0, 8):
                    gp = np.full((1080, 1920, 3), 24, dtype=np.uint8)
                    gp[48:290, 49:293] = tex[20:262, 20 + shift : 264 + shift]
                    gp[48, 49:293] = 240
                    gp[289, 49:293] = 240
                    gp[48:290, 292] = 240
                    writer.write(gp)
                fm = self._make_synthetic_fullmap_frame(77)
                writer.write(fm)
            finally:
                writer.release()

            payload = ra.analyze_video_to_replay(
                vid,
                inferencer=_StubInferencer({}),
                fps=1.0,
                with_map_track=True,
                map_fps=1.0,
                map_slug="worlds_edge",
                base_dir=Path(td),
                write_sidecar=False,
            )
            self.assertTrue(payload["sealed"])
            self.assertEqual(payload["map_slug"], "worlds_edge")
            self.assertEqual(payload["game_priors"]["fullmap_frames_buffered"], 1)
            self.assertTrue(payload["summary"]["has_trajectory"])
            self.assertEqual(payload["summary"]["trajectory_mode"], "vo_relative")
            states = [s.get("minimap_state") for s in payload["samples"]]
            self.assertIn("skydive", states)
            self.assertIn("locked", states)

    def test_audio_spectral_events_prototype_and_silence_honesty(self):
        import replay_audio_events as rae

        sr = rae.AUDIO_SAMPLE_RATE
        # 1. 纯静音诚实返回空列表
        silent = np.zeros(sr * 3, dtype=np.float32)
        self.assertEqual(rae.detect_audio_events_from_pcm(silent, sample_rate=sr), [])

        # 2. 合成三类典型声学事件：破甲(1.0s)、拉电(3.5s, 2.0s)、缩圈警报(8.0s, 1.8s)
        total_sec = 11.0
        t = np.arange(int(sr * total_sec), dtype=np.float32) / float(sr)
        sig = np.zeros_like(t)

        # 破甲：高频瞬态晶体尖峰 (3.8 kHz + 5.1 kHz, 0.14s)
        m_crack = (t >= 1.0) & (t < 1.14)
        env_c = np.exp(-18.0 * (t[m_crack] - 1.0))
        sig[m_crack] += 0.45 * env_c * (np.sin(2 * np.pi * 3800.0 * t[m_crack]) + 0.7 * np.sin(2 * np.pi * 5100.0 * t[m_crack]))

        # 拉电：中高频持续窄带充能嗡鸣 (1.65 kHz, 2.0s)
        m_heal = (t >= 3.5) & (t < 5.5)
        sig[m_heal] += 0.25 * np.sin(2 * np.pi * 1650.0 * t[m_heal])

        # 缩圈警报：中低频谐波警报 (540 Hz + 810 Hz, 1.8s)
        m_ring = (t >= 8.0) & (t < 9.8)
        sig[m_ring] += 0.25 * (np.sin(2 * np.pi * 540.0 * t[m_ring]) + 0.4 * np.sin(2 * np.pi * 810.0 * t[m_ring]))

        evs = rae.detect_audio_events_from_pcm(sig, sample_rate=sr)
        by_type = {e["type"]: e for e in evs}
        self.assertIn("shield_crack", by_type)
        self.assertIn("shield_heal", by_type)
        self.assertIn("ring_alert", by_type)
        self.assertAlmostEqual(by_type["shield_crack"]["t"], 1.0, delta=0.15)
        self.assertAlmostEqual(by_type["shield_heal"]["t"], 3.5, delta=0.2)
        self.assertAlmostEqual(by_type["ring_alert"]["t"], 8.0, delta=0.2)
        self.assertEqual(by_type["shield_crack"]["label"], "破甲")

        # 3. 流式 s16le 分块喂入与整段结果一致，且支持可选 .npy 模板目录
        pcm_bytes = (np.clip(sig, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        with tempfile.TemporaryDirectory() as td:
            tpl_dir = Path(td) / "audio_templates"
            tpl_dir.mkdir(parents=True, exist_ok=True)
            tpl_vec = np.zeros(rae.STFT_NFFT // 2 + 1, dtype=np.float32)
            tpl_vec[120:165] = 1.0
            np.save(tpl_dir / "shield_crack.npy", tpl_vec)

            scanner = rae.SpectralEventScanner(sample_rate=sr, templates=rae.load_audio_templates(Path(td)))
            for pos in range(0, len(pcm_bytes), 4096):
                scanner.feed_pcm_bytes(pcm_bytes[pos : pos + 4096])
            streamed = scanner.finish()
            s_map = {e["type"]: e for e in streamed}
            self.assertEqual(set(s_map.keys()), {"shield_crack", "shield_heal", "ring_alert"})
            self.assertEqual(s_map["shield_crack"]["source"], "spectral_template")

        # 4. 缺失录像或无 ffmpeg 诚实返回空列表
        self.assertEqual(rae.detect_audio_events_from_video(Path("Z:/nonexistent_demo.mp4"), ffmpeg=""), [])

    def test_real_map_register_module_and_calibration_e2e(self):
        import cv2
        import map_register as mr

        # 1. 验证随仓同步的官方 6 图统一标定表（含诸王峡谷、完整世界坐标与精准圈半径）
        calib_all = ra.load_map_calibration()
        self.assertIsNotNone(calib_all)
        assert calib_all is not None
        self.assertEqual(
            set((calib_all.get("maps") or {}).keys()),
            {"worlds_edge", "olympus", "storm_point", "broken_moon", "e_district", "kings_canyon"},
        )
        self.assertIsNotNone(calib_all["maps"]["broken_moon"]["world_x_min"])
        self.assertIsNotNone(calib_all["maps"]["kings_canyon"]["world_x_min"])
        self.assertEqual(calib_all["maps"]["worlds_edge"]["units_per_px4k"], 22.0)
        self.assertEqual(ra.resolve_map_info({"match": {"map_code": "mp_rr_canyonlands_hu_avt"}}), ("kings_canyon", "诸王峡谷"))
        self.assertEqual(ra.resolve_map_info({"match": {"map_code": "mp_rr_district_mu1_night"}}), ("e_district__night", "电力区域"))
        # 变体 slug 可正常回查母图官方标定
        night_calib = ra.load_map_calibration("e_district__night")
        self.assertIsNotNone(night_calib)
        assert night_calib is not None
        self.assertEqual(night_calib["map_slug"], "e_district")

        # 1.5 验证 6 模板圈号识别器能无误识别 1..6 并拒识缩圈/纯黑帧
        tpl_pack = np.load(ra.RING_PHASE_TEMPLATES_PATH, allow_pickle=False)
        for rnd_idx, tpl in zip(tpl_pack["rounds"], tpl_pack["templates_u8"]):
            badge = np.full((32, 32), 25, dtype=np.uint8)
            yy, xx = np.ogrid[:32, :32]
            rr = np.hypot(xx - 16.0, yy - 16.0)
            badge[(rr >= 9.4) & (rr <= 11.8)] = 235
            badge[10:23, 11:22] = tpl
            got_rnd, got_sc = ra.read_ring_phase_badge_crop(badge)
            self.assertEqual(got_rnd, int(rnd_idx), f"ring badge {rnd_idx} score={got_sc}")
        self.assertEqual(ra.read_ring_phase_badge(np.zeros((1080, 1920, 3), dtype=np.uint8), ring_closing=True), (None, 0.0))
        # 1.6 验证 resolve_bars 在 4:3 与全黑加载帧（find_bars 返回 '?'）下绝不报错
        asp_r, bars_r = mr.resolve_bars(np.zeros((720, 1280, 3), dtype=np.uint8), aspect="4:3", bars="auto")
        self.assertAlmostEqual(asp_r, 4.0 / 3.0, places=4)
        self.assertIsNone(bars_r)

        # 2. 用真实 code/map_register.py 对结构化底图做 M 帧缩放配准 + 玩家箭头 + 双向平滑闭环测试
        rng = np.random.default_rng(20261230)
        atlas = np.full((1024, 1024, 3), 55, dtype=np.uint8)
        for _ in range(260):
            x, y = int(rng.integers(20, 980)), int(rng.integers(20, 980))
            w, h = int(rng.integers(14, 72)), int(rng.integers(14, 72))
            col = [int(rng.integers(25, 130)) for _ in range(3)]
            cv2.rectangle(atlas, (x, y), (x + w, y + h), col, -1)
        atlas = cv2.GaussianBlur(atlas, (3, 3), 0.7)

        # 裁出 2x 滚轮放大视口 [0.25..0.75, 0.25..0.75] 并在归一化 (0.45, 0.55) 处画黄绿玩家箭头
        view = cv2.resize(atlas[256:768, 256:768].copy(), (512, 512), interpolation=cv2.INTER_LINEAR)
        px_in_view = int(round((0.45 - 0.25) / 0.50 * 512))
        py_in_view = int(round((0.55 - 0.25) / 0.50 * 512))
        cv2.circle(view, (px_in_view, py_in_view), 5, (30, 235, 220), -1)  # BGR 黄绿色箭头色块

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            maps_dir = root / "maps"
            maps_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(maps_dir / "worlds_edge.png"), atlas)
            ok, jpg = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            self.assertTrue(ok)

            import minimap_vo as mvo
            vo_steps = [
                mvo.VoStep(t=0.0, segment_id=0, dx_px=None, dy_px=None, cum_x_px=0.0, cum_y_px=0.0, method="anchor", state="locked", confidence=1.0, inliers=0, psr=0.0, dt=0.0),
                mvo.VoStep(t=10.0, segment_id=0, dx_px=2.0, dy_px=0.0, cum_x_px=2.0, cum_y_px=0.0, method="lk_ransac", state="locked", confidence=0.95, inliers=30, psr=20.0, dt=10.0),
            ]
            fused_pts, reg_anchors = ra.register_sealed_trajectory(
                frames_96=[],
                vo_steps=vo_steps,
                fullmap_frames=[{"t": 0.0, "segment_id": 0, "jpeg": jpg.tobytes()}],
                skydive_mask=[False, False],
                map_slug="worlds_edge",
                base_dir=root,
            )
            self.assertEqual(len(reg_anchors), 1)
            self.assertTrue(reg_anchors[0]["zoomed"])
            self.assertIsNotNone(reg_anchors[0]["player_xy"])
            self.assertAlmostEqual(reg_anchors[0]["player_xy"][0], 0.45, delta=0.015)
            self.assertAlmostEqual(reg_anchors[0]["player_xy"][1], 0.55, delta=0.015)
            self.assertIsNone(reg_anchors[0]["safe_zone"])  # 未画安全区时必须诚实返回 None
            self.assertEqual(len(fused_pts), 2)
            self.assertEqual(fused_pts[0]["minimap_state"], "locked")
            self.assertAlmostEqual(fused_pts[0]["minimap_xy"][0], 0.45, delta=0.015)
            self.assertIsNotNone(mr.MapAtlasPyramid)

    def test_p0_seed_anchors_rotate_inheritance_nearby_minimap_and_width128(self):
        import types
        import cv2
        import minimap_vo as mvo

        captured: dict[str, object] = {"extract_calls": [], "mosaic_calls": [], "infer_widths": []}

        class _WidthSpyInferencer(_StubInferencer):
            def infer_crops(self, crops_bgr, *, fields=None, width=96, **kwargs):
                captured["infer_widths"].append(width)
                return super().infer_crops(crops_bgr, fields=fields, width=width, **kwargs)

        stub_mod = types.ModuleType("map_register")

        def _extract(fullmap_512, t_sec, segment_id, atlas, calib, *, nearby_minimap_96=None, nearby_heading_deg=None, minimap_rotate=False):
            captured["extract_calls"].append(
                {
                    "t": t_sec,
                    "has_nearby": nearby_minimap_96 is not None,
                    "nearby_hdg": nearby_heading_deg,
                    "rotate": minimap_rotate,
                }
            )
            return {"t": t_sec, "segment_id": segment_id, "player_xy": [0.3, 0.4], "safe_zone": None}

        def _mosaic(frames_96, vo_steps, atlas, calib, *, headings_deg=None, minimap_rotate=None, seed_anchors=None, max_anchors=16):
            captured["mosaic_calls"].append(
                {
                    "rotate": minimap_rotate,
                    "seed_count": len(seed_anchors or ()),
                }
            )
            return [{"t": vo_steps[-1].t, "segment_id": 0, "xy": [0.6, 0.7], "conf": 0.9, "source": "minimap_global"}]

        def _fuse(vo_steps, anchors, calib, *, skydive_mask=None):
            return [{"t": s.t, "segment_id": s.segment_id, "minimap_xy": [0.5, 0.5], "minimap_conf": 0.9, "minimap_state": "locked"} for s in vo_steps]

        stub_mod.extract_fullmap_anchor = _extract
        stub_mod.register_vo_mosaic_to_map = _mosaic
        stub_mod.fuse_vo_and_anchors = _fuse

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            maps_dir = root / "maps"
            maps_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(maps_dir / "worlds_edge.png"), np.full((128, 128, 3), 60, dtype=np.uint8))

            vo_steps = [
                mvo.VoStep(t=0.0, segment_id=0, dx_px=0.0, dy_px=0.0, cum_x_px=0.0, cum_y_px=0.0, method="anchor", state="locked", confidence=1.0, inliers=0, psr=0.0, dt=0.0, heading_deg=45.0, minimap_rotate=True),
                mvo.VoStep(t=60.0, segment_id=0, dx_px=1.0, dy_px=0.0, cum_x_px=1.0, cum_y_px=0.0, method="lk_rigid", state="locked", confidence=0.95, inliers=20, psr=0.0, dt=60.0, heading_deg=90.0, minimap_rotate=True),
            ]
            frames_96 = [np.full((96, 96, 3), 80, dtype=np.uint8), np.full((96, 96), 80, dtype=np.uint8)]
            ok, jpg = cv2.imencode(".jpg", np.full((512, 512, 3), 50, dtype=np.uint8))
            self.assertTrue(ok)
            fm_frames = [
                {"t": 2.0, "segment_id": 0, "jpeg": jpg.tobytes()},
                {"t": 10.0, "segment_id": 0, "jpeg": jpg.tobytes()},
            ]

            ra.set_map_register_module(stub_mod)
            try:
                ra.register_sealed_trajectory(
                    frames_96=frames_96,
                    vo_steps=vo_steps,
                    fullmap_frames=fm_frames,
                    skydive_mask=[False, False],
                    minimap_rotate=None,
                    map_slug="worlds_edge",
                    base_dir=root,
                )
            finally:
                ra.set_map_register_module(False)

            # 1. 开局 2 个 M 锚点时仍必须运行小地图配准，且作为 seed_anchors 透传
            self.assertEqual(len(captured["mosaic_calls"]), 1)
            self.assertEqual(captured["mosaic_calls"][0]["seed_count"], 2)
            # 2. minimap_rotate=None 未被强转 False，正确继承 vo_steps[0].minimap_rotate=True
            self.assertIs(captured["mosaic_calls"][0]["rotate"], True)
            self.assertTrue(captured["extract_calls"][0]["rotate"])
            # 3. t=2s 命中 ±6s 邻近小地图 (t=0s)，t=10s 超出 ±6s 为 False
            self.assertTrue(captured["extract_calls"][0]["has_nearby"])
            self.assertEqual(captured["extract_calls"][0]["nearby_hdg"], 45.0)
            self.assertFalse(captured["extract_calls"][1]["has_nearby"])

            # 4. 验证终局批量推理使用 width=128、每 8s 保留 BGR 关键帧及异步双缓冲不串局
            hud = hud_mod.Hud(engine=None)
            spy = _WidthSpyInferencer({})
            buf = mrb.SealedMatchBuffer(out_root=root, inferencer=spy, heartbeat_sec=0.5)
            rng = np.random.default_rng(314)
            tex = rng.integers(30, 190, size=(320, 320, 3), dtype=np.uint8)
            gp = np.full((1080, 1920, 3), 24, dtype=np.uint8)
            gp[48:290, 49:293] = tex[20:262, 20:264]
            gp[48, 49:293] = 240
            gp[289, 49:293] = 240
            gp[48:290, 292] = 240
            gp[50:120, 1500:1880] = 200

            buf.record_tick(0.0, gp, hud, state=STATE_ALIVE)
            buf.record_tick(2.0, gp, hud, state=STATE_ALIVE)
            buf.record_tick(9.0, gp, hud, state=STATE_ALIVE)
            # t=0s 和 t=9s 应为 BGR (3D)，t=2s 为灰度 (2D)
            dims = [mf["frame_96"].ndim for mf in buf._minimap_frames]
            self.assertEqual(dims, [3, 2, 3])

            done_flag = []
            queued = buf.seal_and_publish_async(
                "summary",
                hud=hud,
                match_meta={"map": "风暴点"},
                on_done=lambda p, _pl: done_flag.append(p),
            )
            self.assertTrue(queued)
            self.assertFalse(buf.is_recording)
            # 切槽后立刻开下一局录制，绝不与上一局串局
            buf.record_tick(100.0, gp, hud, state=STATE_ALIVE)
            self.assertTrue(buf.is_recording)
            buf.wait_pending(5.0)
            self.assertEqual(len(done_flag), 1)
            self.assertTrue(all(w == ra.CRNN_INFER_WIDTH for w in captured["infer_widths"]))
            buf.discard()

    def test_p1_audio_game_track_selection_and_crack_damage_cross_check(self):
        import replay_audio_events as rae

        with tempfile.TemporaryDirectory() as td:
            vid = Path(td) / "match.mp4"
            vid.write_bytes(b"")
            sidecar = vid.with_suffix(".json")
            sidecar.write_text(json.dumps({"audio": {"tracks": ["mix", "game", "mic"]}}), encoding="utf-8")
            self.assertEqual(rae.resolve_game_audio_stream(vid), "0:a:1")
            sidecar.write_text(json.dumps({"audio": {"tracks": ["mix", "mic"]}}), encoding="utf-8")
            self.assertEqual(rae.resolve_game_audio_stream(vid), "0:a:0")

        # 破甲与缩圈警报音画交叉校验
        raw_ticks = [
            {"t": 10.0, "segment_id": 0, "damage": 100, "ring_clock_sec": 30, "ring_closing": False},
            {"t": 11.0, "segment_id": 0, "damage": 210, "ring_clock_sec": 29, "ring_closing": False},
            {"t": 40.0, "segment_id": 0, "damage": 210, "ring_clock_sec": 120, "ring_closing": True},
            {"t": 41.0, "segment_id": 0, "damage": 210, "ring_clock_sec": 119, "ring_closing": True},
            {"t": 90.0, "segment_id": 0, "damage": 210, "ring_clock_sec": 70, "ring_closing": True},
        ]
        audio_events = [
            {"t": 10.5, "type": "shield_crack", "label": "破甲", "confidence": 0.9},
            {"t": 40.0, "type": "shield_crack", "label": "破甲", "confidence": 0.85},
            {"t": 42.0, "type": "shield_heal", "label": "拉电", "confidence": 0.8},
            {"t": 45.0, "type": "ring_alert", "label": "缩圈警报", "confidence": 0.8},
            {"t": 90.0, "type": "ring_alert", "label": "缩圈警报", "confidence": 0.8},  # 远离缩圈切换窗 -> 剔除
        ]
        payload = ra.build_replay_payload(
            raw_ticks=raw_ticks,
            segments=[{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 100.0}],
            audio_events=audio_events,
        )
        kept = [(e["type"], e["t"]) for e in payload["audio_events"]]
        self.assertEqual(kept, [("shield_crack", 10.5), ("shield_heal", 42.0), ("ring_alert", 45.0)])
        self.assertEqual(payload["audio_events"][0].get("kind"), "enemy_shield_crack")
        self.assertTrue(payload["audio_events"][0].get("verified"))
        self.assertTrue(payload["audio_events"][2].get("verified"))

    def test_normalize_and_fixture_security_guards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample_fixture = {
                "schema_version": 1,
                "sealed": True,
                "ended_at": "2026-12-30T10:00:00",
                "model_meta": {"release_version": "liveapi-test", "map_name": "Storm Point"},
                "segments": [
                    {"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 100.0},
                    {"segment_id": 1, "state": "alive", "t_start": 120.0, "t_end": 200.0},
                ],
                "samples": [
                    {"t": 0.0, "segment_id": 0, "damage": 0, "kills": 0, "assists": 0, "minimap_xy": [0.2, 0.3], "minimap_state": "locked"},
                    {"t": 199.0, "segment_id": 1, "damage": 1250, "kills": 4, "assists": 2, "minimap_xy": [0.6, 0.5], "minimap_state": "locked"},
                ],
                "fights": [{"fight_id": 1, "segment_id": 0, "t_start": 50.0, "t_last": 55.0, "total_damage": 320, "peak_dps_3s": 90.0}],
                "fullmap_anchors": [{"t": 0.0, "segment_id": 0, "player_xy": [0.2, 0.3], "safe_zone": {"cx": 0.5, "cy": 0.5, "r": 0.3}}],
                "events": [{"t": 54.0, "type": "kill", "segment_id": 0, "xy": [0.25, 0.35]}],
            }
            (root / "demo.replay.json").write_text(json.dumps(sample_fixture), encoding="utf-8")
            (root / "unsealed.replay.json").write_text(json.dumps({**sample_fixture, "sealed": False}), encoding="utf-8")

            import os
            prev = os.environ.get("EVO_REPLAY_FIXTURES_DIR")
            os.environ["EVO_REPLAY_FIXTURES_DIR"] = str(root)
            try:
                listed = ra.list_dev_fixtures()
                self.assertEqual([x["name"] for x in listed], ["demo.replay.json"])
                self.assertEqual(listed[0]["map_label"], "风暴点")
                self.assertEqual(listed[0]["final_damage"], 1250)
                self.assertEqual(listed[0]["segments_count"], 2)

                loaded = ra.load_dev_fixture("demo.replay.json")
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded["map_slug"], "storm_point")
                self.assertEqual(loaded["duration"], 200.0)
                self.assertTrue(loaded["summary"]["has_trajectory"])
                self.assertEqual(loaded["summary"]["trajectory_mode"], "world_xy")

                # 路径穿越与未封存拦截
                self.assertIsNone(ra.load_dev_fixture("../demo.replay.json"))
                self.assertIsNone(ra.load_dev_fixture("unsealed.replay.json"))
                self.assertIsNone(ra.find_map_backdrop("../evil", root))
            finally:
                if prev is None:
                    os.environ.pop("EVO_REPLAY_FIXTURES_DIR", None)
                else:
                    os.environ["EVO_REPLAY_FIXTURES_DIR"] = prev

    def test_optional_env_liveapi_fixtures_contract(self):
        import os

        if not os.environ.get("EVO_REPLAY_FIXTURES_DIR"):
            self.skipTest("EVO_REPLAY_FIXTURES_DIR not set")
        listed = ra.list_dev_fixtures()
        self.assertGreaterEqual(len(listed), 1)
        for item in listed:
            data = ra.load_dev_fixture(item["name"])
            self.assertIsNotNone(data, item["name"])
            assert data is not None
            self.assertTrue(data["sealed"])
            self.assertTrue(data["summary"]["has_trajectory"])
            self.assertGreater(data["duration"], 0)
            self.assertTrue(data.get("map_slug"))
            self.assertTrue(data.get("map_label"))
            if "respawn" in item["name"]:
                self.assertGreaterEqual(len(data["segments"]), 2)

    def test_p1_micro_hud_diagnosis_and_zero_db_by_match_index(self):
        import inmatch_micro_hud as mh
        import map_register as mr

        # 1) 平稳帧差辅助函数（静止帧通过，大幅变动帧拒识）
        g0 = np.full((96, 96), 80, dtype=np.uint8)
        g1 = np.full((96, 96), 82, dtype=np.uint8)
        g2 = np.full((96, 96), 160, dtype=np.uint8)
        self.assertTrue(ra.is_minimap_steady(g0, g1))
        self.assertFalse(ra.is_minimap_steady(g0, g2))

        # 2) M7-2/M7-4 血甲换血与 3 秒客观死因速诊标签（零假数据）
        vticks = [
            mh.SquadVitalsTick(t=10.0, segment_id=0, self_hp=100, self_shield=25, shield_tier=1, valid=True),
            mh.SquadVitalsTick(t=11.0, segment_id=0, self_hp=100, self_shield=25, shield_tier=1, valid=True),
            mh.SquadVitalsTick(t=12.0, segment_id=0, self_hp=40, self_shield=0, shield_tier=0, valid=True),
            mh.SquadVitalsTick(t=13.0, segment_id=0, self_hp=10, self_shield=0, shield_tier=0, valid=True),
            mh.SquadVitalsTick(t=14.0, segment_id=0, self_hp=0, self_shield=0, shield_tier=0, valid=True),
        ]
        fights = [{"fight_id": 1, "t_start": 10.5, "t_last": 14.0, "total_damage": 35}]
        fused_objs = [
            mr.MapTrackPoint(t=13.5, segment_id=0, minimap_xy=(0.80, 0.80), minimap_conf=0.9, minimap_state="locked", safe_zone={"cx": 0.45, "cy": 0.45, "r": 0.15}),
        ]
        micro = ra.synthesize_micro_hud_analytics(
            vitals_ticks=vticks,
            fights=fights,
            fused_objs=fused_objs,
            map_calib=ra.load_map_calibration("worlds_edge"),
            events=[{"t": 14.0, "type": "dead"}],
        )
        self.assertIsNotNone(micro["vitals_summary"])
        self.assertEqual(micro["vitals_summary"]["valid_count"], 5)
        kinds = {d["kind"] for d in micro["death_diagnosis"]}
        self.assertIn("final_trade", kinds)
        self.assertIn("low_entry_shield", kinds)
        self.assertIn("outside_safe_zone", kinds)
        for d in micro["death_diagnosis"]:
            self.assertIsInstance(d.get("t"), float)

        # 3) 零 evo.db 改动：by_match/<match_id>.json 原子索引、读回与批量检查
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            buf = mrb.SealedMatchBuffer(out_root=root, inferencer=_StubInferencer({}))
            hud = hud_mod.Hud(engine=None)
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            buf.record_tick(100.0, frame, hud, state=STATE_ALIVE)
            # 先于封存调用 link_last_sealed_to_match 也应安全记录 pending 并在封存后自动落盘
            self.assertIsNone(buf.link_last_sealed_to_match(42))
            res = buf.seal_and_publish("summary", hud=hud, match_meta={"map": "世界尽头"})
            self.assertIsNotNone(res)
            assert res is not None
            out_path, _ = res
            self.assertTrue((root / "replays" / "by_match" / "42.json").is_file())
            loaded = ra.load_replay_by_match_id(42, base_dir=root)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertTrue(loaded["sealed"])
            self.assertEqual(loaded["map_slug"], "worlds_edge")
            self.assertEqual(ra.match_replay_links([42, 99, {"match_id": 42}], base_dir=root), {42: True})
            # 封存后再关联另一条 match_id 直接写盘
            self.assertIsNotNone(buf.link_last_sealed_to_match(43))
            self.assertTrue((root / "replays" / "by_match" / "43.json").is_file())
            self.assertIsNone(ra.load_replay_by_match_id(0, base_dir=root))
            self.assertIsNone(ra.load_replay_by_match_id(-5, base_dir=root))

    def test_apex_metrics_summary_and_ui_copy_de_jargon(self):
        # 验证 Apex 实战指标汇总与无 DPS 黑话的 combat_tags
        raw_ticks = [
            {"t": 10.0, "segment_id": 0, "damage": 0, "kills": 0, "assists": 0},
            {"t": 11.5, "segment_id": 0, "damage": 220, "kills": 1, "assists": 0},
            {"t": 12.0, "segment_id": 0, "damage": 220, "kills": 1, "assists": 0},
            {"t": 40.0, "segment_id": 0, "damage": 220, "kills": 1, "assists": 0},
            {"t": 41.5, "segment_id": 0, "damage": 300, "kills": 1, "assists": 1},
            {"t": 42.0, "segment_id": 0, "damage": 300, "kills": 1, "assists": 1},
        ]
        payload = ra.build_replay_payload(
            raw_ticks=raw_ticks,
            segments=[{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 60.0}],
            events=[{"t": 11.8, "kind": "knock"}, {"t": 12.0, "kind": "kill"}],
            audio_events=[{"t": 11.5, "type": "shield_crack", "label": "破甲"}],
        )
        # 注入血甲换血数据再规范化
        payload["fights"][0]["damage_taken"] = 110
        payload["fights"][1]["damage_taken"] = 90
        payload["vitals_summary"] = {"self_shield_breaks": [11.9, 41.5], "valid_count": 20}
        norm = ra.normalize_replay_payload(payload)
        s = norm["summary"]
        self.assertEqual(s["avg_fight_damage"], 150)
        self.assertEqual(s["total_damage_taken"], 200)
        self.assertEqual(s["overall_trade_ratio"], 1.5)
        self.assertEqual(s["enemy_shield_cracks"], 1)
        self.assertEqual(s["self_shield_breaks"], 2)
        self.assertEqual(s["knocks_count"], 1)
        self.assertEqual(s["productive_fights"], 1)
        for tag in norm["combat_tags"]:
            self.assertNotIn("DPS", tag["detail"])

        # 验证面向用户的模板与脚本不再出现已清理的内部黑话
        repo_root = Path(__file__).resolve().parent.parent
        checked_files = [
            repo_root / "panel" / "templates" / "recordings_replay.html",
            repo_root / "panel" / "templates" / "recordings_watch.html",
            repo_root / "panel" / "static" / "replay_tactical_map.js",
            repo_root / "panel" / "static" / "recording_combat_timeline.js",
        ]
        banned_phrases = ("终局 3 秒速诊", "latest.json", "峰值 DPS", "赛后战斗显微镜", "声学事件轨")
        for fp in checked_files:
            txt = fp.read_text(encoding="utf-8")
            for bad in banned_phrases:
                self.assertNotIn(bad, txt, f"{fp.name} still contains jargon: {bad}")

    def test_async_replay_analyze_manager_single_slot_and_completion(self):
        import threading
        import time
        import panel_recordings as pr

        mgr = pr._ReplayAnalyzeManager()
        self.assertEqual(mgr.snapshot()["state"], "idle")

        gate = threading.Event()
        orig_fn = ra.analyze_video_to_replay

        def fake_analyze(path, **kwargs):
            cb = kwargs.get("progress_cb")
            if cb:
                cb("map", "正在扫描小地图…", 55)
            gate.wait(2.0)
            return {"sealed": True, "duration": 120.0, "summary": {"final_damage": 321, "has_trajectory": True}}

        ra.analyze_video_to_replay = fake_analyze
        try:
            with tempfile.TemporaryDirectory() as td:
                p1 = Path(td) / "a.mp4"
                p2 = Path(td) / "b.mp4"
                p1.write_bytes(b"")
                p2.write_bytes(b"")
                ok, code, body = mgr.start("2026-12/a", p1, title="局A", weapon_holds=[], base_dir=Path(td))
                self.assertTrue(ok)
                self.assertEqual(code, 202)
                self.assertEqual(body["state"], "running")

                # 并发启动另一局必须返回 409
                ok2, code2, body2 = mgr.start("2026-12/b", p2, title="局B", weapon_holds=[], base_dir=Path(td))
                self.assertFalse(ok2)
                self.assertEqual(code2, 409)
                self.assertEqual(body2["state"], "busy_other")

                gate.set()
                deadline = time.monotonic() + 3.0
                snap = mgr.snapshot("2026-12/a")
                while snap["state"] == "running" and time.monotonic() < deadline:
                    time.sleep(0.05)
                    snap = mgr.snapshot("2026-12/a")
                self.assertEqual(snap["state"], "done")
                self.assertEqual(snap["pct"], 100)
                self.assertEqual(snap["replay"]["summary"]["final_damage"], 321)
        finally:
            ra.analyze_video_to_replay = orig_fn

    def test_gps_tunnel_skydive_classification_and_short_gap_bridging(self):
        import minimap_vo as mvo

        # 构造段 0：0..8s 段首真正跳伞 -> 10..20s 正常落地 -> 21..22s 局内开背包短遮挡(2s) -> 23..25s 正常落地 -> 26..35s 跳塔长无小地图(9s)
        times = [0.0, 4.0, 8.0, 10.0, 15.0, 20.0, 21.0, 22.0, 23.0, 25.0, 26.0, 30.0, 35.0, 36.0]
        raw_no_mm = [True, True, True, False, False, False, True, True, False, False, True, True, True, False]
        steps = [
            mvo.VoStep(t=t, segment_id=0, dx_px=0.0, dy_px=0.0, cum_x_px=0.0, cum_y_px=0.0, method="lk", state="locked", confidence=0.9, inliers=10, psr=0.0, dt=1.0)
            for t in times
        ]
        classified = ra._classify_true_skydive_mask(steps, raw_no_mm, min_mid_skydive_sec=6.0)
        assert classified is not None
        # 段首 0..8s 仍为真跳伞
        self.assertEqual(classified[:3], [True, True, True])
        # 局中 21..22s 短遮挡不再误标为跳伞
        self.assertEqual(classified[6:8], [False, False])
        # 局中 26..35s 长无小地图仍标为跳伞
        self.assertEqual(classified[10:13], [True, True, True])

        # 验证 GPS 隧道估算：短空洞平滑补齐为 estimated，段首跳伞与超长空洞绝不强行编造
        pts = [
            {"t": 0.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "skydive", "minimap_conf": 0.0},
            {"t": 10.0, "segment_id": 0, "minimap_xy": [0.40, 0.50], "minimap_state": "locked", "minimap_conf": 0.9},
            {"t": 11.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "lost", "minimap_conf": 0.0},
            {"t": 12.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "lost", "minimap_conf": 0.0},
            {"t": 13.0, "segment_id": 0, "minimap_xy": [0.43, 0.53], "minimap_state": "locked", "minimap_conf": 0.9},
            {"t": 35.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "lost", "minimap_conf": 0.0},
            {"t": 50.0, "segment_id": 0, "minimap_xy": [0.70, 0.70], "minimap_state": "locked", "minimap_conf": 0.9},
        ]
        ra._bridge_gps_tunnel_estimates(pts)
        # 段首跳伞保持 None
        self.assertIsNone(pts[0]["minimap_xy"])
        # 11s / 12s 被平滑估算为 estimated，不消失不断线
        self.assertEqual(pts[2]["minimap_state"], "estimated")
        self.assertEqual(pts[3]["minimap_state"], "estimated")
        self.assertAlmostEqual(pts[2]["minimap_xy"][0], 0.41, delta=1e-4)
        self.assertAlmostEqual(pts[3]["minimap_xy"][1], 0.52, delta=1e-4)
        # 超过 15s (13..50s) 的真长空洞保持 lost 不乱猜
        self.assertIsNone(pts[5]["minimap_xy"])
        self.assertEqual(pts[5]["minimap_state"], "lost")

    def test_pressure_defense_reset_swap_guards_and_3p_upgrade(self):
        import replay_pressure as rp

        # 验证护甲上限包络 瞬换甲 吃毒过滤 拉起零甲免疫 同人重复碎甲与三人L3自动升级
        ticks = [
            # 开局紫甲满状态
            {"t": 10.0, "segment_id": 0, "self_hp": 100, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 15.0, "segment_id": 0, "self_hp": 100, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            # 吃毒过滤 有甲时仅掉白血绝不触发敌方承压
            {"t": 16.0, "segment_id": 0, "self_hp": 90, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 17.5, "segment_id": 0, "self_hp": 80, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            # 第 1 波 本人碎甲后零点八秒瞬换满紫甲并在两秒半内保持稳态 -> L2 reset_success + armor_swap
            {"t": 30.0, "segment_id": 0, "self_hp": 90, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 31.0, "segment_id": 0, "self_hp": 85, "self_shield": 0, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 31.8, "segment_id": 0, "self_hp": 85, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 33.0, "segment_id": 0, "self_hp": 85, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 35.0, "segment_id": 0, "self_hp": 85, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            # 第 2 波 本人反复碎甲两次 不应误升 L3 仍为 L2 且 rebreak_count == 1
            {"t": 60.0, "segment_id": 0, "self_hp": 100, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 61.0, "segment_id": 0, "self_hp": 80, "self_shield": 0, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 64.0, "segment_id": 0, "self_hp": 80, "self_shield": 25, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 65.0, "segment_id": 0, "self_hp": 75, "self_shield": 0, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 71.0, "segment_id": 0, "self_hp": 80, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 74.0, "segment_id": 0, "self_hp": 80, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            # 第 3 波 本人与 mate1 双人碎甲 -> 自动解锁 L3 随后一起拉满重整
            {"t": 100.0, "segment_id": 0, "self_hp": 100, "self_shield": 100, "mate1_hp": 100, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 101.0, "segment_id": 0, "self_hp": 85, "self_shield": 0, "mate1_hp": 90, "mate1_shield": 0, "mate1_state": "alive"},
            {"t": 107.0, "segment_id": 0, "self_hp": 85, "self_shield": 100, "mate1_hp": 90, "mate1_shield": 100, "mate1_state": "alive"},
            {"t": 110.0, "segment_id": 0, "self_hp": 85, "self_shield": 100, "mate1_hp": 90, "mate1_shield": 100, "mate1_state": "alive"},
            # 第 4 波 队友拔线空槽不计减员 本人无互换先倒 -> L4_unanswered 随后拉起十二秒内零甲免疫
            {"t": 140.0, "segment_id": 0, "self_hp": 100, "self_shield": 100, "mate1_hp": None, "mate1_shield": None, "mate1_state": None},
            {"t": 141.0, "segment_id": 0, "self_hp": 60, "self_shield": 0, "mate1_hp": None, "mate1_shield": None, "mate1_state": None},
            {"t": 143.0, "segment_id": 0, "self_hp": 0, "self_shield": 0, "self_state": "knocked", "mate1_hp": None, "mate1_shield": None, "mate1_state": None},
            {"t": 150.0, "segment_id": 0, "self_hp": 30, "self_shield": 0, "self_state": "alive", "mate1_hp": None, "mate1_shield": None, "mate1_state": None},
            {"t": 155.0, "segment_id": 0, "self_hp": 30, "self_shield": 0, "self_state": "alive", "mate1_hp": None, "mate1_shield": None, "mate1_state": None},
            {"t": 180.0, "segment_id": 0, "self_hp": 100, "self_shield": 100, "self_state": "alive", "mate1_hp": None, "mate1_shield": None, "mate1_state": None},
        ]
        res = rp.solve_pressure_analytics(vitals_ticks=ticks, duration=180.0)
        self.assertEqual(res["squad_vitals_scope"], "full_3p_shields")
        self.assertNotIn("mate_shields_pending", res["known_blindspots"])
        def_eps = [e for e in res["episodes"] if e["side"] == "defense"]
        self.assertEqual(len(def_eps), 4)
        # 波次 1 瞬换甲重整
        self.assertEqual(def_eps[0]["peak_level"], "L2")
        self.assertEqual(def_eps[0]["outcome"], "reset_success")
        self.assertTrue(def_eps[0]["armor_swap"])
        self.assertEqual(res["summary"]["armor_swaps"], 1)
        # 波次 2 同人反复碎甲保持 L2
        self.assertEqual(def_eps[1]["peak_level"], "L2")
        self.assertEqual(def_eps[1]["rebreak_count"], 1)
        # 波次 3 双人碎甲解锁 L3
        self.assertEqual(def_eps[2]["peak_level"], "L3")
        self.assertEqual(def_eps[2]["outcome"], "reset_success")
        # 波次 4 无互换先倒且拉起零甲未误报新碎甲
        self.assertEqual(def_eps[3]["peak_level"], "L4")
        self.assertEqual(def_eps[3]["l4_subtype"], "L4_unanswered")

        # 额外验证 五秒大电拉满不误判瞬换甲 短于三秒半的倒地扶起抖动不误判L4
        bat_ticks = [
            {"t": 10.0, "segment_id": 0, "self_hp": 100, "self_shield": 100},
            {"t": 11.0, "segment_id": 0, "self_hp": 70, "self_shield": 0},
            {"t": 15.0, "segment_id": 0, "self_hp": 70, "self_shield": 0},
            {"t": 16.0, "segment_id": 0, "self_hp": 70, "self_shield": 100},
            {"t": 19.0, "segment_id": 0, "self_hp": 70, "self_shield": 100},
            {"t": 30.0, "segment_id": 0, "self_hp": 100, "self_shield": 100},
            {"t": 31.0, "segment_id": 0, "self_hp": 100, "self_shield": 100},
            {"t": 33.0, "segment_id": 0, "self_hp": 100, "self_shield": 100},
        ]
        flicker_evs = [
            {"t": 30.5, "type": "knocked"},
            {"t": 32.0, "type": "revived"},
        ]
        res_bat = rp.solve_pressure_analytics(vitals_ticks=bat_ticks, events=flicker_evs, duration=40.0)
        self.assertEqual(res_bat["summary"]["armor_swaps"], 0)
        self.assertNotIn("L4", res_bat["summary"]["defense_by_level"])

        # 验证有蓝甲时血量为零的界面遮挡与单帧全队骤降弹回不误判减员
        occ_ticks = [
            {"t": 10.0, "segment_id": 0, "self_hp": 100, "self_shield": 75, "mate1_hp": 98, "mate2_hp": 98},
            {"t": 11.0, "segment_id": 0, "self_hp": 0, "self_shield": 75, "mate1_hp": 0, "mate2_hp": 0},
            {"t": 12.0, "segment_id": 0, "self_hp": 100, "self_shield": 75, "mate1_hp": 98, "mate2_hp": 98},
            {"t": 20.0, "segment_id": 0, "self_hp": 100, "self_shield": 75, "mate1_hp": 98, "mate2_hp": 98},
            {"t": 21.0, "segment_id": 0, "self_hp": 8, "self_shield": 75, "mate1_hp": 0, "mate2_hp": 0},
            {"t": 22.0, "segment_id": 0, "self_hp": 100, "self_shield": 75, "mate1_hp": 98, "mate2_hp": 98},
        ]
        res_occ = rp.solve_pressure_analytics(vitals_ticks=occ_ticks, duration=30.0)
        self.assertEqual(res_occ["episodes"], [])
        self.assertEqual(res_occ["summary"]["defense_by_level"], {})

    def test_continuous_telemetry_stabilization_no_flicker(self):
        # 验证连续态补全 清除跳伞误报缩圈 负一秒每秒倒计时锁相 队伍人数不闪烁与朝向圆弧补全
        samples = [
            {"t": 0.0, "segment_id": 0, "minimap_state": "skydive", "ring_phase": 1, "ring_closing": True, "ring_clock_sec": 101},
            {"t": 10.0, "segment_id": 0, "minimap_state": "locked", "ring_phase": None, "ring_closing": False, "ring_clock_sec": None, "squads_left": 18, "players_left": 52, "damage": 0, "heading_deg": 350.0},
            {"t": 11.0, "segment_id": 0, "minimap_state": "locked", "ring_phase": 1, "ring_closing": False, "ring_clock_sec": 120, "squads_left": None, "players_left": None, "damage": None, "heading_deg": None},
            {"t": 12.0, "segment_id": 0, "minimap_state": "locked", "ring_phase": None, "ring_closing": False, "ring_clock_sec": None, "squads_left": 20, "players_left": 52, "damage": 40, "heading_deg": 10.0},
            {"t": 13.0, "segment_id": 0, "minimap_state": "locked", "ring_phase": 1, "ring_closing": False, "ring_clock_sec": 118, "squads_left": 18, "players_left": 51, "damage": None, "heading_deg": 12.0},
            {"t": 14.0, "segment_id": 0, "minimap_state": "locked", "ring_phase": None, "ring_closing": False, "ring_clock_sec": None, "squads_left": None, "players_left": None, "damage": None, "heading_deg": 14.0},
        ]
        norm = ra.normalize_replay_payload({"sealed": True, "samples": samples})
        out = norm["samples"]
        # 跳伞误报缩圈已被清除
        self.assertFalse(out[0]["ring_closing"])
        self.assertIsNone(out[0]["ring_clock_sec"])
        # 落地后圈号与倒计时严格按负一秒每秒补齐
        self.assertEqual([s["ring_phase"] for s in out[1:]], [1, 1, 1, 1, 1])
        self.assertEqual([s["ring_clock_sec"] for s in out[1:]], [121, 120, 119, 118, 117])
        self.assertEqual(out[3]["ring_clock"], "01:59")
        # 队伍人数单调保持 无空洞无单帧上跳毛刺
        self.assertEqual([s["squads_left"] for s in out[1:]], [18, 18, 18, 18, 18])
        self.assertEqual([s["players_left"] for s in out[1:]], [52, 52, 52, 51, 51])
        # 伤害前向保持 朝向跨零度圆弧补全为 0 度
        self.assertEqual(out[4]["damage"], 40)
        self.assertAlmostEqual(out[2]["heading_deg"], 0.0, delta=0.2)

    def test_pressure_offense_commit_poke_push_sync_and_counter_relief(self):
        import replay_pressure as rp

        # 构造三段进攻 1) 远程哨兵刷甲 poke 2) 中近距破甲并同步前压击倒 knock_push 3) L2承压下反打化解并重整 counter_relief
        ticks = [
            {"t": 100.0, "segment_id": 0, "self_hp": 100, "self_shield": 100},
            {"t": 101.0, "segment_id": 0, "self_hp": 80, "self_shield": 0},
            {"t": 107.0, "segment_id": 0, "self_hp": 85, "self_shield": 100},
            {"t": 110.0, "segment_id": 0, "self_hp": 85, "self_shield": 100},
            {"t": 130.0, "segment_id": 0, "self_hp": 100, "self_shield": 100},
        ]
        samples = [
            {"t": 10.0, "segment_id": 0, "damage": 0, "minimap_xy": [0.40, 0.50], "heading_deg": 90.0, "minimap_state": "locked"},
            {"t": 11.0, "segment_id": 0, "damage": 88, "minimap_xy": [0.40, 0.50], "heading_deg": 90.0, "minimap_state": "locked"},
            {"t": 15.0, "segment_id": 0, "damage": 88, "minimap_xy": [0.401, 0.50], "heading_deg": 90.0, "minimap_state": "locked"},
            {"t": 50.0, "segment_id": 0, "damage": 88, "minimap_xy": [0.40, 0.50], "heading_deg": 90.0, "minimap_state": "locked"},
            {"t": 51.0, "segment_id": 0, "damage": 210, "minimap_xy": [0.405, 0.50], "heading_deg": 90.0, "minimap_state": "locked"},
            {"t": 54.0, "segment_id": 0, "damage": 268, "minimap_xy": [0.415, 0.50], "heading_deg": 90.0, "minimap_state": "locked"},
            {"t": 101.5, "segment_id": 0, "damage": 268, "minimap_xy": [0.42, 0.50], "heading_deg": 90.0, "minimap_state": "locked"},
            {"t": 102.5, "segment_id": 0, "damage": 368, "minimap_xy": [0.42, 0.50], "heading_deg": 90.0, "minimap_state": "locked"},
        ]
        fights = [
            {"fight_id": 1, "segment_id": 0, "t_start": 10.5, "t_last": 11.5, "total_damage": 88, "kills_gained": 0, "primary_weapon": "sentinel"},
            {"fight_id": 2, "segment_id": 0, "t_start": 50.5, "t_last": 54.5, "total_damage": 180, "kills_gained": 1, "primary_weapon": "r99"},
            {"fight_id": 3, "segment_id": 0, "t_start": 101.8, "t_last": 103.0, "total_damage": 100, "kills_gained": 0, "primary_weapon": "flatline"},
        ]
        audio_events = [
            {"t": 11.0, "type": "shield_crack"},
            {"t": 51.0, "type": "shield_crack"},
            {"t": 102.5, "type": "shield_crack"},
        ]
        events = [
            {"t": 52.0, "type": "knock", "segment_id": 0},
            {"t": 58.0, "type": "kill", "segment_id": 0},
        ]
        squad_spread = {
            "points": [
                {"t": 51.5, "segment_id": 0, "nearest_mate_m": 20.0, "mates_xy": [[0.40, 0.51]]},
                {"t": 55.0, "segment_id": 0, "nearest_mate_m": 18.0, "mates_xy": [[0.412, 0.51]]},
            ]
        }
        res = rp.solve_pressure_analytics(
            vitals_ticks=ticks,
            samples=samples,
            fights=fights,
            events=events,
            audio_events=audio_events,
            squad_spread=squad_spread,
            map_span_meters=2000.0,
            duration=130.0,
        )
        off_eps = [e for e in res["episodes"] if e["side"] == "offense"]
        self.assertEqual(len(off_eps), 3)
        # 波次 1 远程哨兵归 poke 不污染团战 commit 转化率
        self.assertEqual(off_eps[0]["engagement_class"], "poke")
        self.assertEqual(off_eps[0]["tactic_type"], "poke_pressure")
        # 波次 2 团战击倒冲点 计算前压同步度与收割耗时
        self.assertEqual(off_eps[1]["engagement_class"], "commit")
        self.assertEqual(off_eps[1]["tactic_type"], "knock_push")
        self.assertEqual(off_eps[1]["outcome"], "finished")
        self.assertAlmostEqual(off_eps[1]["knock_to_finish_sec"], 6.0, delta=0.1)
        self.assertIsNotNone(off_eps[1]["push_sync"])
        self.assertGreater(off_eps[1]["push_sync"], 0.7)
        # 波次 3 归入第 4 类抗压化解并与 L2 防守回合双向绑定
        self.assertEqual(off_eps[2]["tactic_type"], "counter_relief")
        self.assertEqual(off_eps[2]["outcome"], "relief_and_reset")
        self.assertIsNotNone(off_eps[2]["triggered_by_defense_id"])
        self.assertEqual(res["summary"]["offense_commit"]["O2_count"], 0)
        self.assertEqual(res["summary"]["offense_commit"]["O3_count"], 1)
        self.assertEqual(res["summary"]["counter_relief"]["counter_count"], 1)
        self.assertEqual(res["summary"]["counter_relief"]["success_rate"], 1.0)

    def test_champion_banner_fullmap_rejection_and_players_left_physical_guard(self):
        import replay_vision.fullmap_anchor as fma

        # 1) #006 捍卫者展示页顶部纯黑横幅必须被 is_fullmap_open 拦截
        rng = np.random.default_rng(7)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # 底部黑条加少量白字，中央有纹理（模拟捍卫者小队页）
        frame[680:715, 220:420] = 220
        frame[70:660, 280:1000] = rng.integers(35, 110, size=(590, 720, 3), dtype=np.uint8)
        # 顶部 1%~6.2% 保持纯黑横幅
        self.assertFalse(fma.is_fullmap_open(frame, bars=(0, 0, 0, 0)))

        # 2) BR 人数物理守卫：19 队存活时单帧误读 players_left=3 不得锁死后续 26 人
        raw_ticks = [
            {"t": 5.0, "segment_id": 0, "squads_left": 19, "players_left": 55},
            {"t": 20.0, "segment_id": 0, "squads_left": 19, "players_left": 54},
            {"t": 35.0, "segment_id": 0, "squads_left": 19, "players_left": 3},   # 物理不可能
            {"t": 200.0, "segment_id": 0, "squads_left": 14, "players_left": 38},
            {"t": 205.0, "segment_id": 0, "squads_left": 14, "players_left": 37},
            {"t": 400.0, "segment_id": 0, "squads_left": 9, "players_left": 26},
            {"t": 405.0, "segment_id": 0, "squads_left": 9, "players_left": 26},
        ]
        payload = ra.build_replay_payload(
            raw_ticks=raw_ticks,
            segments=[{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 410.0}],
        )
        last_s = payload["samples"][-1]
        self.assertEqual(last_s["squads_left"], 9)
        self.assertEqual(last_s["players_left"], 26)

    def test_ring_decisions_fight_formations_and_watch_event_collapse(self):
        import panel_recordings as pr

        # 1) 大圈 R1 未观测诚实标 False；R2 提前占位；R3 缩圈贴边；交火附客观阵型
        payload = ra.normalize_replay_payload({
            "schema_version": 1,
            "sealed": True,
            "match": {"map": "电力区域"},
            "segments": [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 400.0}],
            "samples": [
                # R1: 0..150s（无 safe_zone）
                {"t": 50.0, "segment_id": 0, "ring_phase": 1, "ring_closing": False, "minimap_xy": [0.20, 0.20], "minimap_state": "locked", "heading_deg": 0.0},
                {"t": 120.0, "segment_id": 0, "ring_phase": 1, "ring_closing": True, "minimap_xy": [0.40, 0.40], "minimap_state": "locked", "heading_deg": 0.0},
                # R2: 160..280s（圆心 0.50, 0.50, r=0.15 -> 一直在圈内）
                {"t": 170.0, "segment_id": 0, "ring_phase": 2, "ring_closing": False, "minimap_xy": [0.50, 0.50], "minimap_state": "locked", "heading_deg": 0.0},
                {"t": 220.0, "segment_id": 0, "ring_phase": 2, "ring_closing": False, "minimap_xy": [0.52, 0.51], "minimap_state": "locked", "heading_deg": 0.0},
                {"t": 260.0, "segment_id": 0, "ring_phase": 2, "ring_closing": True, "minimap_xy": [0.51, 0.52], "minimap_state": "locked", "heading_deg": 0.0},
                # R3: 300..400s（圆心 0.70, 0.50, r=0.09 -> 等待期圈外，缩圈中进圈）
                {"t": 310.0, "segment_id": 0, "ring_phase": 3, "ring_closing": False, "minimap_xy": [0.55, 0.50], "minimap_state": "locked", "heading_deg": 90.0},
                {"t": 350.0, "segment_id": 0, "ring_phase": 3, "ring_closing": True, "minimap_xy": [0.58, 0.50], "minimap_state": "locked", "heading_deg": 90.0},
                {"t": 385.0, "segment_id": 0, "ring_phase": 3, "ring_closing": True, "minimap_xy": [0.68, 0.50], "minimap_state": "locked", "heading_deg": 90.0},
            ],
            "fullmap_anchors": [
                {"t": 170.0, "segment_id": 0, "player_xy": None, "safe_zone": {"cx": 0.50, "cy": 0.50, "r": 0.15, "round": 2, "source": "minimap_arc"}},
                {"t": 305.0, "segment_id": 0, "player_xy": None, "safe_zone": {"cx": 0.70, "cy": 0.50, "r": 0.09, "round": 3, "source": "minimap_arc"}},
            ],
            "fights": [
                {"fight_id": 1, "segment_id": 0, "t_start": 218.0, "t_last": 222.0, "total_damage": 180},
                {"fight_id": 2, "segment_id": 0, "t_start": 348.0, "t_last": 352.0, "total_damage": 90},
            ],
            "squad_spread": {
                "tracked_frames": 2,
                "median_nearest_m": 22.0,
                "points": [
                    {"t": 220.0, "segment_id": 0, "nearest_mate_m": 20.0, "max_mate_m": 28.0, "tracked_mates": 2, "out_of_range_count": 0, "mates_xy": [[0.53, 0.51], [0.51, 0.52]]},
                    {"t": 350.0, "segment_id": 0, "nearest_mate_m": 55.0, "max_mate_m": 55.0, "tracked_mates": 1, "out_of_range_count": 0, "mates_xy": [[0.58, 0.53]]},
                ],
            },
        })
        self.assertGreater(payload.get("map_span_meters") or 0, 2000.0)
        rds = {d["round"]: d for d in payload["ring_decisions"]}
        self.assertFalse(rds[1]["observed"])
        self.assertEqual(rds[1]["tier"], "macro")
        self.assertTrue(rds[2]["observed"])
        self.assertEqual(rds[2]["enter_timing"], "提前占位")
        self.assertEqual(rds[2]["fights_inside"], 1)
        self.assertTrue(rds[3]["observed"])
        self.assertEqual(rds[3]["enter_timing"], "缩圈贴边")
        self.assertEqual(rds[3]["fights_outside"], 1)
        # 交火阵型：波次 1 紧密抱团，波次 2 朝东 90° 而队友在正南 0.53 -> 侧翼展开
        self.assertEqual(payload["fights"][0]["formation"]["label"], "紧密抱团")
        self.assertEqual(payload["fights"][1]["formation"]["label"], "侧翼展开")

        # 2) 播放页事件抖动折叠（不改动原始 events 列表）
        raw_evs = [
            {"kind": "knocked", "t": 100.0, "clock": "1:40", "label": "倒地", "css": "knocked"},
            {"kind": "revived", "t": 102.0, "clock": "1:42", "label": "被扶起", "css": "revived"},
            {"kind": "knocked", "t": 105.0, "clock": "1:45", "label": "倒地", "css": "knocked"},
            {"kind": "revived", "t": 108.0, "clock": "1:48", "label": "被扶起", "css": "revived"},
            {"kind": "kill", "t": 200.0, "clock": "3:20", "label": "击杀", "css": "kill"},
        ]
        collapsed = pr._collapse_watch_events(raw_evs)
        self.assertEqual(len(collapsed), 2)
        self.assertTrue(collapsed[0]["burst"])
        self.assertIn("×4", collapsed[0]["label"])
        self.assertEqual(collapsed[1]["kind"], "kill")

    def test_compass_rotation_mode_import_and_212d3ce_vitals_3p_upgrade(self):
        import minimap_vo as mvo
        import inmatch_micro_hud as mh
        import replay_pressure as rp
        from replay_vision import compass

        # 1) 验证 detect_minimap_rotation_mode 可直接导入 且 minimap_rotate=None 自动判别不抛 ImportError
        self.assertTrue(callable(compass.detect_minimap_rotation_mode))
        rng = np.random.default_rng(7)
        base_mm = rng.integers(30, 180, size=(96, 96), dtype=np.uint8)
        frames = [base_mm.copy() for _ in range(5)]
        steps = mvo.estimate_trajectory_odometry(
            frames,
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [0, 0, 0, 0, 0],
            headings_deg=[10.0, 40.0, 80.0, 120.0, 160.0],
            minimap_rotate=None,
        )
        self.assertEqual(len(steps), 5)

        # 2) 验证 212d3ce 同步后的 SquadVitalsTick 含全队五字段并自动解锁 full_3p_shields
        ticks = [
            mh.SquadVitalsTick(
                t=10.0, segment_id=0, self_hp=100, self_shield=100, shield_tier=4,
                mate1_hp=100, mate2_hp=100, valid=True,
                self_state="alive", mate1_shield=100, mate2_shield=100,
                mate1_state="alive", mate2_state="alive",
            ),
            mh.SquadVitalsTick(
                t=11.0, segment_id=0, self_hp=80, self_shield=0, shield_tier=0,
                mate1_hp=90, mate2_hp=100, valid=True,
                self_state="alive", mate1_shield=0, mate2_shield=100,
                mate1_state="alive", mate2_state="alive",
            ),
            mh.SquadVitalsTick(
                t=12.0, segment_id=0, self_hp=80, self_shield=0, shield_tier=0,
                mate1_hp=90, mate2_hp=100, valid=True,
                self_state="alive", mate1_shield=0, mate2_shield=100,
                mate1_state="alive", mate2_state="alive",
            ),
            mh.SquadVitalsTick(
                t=16.0, segment_id=0, self_hp=80, self_shield=100, shield_tier=4,
                mate1_hp=90, mate2_hp=100, valid=True,
                self_state="alive", mate1_shield=100, mate2_shield=100,
                mate1_state="alive", mate2_state="alive",
            ),
            mh.SquadVitalsTick(
                t=19.0, segment_id=0, self_hp=80, self_shield=100, shield_tier=4,
                mate1_hp=90, mate2_hp=100, valid=True,
                self_state="alive", mate1_shield=100, mate2_shield=100,
                mate1_state="alive", mate2_state="alive",
            ),
        ]
        solved, breaks, _ = mh.solve_vitals_timeline(ticks)
        self.assertEqual(len(solved), 5)
        self.assertEqual(solved[1].mate1_shield, 0)
        self.assertEqual(solved[1].mate1_state, "alive")
        self.assertEqual(solved[1].self_state, "alive")
        self.assertEqual(len(breaks), 1)
        press = rp.solve_pressure_analytics(vitals_ticks=ticks, duration=30.0)
        self.assertEqual(press["squad_vitals_scope"], "full_3p_shields")
        self.assertIn("L3", press["summary"]["defense_by_level"])

    def test_batch_queue_serial_execution_cancel_and_multi_match_report(self):
        import threading
        import time
        import panel_recordings as pr
        import replay_report as rr

        # 1) 验证串行批量队列 去重与停止剩余队列保留已完成项
        mgr = pr._ReplayAnalyzeManager()
        gate = threading.Event()
        orig_fn = ra.analyze_video_to_replay
        ran: list[str] = []

        def fake_analyze(path, **kwargs):
            ran.append(path.stem)
            if path.stem == "v1":
                gate.wait(2.0)
            return {
                "sealed": True,
                "analysis_revision": ra.ANALYSIS_REVISION,
                "map_label": "电力区域",
                "duration": 100.0,
                "summary": {"final_damage": 500, "fights_count": 3, "has_trajectory": True},
                "pressure": {"squad_vitals_scope": "full_3p_shields"},
            }

        ra.analyze_video_to_replay = fake_analyze
        try:
            with tempfile.TemporaryDirectory() as td:
                p1, p2, p3 = Path(td) / "v1.mp4", Path(td) / "v2.mp4", Path(td) / "v3.mp4"
                for p in (p1, p2, p3):
                    p.write_bytes(b"")
                items = [
                    {"v": "2026-12/v1", "path": p1, "title": "局1", "weapon_holds": [], "base_dir": Path(td), "map_slug": None},
                    {"v": "2026-12/v2", "path": p2, "title": "局2", "weapon_holds": [], "base_dir": Path(td), "map_slug": None},
                    {"v": "2026-12/v3", "path": p3, "title": "局3", "weapon_holds": [], "base_dir": Path(td), "map_slug": None},
                ]
                ok, code, body = mgr.enqueue_batch(items)
                self.assertTrue(ok)
                self.assertEqual(code, 202)
                self.assertEqual(body["total"], 3)
                # 重复入队同一批应被去重
                _, _, dup = mgr.enqueue_batch(items[:2])
                self.assertEqual(dup["added"], 0)
                # 停止剩余队列 仅放行正在运行的第 1 局
                c_res = mgr.cancel_batch()
                self.assertGreaterEqual(c_res["dropped"], 1)
                gate.set()
                deadline = time.monotonic() + 3.0
                snap = mgr.batch_snapshot()
                while snap["state"] == "running" and time.monotonic() < deadline:
                    time.sleep(0.05)
                    snap = mgr.batch_snapshot()
                self.assertEqual(snap["state"], "cancelled")
                self.assertEqual(snap["done_count"], 1)
                self.assertEqual(ran, ["v1"])
        finally:
            ra.analyze_video_to_replay = orig_fn

        # 2) 验证多局复盘聚合报告 筛选 导出与零本机路径泄漏
        sample_payload = ra.normalize_replay_payload({
            "schema_version": 1,
            "analysis_revision": ra.ANALYSIS_REVISION,
            "sealed": True,
            "ended_at": "2026-12-30T21:00:00",
            "map_slug": "e_district",
            "map_label": "电力区域",
            "match": {"map": "电力区域", "legend_zh": "动力小子"},
            "duration": 420.0,
            "segments": [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 420.0}],
            "samples": [
                {"t": 60.0, "segment_id": 0, "damage": 200, "kills": 1, "ring_phase": 1, "ring_closing": False, "minimap_xy": [0.5, 0.5], "minimap_state": "locked", "heading_deg": 0.0},
                {"t": 240.0, "segment_id": 0, "damage": 520, "kills": 2, "ring_phase": 3, "ring_closing": True, "minimap_xy": [0.52, 0.52], "minimap_state": "locked", "heading_deg": 90.0},
            ],
            "fullmap_anchors": [
                {"t": 60.0, "segment_id": 0, "player_xy": [0.5, 0.5], "safe_zone": {"cx": 0.5, "cy": 0.5, "r": 0.25, "round": 1, "source": "minimap_arc"}},
                {"t": 240.0, "segment_id": 0, "player_xy": [0.52, 0.52], "safe_zone": {"cx": 0.52, "cy": 0.52, "r": 0.09, "round": 3, "source": "minimap_arc"}},
            ],
            "fights": [
                {"fight_id": 1, "segment_id": 0, "t_start": 58.0, "t_last": 64.0, "total_damage": 200, "damage_taken": 100, "kills_gained": 1},
                {"fight_id": 2, "segment_id": 0, "t_start": 238.0, "t_last": 244.0, "total_damage": 320, "damage_taken": 160, "kills_gained": 1},
            ],
            "squad_spread": {
                "tracked_frames": 2,
                "median_nearest_m": 22.0,
                "points": [
                    {"t": 60.0, "segment_id": 0, "nearest_mate_m": 18.0, "max_mate_m": 25.0, "tracked_mates": 2, "out_of_range_count": 0, "mates_xy": [[0.51, 0.50]]},
                    {"t": 240.0, "segment_id": 0, "nearest_mate_m": 55.0, "max_mate_m": 55.0, "tracked_mates": 1, "out_of_range_count": 0, "mates_xy": [[0.52, 0.55]]},
                ],
            },
        })
        sample_payload["pressure"]["squad_vitals_scope"] = "full_3p_shields"
        entries = [{
            "key": "video:2026-12/m1",
            "source_kind": "video",
            "video_id": "2026-12/m1",
            "match_id": None,
            "title": "动力小子",
            "when": "12-30 21:00",
            "sort_ts": "2026-12-30T21:00:00",
            "map_slug": "e_district",
            "map_label": "电力区域",
            "legend": "动力小子",
            "duration": 420.0,
            "source": "offline_video",
            "analysis_revision": ra.ANALYSIS_REVISION,
            "vitals_scope": "full_3p_shields",
            "has_trajectory": True,
            "replay": sample_payload,
        }]
        rep = rr.build_multi_match_report(entries, limit=10)
        self.assertEqual(rep["meta"]["match_count"], 1)
        self.assertEqual(rep["meta"]["full_3p_count"], 1)
        self.assertEqual(rep["overview"]["avg_damage"], 520)
        self.assertEqual(rep["overview"]["overall_trade_ratio"], 2.0)
        self.assertEqual(rep["ring_decisions"]["macro"]["total_rounds"], 1)
        self.assertEqual(rep["ring_decisions"]["micro"]["total_rounds"], 1)
        self.assertGreaterEqual(len(rep["formations"]), 2)
        md_txt = rr.render_report_markdown(rep)
        html_txt = rr.render_report_html(rep)
        self.assertIn("Evo 多局复盘总览报告", md_txt)
        self.assertIn("<!DOCTYPE html>", html_txt)
        self.assertNotIn("C:\\Users", md_txt)
        self.assertNotIn("C:\\Users", html_txt)

    def test_stationary_backpack_occlusion_never_marked_skydive(self):
        # 开局跳伞保持 skydive 落地后原地开背包 7s 纠正为 estimated 跳塔长距离位移保留 skydive
        pts = [
            {"t": 0.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "skydive", "minimap_conf": None},
            {"t": 10.0, "segment_id": 0, "minimap_xy": [0.40, 0.50], "minimap_state": "locked", "minimap_conf": 0.9},
            {"t": 13.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "skydive", "minimap_conf": None},
            {"t": 16.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "skydive", "minimap_conf": None},
            {"t": 17.0, "segment_id": 0, "minimap_xy": [0.401, 0.501], "minimap_state": "locked", "minimap_conf": 0.9},
            {"t": 22.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "skydive", "minimap_conf": None},
            {"t": 28.0, "segment_id": 0, "minimap_xy": [0.49, 0.58], "minimap_state": "locked", "minimap_conf": 0.9},
        ]
        ra._bridge_gps_tunnel_estimates(pts)
        self.assertEqual(pts[0]["minimap_state"], "skydive")
        self.assertEqual(pts[2]["minimap_state"], "estimated")
        self.assertEqual(pts[3]["minimap_state"], "estimated")
        self.assertIsNotNone(pts[2]["minimap_xy"])
        self.assertEqual(pts[5]["minimap_state"], "skydive")
        self.assertIsNone(pts[5]["minimap_xy"])

    def test_trailing_disconnect_no_minimap_never_marked_skydive(self):
        # 落地后段末掉线或报错界面的无小地图尾段不得标为跳伞
        steps = [
            ra.minimap_vo.VoStep(t=0.0, segment_id=0, dx_px=None, dy_px=None, cum_x_px=0.0, cum_y_px=0.0, method="skydive", state="skydive", confidence=0.0, inliers=0, psr=0.0, dt=0.0),
            ra.minimap_vo.VoStep(t=10.0, segment_id=0, dx_px=0.0, dy_px=0.0, cum_x_px=0.0, cum_y_px=0.0, method="lk", state="locked", confidence=0.9, inliers=12, psr=0.0, dt=10.0),
            ra.minimap_vo.VoStep(t=20.0, segment_id=0, dx_px=None, dy_px=None, cum_x_px=0.0, cum_y_px=0.0, method="skydive", state="skydive", confidence=0.0, inliers=0, psr=0.0, dt=10.0),
            ra.minimap_vo.VoStep(t=28.0, segment_id=0, dx_px=None, dy_px=None, cum_x_px=0.0, cum_y_px=0.0, method="skydive", state="skydive", confidence=0.0, inliers=0, psr=0.0, dt=8.0),
        ]
        eff = ra._classify_true_skydive_mask(steps, [True, False, True, True], min_mid_skydive_sec=6.0)
        self.assertEqual(eff, [True, False, False, False])

    def test_resource_governor_turbo_eco_hysteresis(self):
        import replay_governor as rg

        state = {"apex": False}
        gov = rg.AnalyzeResourceGovernor(
            detector=lambda: state["apex"],
            recover_delay_sec=5.0,
            cpu_count=16,
        )
        p0 = gov.current_profile(duration_sec=840.0)
        self.assertEqual(p0.power_mode, rg.MODE_TURBO)
        self.assertEqual(p0.label, "高速解析")
        self.assertGreaterEqual(p0.shards, 4)
        self.assertEqual(p0.high_freq_hz, 20.0)

        # 游戏拉起零秒切换低占用模式
        state["apex"] = True
        p1 = gov.refresh_once(now=100.0)
        self.assertEqual(p1.power_mode, rg.MODE_ECO)
        self.assertEqual(p1.label, "低占用模式")
        self.assertFalse(p1.allow_hwaccel)
        self.assertEqual(p1.high_freq_hz, 10.0)

        # 退出游戏后 4 秒内仍保持防抖低占用 满 5 秒才恢复高速解析
        state["apex"] = False
        p2 = gov.refresh_once(now=104.0)
        self.assertEqual(p2.power_mode, rg.MODE_ECO)
        p3 = gov.refresh_once(now=105.1)
        self.assertEqual(p3.power_mode, rg.MODE_TURBO)
        self.assertEqual(p3.label, "高速解析")

    def test_replay_io_gzip_columnar_summary_index_and_legacy_compat(self):
        import replay_io as rio

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            vid = base / "match_demo.mp4"
            vid.write_bytes(b"mp4")
            legacy_p = base / "match_demo.replay.json"
            payload = {
                "schema_version": rio.SCHEMA_VERSION,
                "sealed": True,
                "source": "offline_video",
                "duration": 60.0,
                "map_slug": "e_district",
                "map_label": "电力区域",
                "summary": {"final_damage": 640, "fights_count": 3, "has_trajectory": True},
                "samples": [
                    {"t": float(i) * 0.5, "damage": i * 10, "minimap_xy": [0.41234, 0.51234], "minimap_state": "locked"}
                    for i in range(120)
                ],
                "fights": [],
                "events": [],
                "segments": [],
            }
            # 模拟旧未压缩文件再覆盖升级为 gz 列式文件
            rio.atomic_write_json(legacy_p, payload)
            self.assertTrue(legacy_p.is_file())
            self.assertIsNotNone(rio.load_replay_file(legacy_p))

            gz_p = rio.atomic_write_replay(legacy_p, payload, compress=True, base_dir=base)
            self.assertTrue(gz_p.name.endswith(rio.REPLAY_GZ_SUFFIX))
            self.assertFalse(legacy_p.is_file())
            self.assertEqual(rio.replay_path_for_video(vid), gz_p)

            # 传入旧后缀路径也可透明回退读取 gz 并自动展开列式 samples
            loaded = rio.load_replay_file(legacy_p)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(len(loaded["samples"]), 120)
            self.assertEqual(loaded["samples"][-1]["damage"], 1190)

            # 摘要索引命中校验且不含逐帧 samples
            s_hit = rio.load_replay_summary(gz_p, base_dir=base)
            self.assertIsNotNone(s_hit)
            assert s_hit is not None
            self.assertEqual(s_hit["summary"]["final_damage"], 640)
            self.assertNotIn("samples", s_hit)

    def test_sealed_buffer_jpeg_ram_diet(self):
        import match_replay_buffer as mrb
        import hud as hud_mod

        buf = mrb.SealedMatchBuffer()
        frame = np.full((1080, 1920, 3), 24, dtype=np.uint8)
        frame[20:140, 1300:1885] = np.random.randint(0, 255, (120, 585, 3), dtype=np.uint8)
        hud = hud_mod.Hud(engine=None)
        ok = buf.record_tick(10.0, frame, hud, state="alive")
        self.assertTrue(ok)
        self.assertEqual(buf.buffered_ticks, 1)
        tick = buf._ticks[0]
        self.assertIsNone(tick["top_snip"])
        self.assertIsInstance(tick["top_snip_jpg"], (bytes, bytearray))
        self.assertLess(len(tick["top_snip_jpg"]), 120 * 585 * 3)

    def test_spectate_dual_channel_isolation_and_squad_r2_attribution(self):
        import replay_telemetry as rt

        raw_ticks = [
            # 存活段 0 覆盖 R1 累计伤害 150
            {"t": 10.0, "segment_id": 0, "damage": 150, "kills": 0, "ring_phase": 1, "ring_clock_sec": 60, "ring_closing": False, "minimap_xy": [0.40, 0.50], "minimap_state": "locked"},
            {"t": 30.0, "segment_id": 0, "damage": 150, "kills": 0, "ring_phase": 1, "ring_clock_sec": 40, "ring_closing": False, "minimap_xy": [0.41, 0.50], "minimap_state": "locked"},
            {"t": 55.0, "segment_id": 0, "damage": 150, "kills": 0, "ring_phase": 1, "ring_clock_sec": 15, "ring_closing": True, "minimap_xy": [0.42, 0.50], "minimap_state": "locked"},
            # 观战缺口段 覆盖 R2 注入对抗性伪造队友伤害 999 与击杀 5
            {"t": 70.0, "segment_id": 1, "is_spectating": True, "damage": 999, "kills": 5, "ring_phase": 2, "ring_clock_sec": 90, "ring_closing": False},
            {"t": 120.0, "segment_id": 1, "is_spectating": True, "damage": 999, "kills": 5, "ring_phase": 2, "ring_clock_sec": 40, "ring_closing": False},
            {"t": 170.0, "segment_id": 1, "is_spectating": True, "damage": 999, "kills": 5, "ring_phase": 2, "ring_clock_sec": 10, "ring_closing": True},
            # 复活存活段 1 覆盖 R3 累计伤害 210
            {"t": 190.0, "segment_id": 2, "damage": 210, "kills": 1, "ring_phase": 3, "ring_clock_sec": 55, "ring_closing": False, "minimap_xy": [0.55, 0.55], "minimap_state": "locked"},
            {"t": 215.0, "segment_id": 2, "damage": 210, "kills": 1, "ring_phase": 3, "ring_clock_sec": 30, "ring_closing": False, "minimap_xy": [0.56, 0.55], "minimap_state": "locked"},
            {"t": 235.0, "segment_id": 2, "damage": 210, "kills": 1, "ring_phase": 3, "ring_clock_sec": 10, "ring_closing": True, "minimap_xy": [0.56, 0.56], "minimap_state": "locked"},
        ]
        segments = [
            {"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 60.0},
            {"segment_id": 1, "state": "spectating", "t_start": 65.0, "t_end": 180.0},
            {"segment_id": 2, "state": "alive", "t_start": 185.0, "t_end": 240.0},
        ]
        fullmap_anchors = [
            {"t": 25.0, "segment_id": 0, "player_xy": [0.41, 0.50], "safe_zone": {"cx": 0.45, "cy": 0.50, "r": 0.25, "round": 1, "source": "fullmap"}},
            {"t": 100.0, "segment_id": 1, "player_xy": None, "source": "spectate_fullmap", "safe_zone": {"cx": 0.52, "cy": 0.52, "r": 0.16, "round": 2, "source": "fullmap"}},
            {"t": 200.0, "segment_id": 2, "player_xy": [0.55, 0.55], "safe_zone": {"cx": 0.56, "cy": 0.55, "r": 0.09, "round": 3, "source": "fullmap"}},
        ]
        spectate_tracks = [
            {
                "segment_id": 1,
                "points": [
                    {"t": 75.0, "xy": [0.50, 0.50], "state": "locked"},
                    {"t": 120.0, "xy": [0.52, 0.52], "state": "locked"},
                    {"t": 165.0, "xy": [0.53, 0.52], "state": "locked"},
                ],
            }
        ]
        payload = rt.build_replay_payload(
            raw_ticks=raw_ticks,
            segments=segments,
            fullmap_anchors=fullmap_anchors,
            spectate_tracks=spectate_tracks,
            match_meta={"map": "电力区域"},
        )
        # 本人伤害不得被观战帧伪造数值污染
        self.assertIsNotNone(payload["summary"]["final_damage"])
        self.assertLessEqual(payload["summary"]["final_damage"], 210)
        self.assertEqual(payload["summary"]["final_damage"], 210)
        self.assertNotEqual(payload["summary"]["final_damage"], 999)
        self.assertEqual(payload["summary"]["final_kills"], 1)

        rds = {d["round"]: d for d in payload["ring_decisions"]}
        self.assertEqual(rds[1]["scope"], "self")
        self.assertEqual(rds[3]["scope"], "self")
        self.assertTrue(rds[2]["observed"])
        self.assertEqual(rds[2]["scope"], "squad_spectate")
        self.assertEqual(rds[2]["observer_label"], "小队视角（观战中）")
        self.assertEqual(rds[2]["fights_inside"], 0)
        self.assertEqual(rds[2]["fights_outside"], 0)
        self.assertIsNotNone(rds[2]["inside_ratio"])
        self.assertGreaterEqual(rds[2]["inside_ratio"], 0.0)
        self.assertLessEqual(rds[2]["inside_ratio"], 1.0)

        # 无观战定位点时降级为 spectating_no_pos
        no_pos_payload = rt.build_replay_payload(
            raw_ticks=raw_ticks,
            segments=segments,
            fullmap_anchors=fullmap_anchors,
            spectate_tracks=[],
            match_meta={"map": "电力区域"},
        )
        np_rds = {d["round"]: d for d in no_pos_payload["ring_decisions"]}
        self.assertTrue(np_rds[2]["observed"])
        self.assertEqual(np_rds[2]["scope"], "spectating_no_pos")
        self.assertEqual(np_rds[2]["enter_timing_key"], "spectating")

    def test_algs_multi_match_report_svgs_macro_micro_3v3_and_exports(self):
        import replay_report as rr

        specs = [
            ("e_district", "电力区域", "动力小子", 2, "early_hold", "early_hold", True, 10.0, "flatline", 620, 2, "2026-12-25T20:00:00"),
            ("e_district", "电力区域", "恶灵", 4, "early_hold", "early_hold", False, 22.0, "r301", 740, 3, "2026-12-26T20:00:00"),
            ("worlds_edge", "世界尽头", "动力小子", 8, "edge_rotate", "wait_rotate", False, 38.0, "flatline", 480, 1, "2026-12-27T20:00:00"),
            ("worlds_edge", "世界尽头", "恶灵", 11, "edge_rotate", "edge_rotate", False, 22.0, "r99", 530, 1, "2026-12-28T20:00:00"),
            ("e_district", "电力区域", "动力小子", 3, "early_hold", "early_hold", False, 10.0, "r301", 890, 4, "2026-12-29T20:00:00"),
            ("worlds_edge", "世界尽头", "恶灵", 14, "edge_rotate", "outside_play", False, 38.0, "flatline", 410, 0, "2026-12-30T20:00:00"),
        ]
        timing_labels = {
            "early_hold": "提前占位",
            "wait_rotate": "等待期进圈",
            "edge_rotate": "缩圈贴边",
            "outside_play": "圈外拉扯",
        }
        entries = []
        for idx, (mslug, mlabel, legend, place, macro_k, micro_k, spec_r2, fdur, wpn, dmg, kills, ts) in enumerate(specs, 1):
            r2_scope = "squad_spectate" if spec_r2 else "self"
            f_start = 240.0
            f_end = f_start + fdur
            is_l4_unans = idx in (3, 6)
            fight_row = {
                "fight_id": 1,
                "segment_id": 0,
                "t_start": f_start,
                "t_last": f_end,
                "total_damage": dmg // 2,
                "damage_taken": 180 if is_l4_unans else 120,
                "kills_gained": kills,
                "primary_weapon": wpn,
                "primary_weapon_label": wpn,
                "formation": {"kind": "tight" if place <= 5 else "spread", "label": "紧密抱团" if place <= 5 else "阵型分散", "nearest_m": 18.0 if place <= 5 else 48.0},
            }
            def_eps = []
            if is_l4_unans:
                fight_row["defense_pressure"] = {"level": "L4", "outcome": "casualty", "l4_subtype": "L4_unanswered"}
                def_eps.append({
                    "side": "defense",
                    "fight_id": 1,
                    "t_onset": f_start + 1.0,
                    "peak_level": "L4",
                    "outcome": "casualty",
                    "l4_subtype": "L4_unanswered",
                    "self_alive_at_onset": True,
                    "survive_15s": False,
                    "survive_30s": False,
                    "inside_ring": False,
                })
            else:
                def_eps.append({
                    "side": "defense",
                    "fight_id": 1,
                    "t_onset": f_start + 2.0,
                    "peak_level": "L2",
                    "outcome": "reset_success",
                    "reset_sec": 6.5,
                    "self_alive_at_onset": True,
                    "survive_15s": True,
                    "survive_30s": True,
                    "inside_ring": True,
                })
            ring_decisions = [
                {
                    "round": rnum,
                    "tier": "macro" if rnum <= 2 else "micro",
                    "observed": True,
                    "scope": r2_scope if rnum == 2 else "self",
                    "t_start": float((rnum - 1) * 90 + 10),
                    "t_end": float(rnum * 90),
                    "enter_timing_key": macro_k if rnum <= 2 else micro_k,
                    "enter_timing": timing_labels[macro_k if rnum <= 2 else micro_k],
                    "inside_ratio": 0.85 if (macro_k if rnum <= 2 else micro_k) == "early_hold" else 0.35,
                    "median_edge_m": 25.0 if rnum <= 2 else 12.0,
                    "fights_inside": 0 if (rnum == 2 and spec_r2) else (1 if rnum == 3 else 0),
                    "fights_outside": 0 if (rnum == 2 and spec_r2) else (0 if rnum == 3 else 0),
                }
                for rnum in range(1, 7)
            ]
            replay_dict = {
                "schema_version": 1,
                "analysis_revision": ra.ANALYSIS_REVISION,
                "sealed": True,
                "source": "offline_video",
                "ended_at": ts,
                "duration": 560.0,
                "map_slug": mslug,
                "map_label": mlabel,
                "match": {"map": mlabel, "legend_zh": legend, "placement": place},
                "summary": {
                    "final_damage": dmg,
                    "final_kills": kills,
                    "fights_count": 1,
                    "has_trajectory": True,
                    "overall_trade_ratio": round((dmg // 2) / (180 if is_l4_unans else 120), 2),
                },
                "segments": [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 560.0}],
                "events": [{"type": "knock", "t": f_start + 3.0}] if kills > 0 else [],
                "weapon_holds": [{"weapon": wpn, "label": wpn, "t_start": f_start - 5.0, "t_end": f_end + 5.0}],
                "fights": [fight_row],
                "ring_decisions": ring_decisions,
                "pressure": {
                    "squad_vitals_scope": "full_3p_shields",
                    "episodes": def_eps,
                    "armor_swap_events": [],
                },
            }
            entries.append({
                "key": f"video:2026-12/m{idx}",
                "source_kind": "video",
                "video_id": f"2026-12/m{idx}",
                "match_id": idx,
                "title": legend,
                "when": ts[5:16].replace("T", " "),
                "sort_ts": ts,
                "map_slug": mslug,
                "map_label": mlabel,
                "legend": legend,
                "duration": 560.0,
                "source": "offline_video",
                "analysis_revision": ra.ANALYSIS_REVISION,
                "vitals_scope": "full_3p_shields",
                "has_trajectory": True,
                "replay": replay_dict,
            })

        rep = rr.build_multi_match_report(entries, limit=10)
        self.assertEqual(rep["meta"]["match_count"], 6)
        self.assertIn("<svg", rep["trends_svg"]["damage_svg"])
        self.assertIn("<svg", rep["trends_svg"]["efficiency_svg"])

        rep2 = rr.build_multi_match_report(entries, limit=2)
        self.assertIsNone(rep2["trends_svg"]["damage_svg"])
        self.assertIsNone(rep2["trends_svg"]["efficiency_svg"])

        self.assertEqual(rep["ring_decisions"]["macro"]["spectate_rounds"], 1)
        self.assertGreaterEqual(len(rep["ring_decisions"]["macro_to_micro"]), 2)
        dur_counts = {b["key"]: b["fights"] for b in rep["fight_durations"]}
        self.assertEqual(dur_counts, {"fast": 2, "standard": 2, "prolonged": 2})

        self.assertEqual(len(rep["by_map"]), 2)
        self.assertEqual(len(rep["by_legend"]), 2)
        self.assertGreaterEqual(len(rep["by_weapon"]), 2)
        self.assertTrue(1 <= len(rep["highlights_top5"]) <= 5)
        self.assertTrue(1 <= len(rep["casualties_top5"]) <= 5)
        for cs in rep["casualties_top5"]:
            self.assertTrue(cs.get("prior_ring_context"))
            self.assertIn("&t=", cs.get("jump_url") or "")

        md_txt = rr.render_report_markdown(rep)
        html_txt = rr.render_report_html(rep)
        self.assertIn("不包含未露面", md_txt)
        self.assertIn("不包含未露面", html_txt)
        self.assertIn("<svg", html_txt)
        for bad_drive in ("C:\\", "Q:\\"):
            self.assertNotIn(bad_drive, md_txt)
            self.assertNotIn(bad_drive, html_txt)

    def test_pregame_phase_state_machine_and_late_start_degrade(self):
        import replay_pregame as rpg

        # 构造 160x90 缩略图序列 等待黑帧 高饱和选角条 捍卫者展示
        dark = np.full((90, 160, 3), 10, dtype=np.uint8)
        select_f = np.full((90, 160, 3), 72, dtype=np.uint8)
        select_f[64:86, 19:140:2] = (0, 210, 255)
        select_f[64:86, 20:140:2] = (40, 20, 20)
        banner_f = np.full((90, 160, 3), 85, dtype=np.uint8)

        probe_frames = [
            (0.0, dark),
            (4.0, dark),
            (8.0, dark),
            (16.0, select_f),
            (24.0, select_f),
            (32.0, select_f),
            (40.0, select_f),
            (48.0, banner_f),
            (56.0, banner_f),
            (62.0, banner_f),
        ]
        res = rpg.detect_pregame_phases(probe_frames, t_dropship_start=68.0, t_landing=92.0)
        self.assertTrue(res["available"])
        self.assertEqual([p["key"] for p in res["phases"]], ["waiting", "legend_select", "squad_banner", "dropship"])
        self.assertEqual(res["pick_order"], [])

        # 开局晚录运输机小于 5 秒时诚实降级
        late = rpg.detect_pregame_phases(probe_frames, t_dropship_start=2.0, t_landing=25.0)
        self.assertFalse(late["available"])

    def test_panel_replay_roster_enrichment_from_sqlite(self):
        from contextlib import closing
        from unittest import mock
        import panel_replay_routes as prr
        import storage

        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "evo_test.db"
            with closing(storage.connect(db_file)) as conn:
                cur = conn.execute(
                    "INSERT INTO matches (legend, map, mode, placement, kills, damage, player_name) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ("恶灵", "电力区域", "排位", 3, 4, 920, "TestSelf"),
                )
                mid = int(cur.lastrowid)
                conn.executemany(
                    "INSERT INTO teammates (match_id, slot, name, legend) VALUES (?, ?, ?, ?)",
                    [
                        (mid, "left", "MateAlpha", "班加罗尔"),
                        (mid, "right", "MateBeta", "寻血猎犬"),
                    ],
                )
                conn.commit()

            with mock.patch.object(prr, "db_path", lambda: db_file):
                roster = prr._match_roster_for_match_id(mid)
                self.assertIsNotNone(roster)
                assert roster is not None
                self.assertEqual(roster["id"], mid)
                self.assertEqual(roster["legend"], "wraith")
                self.assertEqual(len(roster["teammates"]), 2)

                enriched = prr._enrich_replay_match_roster(
                    {"sealed": True, "match": {"id": mid, "map": "电力区域"}}
                )
                assert enriched is not None
                mates = enriched["match"]["teammates"]
                self.assertEqual(len(mates), 2)
                self.assertEqual([m["slot"] for m in mates], [1, 2])
                self.assertEqual([m["name"] for m in mates], ["MateAlpha", "MateBeta"])
                self.assertEqual([m["legend"] for m in mates], ["bangalore", "bloodhound"])
                self.assertEqual([m["legend_zh"] for m in mates], ["班加罗尔", "寻血猎犬"])
                self.assertTrue(all(str(m["icon"] or "").startswith("/static/legends/") for m in mates))

    def test_master_ring_clock_1anchor_and_ltm_fallback(self):
        import replay_telemetry as rt

        # 构造匹配现网大逃杀缩圈预设的连续观测帧
        def _make_ring_ticks(r2_shift: float = 0.0) -> list[dict[str, object]]:
            ticks: list[dict[str, object]] = []
            # 第一圈等待 180 秒 零点 180
            for t in (20.0, 24.0, 100.0, 104.0, 170.0, 174.0):
                ticks.append({
                    "t": t,
                    "segment_id": 0,
                    "ring_phase": 1,
                    "ring_closing": False,
                    "ring_clock_sec": int(round(180.0 - t)),
                    "minimap_state": "ok",
                })
            # 第一圈收缩 264 秒 零点 444
            for t in (200.0, 204.0, 320.0, 324.0, 430.0, 434.0):
                ticks.append({
                    "t": t,
                    "segment_id": 0,
                    "ring_phase": 1,
                    "ring_closing": True,
                    "ring_clock_sec": int(round(444.0 - t)),
                    "minimap_state": "ok",
                })
            # 第二圈等待 124 秒 偏移量用于模拟限时模式
            r2_zero = 568.0 + r2_shift
            for t in (460.0, 464.0, 520.0, 524.0):
                ticks.append({
                    "t": t,
                    "segment_id": 0,
                    "ring_phase": 2,
                    "ring_closing": False,
                    "ring_clock_sec": int(round(r2_zero - t)),
                    "minimap_state": "ok",
                })
            return ticks

        segs = [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 560.0}]
        payload_br = rt.build_replay_payload(raw_ticks=_make_ring_ticks(0.0), segments=segs)
        tl_br = payload_br["ring_timeline"]
        self.assertTrue(len(tl_br) > 0)
        self.assertTrue(all(seg["anchored"] for seg in tl_br))

        # 第二圈等待整体平移二十五秒后必须回退非锚定观测段
        payload_ltm = rt.build_replay_payload(raw_ticks=_make_ring_ticks(25.0), segments=segs)
        tl_ltm = payload_ltm["ring_timeline"]
        self.assertTrue(len(tl_ltm) > 0)
        self.assertTrue(all(not seg["anchored"] for seg in tl_ltm))

    def test_damage_first_hit_timestamp_backfill_zero_lag(self):
        import replay_telemetry as rt

        raw_ticks = [
            {"t": 0.0, "segment_id": 0, "damage": 0, "kills": 0, "assists": 0, "minimap_state": "ok"},
            {"t": 2.0, "segment_id": 0, "damage": 88, "kills": 0, "assists": 0, "minimap_state": "ok"},
            {"t": 4.0, "segment_id": 0, "damage": 88, "kills": 0, "assists": 0, "minimap_state": "ok"},
            {"t": 6.0, "segment_id": 0, "damage": 176, "kills": 0, "assists": 0, "minimap_state": "ok"},
            {"t": 8.0, "segment_id": 0, "damage": 176, "kills": 0, "assists": 0, "minimap_state": "ok"},
        ]
        segs = [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 10.0}]
        payload = rt.build_replay_payload(raw_ticks=raw_ticks, segments=segs)
        self.assertTrue(len(payload["fights"]) >= 1)
        self.assertEqual(payload["fights"][0]["t_start"], 2.0)
        self.assertEqual(payload["samples"][1]["damage"], 88)

    def test_spectate_top_right_spec_zero_alive_offset_and_report_tooltips(self):
        import replay_crops as rc
        import replay_report as rr

        boxes = rc.compute_video_roi_boxes(1920, 1080, game_ratio=4.0 / 3.0)
        self.assertIn("top_right_spec", boxes)
        tx0, ty0, tx1, ty1 = boxes["top_right"]
        sx0, sy0, sx1, sy1 = boxes["top_right_spec"]
        self.assertEqual(rc.SPECTATE_TOP_HUD_DY_1080, 48)
        self.assertEqual(ty0, 34)
        self.assertEqual(sy0 - ty0, rc.SPECTATE_TOP_HUD_DY_1080)
        self.assertEqual(sx1 - sx0, tx1 - tx0)
        self.assertEqual(sy1 - sy0, ty1 - ty0)

        # 构造三场合成复盘验证折线图悬浮提示契约
        entries = []
        for idx, (place, dmg, kills, ts) in enumerate(
            [
                (2, 620, 2, "2026-12-25T20:00:00"),
                (5, 480, 1, "2026-12-26T20:00:00"),
                (1, 890, 4, "2026-12-27T20:00:00"),
            ],
            1,
        ):
            entries.append({
                "key": f"video:2026-12/tip{idx}",
                "source_kind": "video",
                "video_id": f"2026-12/tip{idx}",
                "match_id": idx,
                "title": "恶灵",
                "when": ts[5:16].replace("T", " "),
                "sort_ts": ts,
                "map_slug": "e_district",
                "map_label": "电力区域",
                "legend": "恶灵",
                "duration": 420.0,
                "source": "offline_video",
                "analysis_revision": ra.ANALYSIS_REVISION,
                "vitals_scope": "full_3p_shields",
                "has_trajectory": True,
                "replay": {
                    "schema_version": 1,
                    "analysis_revision": ra.ANALYSIS_REVISION,
                    "sealed": True,
                    "source": "offline_video",
                    "ended_at": ts,
                    "duration": 420.0,
                    "map_slug": "e_district",
                    "map_label": "电力区域",
                    "match": {"map": "电力区域", "legend_zh": "恶灵", "placement": place},
                    "summary": {
                        "final_damage": dmg,
                        "final_kills": kills,
                        "fights_count": 1,
                        "has_trajectory": True,
                        "overall_trade_ratio": 1.5,
                    },
                    "segments": [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": 420.0}],
                    "events": [],
                    "weapon_holds": [],
                    "fights": [{
                        "fight_id": 1,
                        "segment_id": 0,
                        "t_start": 120.0,
                        "t_last": 135.0,
                        "total_damage": dmg // 2,
                        "damage_taken": 120,
                        "kills_gained": kills,
                        "primary_weapon": "flatline",
                        "primary_weapon_label": "flatline",
                    }],
                    "ring_decisions": [],
                    "pressure": {"squad_vitals_scope": "full_3p_shields", "episodes": [], "armor_swap_events": []},
                },
            })

        rep = rr.build_multi_match_report(entries, limit=10)
        html_txt = rr.render_report_html(rep)
        for token in ("rrep-crosshair", "rrep-hit", "data-head", "data-lines", "rrep-tooltip"):
            self.assertIn(token, html_txt)

    def test_close_range_teammate_and_purified_out_of_range(self):
        import inmatch_micro_hud as imh
        import minimap_vo as mvo
        from replay_vision.atlas import MapTrackPoint

        # 合成九十六像素小地图 中心放置自身白标 前方五像素放置亮绿队友点
        mm = np.full((96, 96, 3), 40, dtype=np.uint8)
        mm[46:49, 46:49] = (255, 255, 255)
        mm[41:44, 46:49] = (0, 255, 0)
        blobs = imh.extract_minimap_teammate_blobs_96(mm, is_rot=False)
        self.assertTrue(len(blobs) >= 1)
        self.assertTrue(any((not b.clamped) and abs(b.dy_px) <= 8.0 and abs(b.dx_px) <= 4.0 for b in blobs))

        # 验证两秒步长五帧并行队友在已知色相下可正常保留
        track_pts = []
        vo_steps = []
        blobs_walk = []
        for i in range(5):
            t_val = float(i * 2.0)
            track_pts.append(
                MapTrackPoint(
                    t=t_val,
                    segment_id=0,
                    minimap_xy=(0.5 + i * 0.004, 0.5),
                    minimap_conf=0.95,
                    minimap_state="ok",
                )
            )
            vo_steps.append(
                mvo.VoStep(
                    t=t_val,
                    segment_id=0,
                    dx_px=0.0,
                    dy_px=0.0,
                    cum_x_px=0.0,
                    cum_y_px=0.0,
                    method="lk",
                    state="ok",
                    confidence=0.95,
                    inliers=20,
                    psr=10.0,
                    dt=2.0,
                    heading_deg=0.0,
                    minimap_rotate=False,
                )
            )
            blobs_walk.append([
                imh.MinimapBlob(dx_px=0.0, dy_px=-6.0, b=0, g=255, r=0, clamped=False, score=60),
            ])
        spread_walk = imh.solve_teammate_spread_timeline(
            blobs_walk,
            track_pts,
            vo_steps,
            mate_hues_deg=[120.0],
            minimap_rotate=False,
        )
        self.assertEqual(len(spread_walk), 5)
        self.assertTrue(all(p.tracked_mates >= 1 for p in spread_walk))

        # 队友已标记阵亡时边缘同色钳制点不得计入超距人数
        clamped_blobs = [[
            imh.MinimapBlob(dx_px=42.0, dy_px=float(i - 2) * 2.0, b=0, g=255, r=0, clamped=True, score=60),
        ] for i in range(5)]
        dead_vitals = [
            imh.SquadVitalsTick(
                t=float(i * 2.0),
                segment_id=0,
                self_hp=100,
                self_shield=50,
                shield_tier=2,
                mate1_hue=120.0,
                mate1_state="dead",
            )
            for i in range(5)
        ]
        alive_vitals = [
            imh.SquadVitalsTick(
                t=float(i * 2.0),
                segment_id=0,
                self_hp=100,
                self_shield=50,
                shield_tier=2,
                mate1_hue=120.0,
                mate1_state="alive",
            )
            for i in range(5)
        ]
        spread_dead = imh.solve_teammate_spread_timeline(
            clamped_blobs,
            track_pts,
            vo_steps,
            mate_hues_deg=[120.0],
            vitals_ticks=dead_vitals,
            minimap_rotate=False,
        )
        spread_alive = imh.solve_teammate_spread_timeline(
            clamped_blobs,
            track_pts,
            vo_steps,
            mate_hues_deg=[120.0],
            vitals_ticks=alive_vitals,
            minimap_rotate=False,
        )
        self.assertTrue(all(p.out_of_range_count == 0 for p in spread_dead))
        self.assertTrue(all(p.out_of_range_count == 1 for p in spread_alive))

    def test_replay_teammates_crcb_roundtrip(self):
        """校验四十八像素色度编码与九十六像素亮度还原色相误差"""
        import cv2
        import replay_teammates as rt
        from inmatch_micro_hud import _hue_dist_deg

        # 构造含亮绿与橙色色标的九十六像素彩色小地图
        mm = np.full((96, 96, 3), 40, dtype=np.uint8)
        mm[20:26, 20:26] = (0, 255, 0)
        mm[60:66, 60:66] = (0, 165, 255)
        crcb = rt.encode_minimap_crcb_48(mm)
        self.assertIsNotNone(crcb)
        assert crcb is not None
        self.assertEqual(crcb.shape, (48, 48, 2))
        self.assertEqual(crcb.dtype, np.uint8)
        self.assertEqual(crcb.nbytes, 4608)

        # 仅保留九十六像素灰度亮度通道并结合色度缓存还原
        y_96 = cv2.cvtColor(mm, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        rec = rt.reconstruct_bgr_96_from_y_crcb(y_96, crcb)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec.shape, (96, 96, 3))
        self.assertEqual(rec.dtype, np.uint8)

        hsv_orig = cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.float32) * 2.0
        hsv_rec = cv2.cvtColor(rec, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.float32) * 2.0
        orig_green = float(np.median(hsv_orig[22:24, 22:24]))
        rec_green = float(np.median(hsv_rec[22:24, 22:24]))
        orig_orange = float(np.median(hsv_orig[62:64, 62:64]))
        rec_orange = float(np.median(hsv_rec[62:64, 62:64]))
        self.assertLessEqual(_hue_dist_deg(orig_green, rec_green), 8.0)
        self.assertLessEqual(_hue_dist_deg(orig_orange, rec_orange), 8.0)

    def test_replay_teammates_dual_filter_rejects_terrain_storm_beacon_keeps_close(self):
        """校验双差分过滤三类干扰物并保留近距离队友箭头"""
        import replay_teammates as rt

        atlas = np.full((96, 96, 3), 38, dtype=np.uint8)
        # 静态高亮霓虹地形在底图与小地图保持一致
        atlas[14:20, 14:20] = (0, 255, 180)
        mm = atlas.copy()
        # 大面积橙色毒雾区域面积超过六百像素
        mm[50:95, 50:95] = (0, 140, 255)
        # 七乘七绿色重生信标镂空后面积恰好三十六像素
        beacon = np.ones((7, 7), dtype=bool)
        beacon[0, 0] = False
        beacon[0, 6] = False
        beacon[6, 0] = False
        beacon[6, 6] = False
        beacon[0, 1] = False
        beacon[0, 5] = False
        beacon[1, 0] = False
        beacon[1, 6] = False
        beacon[5, 0] = False
        beacon[5, 6] = False
        beacon[6, 1] = False
        beacon[6, 5] = False
        beacon[3, 3] = False
        self.assertEqual(int(beacon.sum()), 36)
        mm[12:19, 65:72][beacon] = (0, 255, 0)
        # 近距离紧凑队友箭头中心位于负一点五与负二点五偏移
        mm[44:47, 45:48] = (0, 255, 0)

        interior, clamped = rt.extract_teammate_candidates_atlas_96(
            mm,
            atlas,
            eff_hues=[120.0],
            eff_hue_origins=[0],
            is_rot=False,
        )
        self.assertEqual(len(clamped), 0)
        self.assertEqual(len(interior), 1)
        cand = interior[0]
        self.assertEqual(cand["slot"], 0)
        self.assertAlmostEqual(cand["dx"], -1.5, delta=1.0)
        self.assertAlmostEqual(cand["dy"], -2.5, delta=1.0)

    def test_replay_teammates_kalman_slot_identity_occlusion_knocked_dead(self):
        """校验双槽位身份保持 遮挡预测 倒地冻结与阵亡剔除"""
        import inmatch_micro_hud as imh
        import minimap_vo as mvo
        import replay_teammates as rt
        from replay_vision.atlas import MapTrackPoint

        atlas = np.full((512, 512, 3), 36, dtype=np.uint8)
        map_calib = {"span_meters": 2288.84, "minimap_sz4k_tiers": [664, 830]}
        n_frames = 17
        frames: list[np.ndarray] = []
        track_pts: list[MapTrackPoint] = []
        vo_steps: list[mvo.VoStep] = []
        vitals_ticks: list[imh.SquadVitalsTick] = []

        for i in range(n_frames):
            t_val = float(i)
            mm = np.full((96, 96, 3), 36, dtype=np.uint8)
            s0_state = "alive"
            s1_state = "alive"

            # 槽位零前五帧平滑移动 中间遮挡六帧 后段倒地保持
            if i <= 4:
                x0 = 37 + i
                y0 = 37
                mm[y0 - 1 : y0 + 2, x0 - 1 : x0 + 2] = (0, 255, 0)
            elif 11 <= i <= 14:
                x0 = 42
                y0 = 37
                mm[y0 - 1 : y0 + 2, x0 - 1 : x0 + 2] = (0, 255, 0)
                if i >= 13:
                    s0_state = "knocked"
            elif i >= 15:
                s0_state = "knocked"

            # 槽位一前十一帧移动 第十一帧起阵亡并放置边缘琥珀色干扰
            if i <= 10:
                x1 = 60
                y1 = 36 + i
                mm[y1 - 1 : y1 + 2, x1 - 1 : x1 + 2] = (0, 128, 255)
            else:
                s1_state = "dead"
                mm[36:39, 89:92] = (0, 128, 255)

            frames.append(mm)
            track_pts.append(
                MapTrackPoint(
                    t=t_val,
                    segment_id=0,
                    minimap_xy=(0.5, 0.5),
                    minimap_conf=0.95,
                    minimap_state="ok",
                )
            )
            vo_steps.append(
                mvo.VoStep(
                    t=t_val,
                    segment_id=0,
                    dx_px=0.0,
                    dy_px=0.0,
                    cum_x_px=0.0,
                    cum_y_px=0.0,
                    method="lk",
                    state="ok",
                    confidence=0.95,
                    inliers=20,
                    psr=10.0,
                    dt=1.0,
                    heading_deg=0.0,
                    minimap_rotate=False,
                )
            )
            vitals_ticks.append(
                imh.SquadVitalsTick(
                    t=t_val,
                    segment_id=0,
                    self_hp=100,
                    self_shield=50,
                    shield_tier=2,
                    mate1_hue=120.0,
                    mate2_hue=30.0,
                    mate1_state=s0_state,
                    mate2_state=s1_state,
                )
            )

        pts, slot_hues = rt.solve_teammate_tracks_atlas(
            frames,
            track_pts,
            vo_steps,
            map_calib,
            map_atlas_bgr=atlas,
            vitals_ticks=vitals_ticks,
            minimap_rotate=False,
        )
        self.assertEqual(len(pts), n_frames)
        self.assertIsNotNone(slot_hues[0])
        self.assertIsNotNone(slot_hues[1])

        # 双队友同时可见时保持独立槽位编号
        for i in range(5):
            slots_map = {m.slot: m for m in pts[i].mates}
            self.assertEqual(set(slots_map.keys()), {0, 1})
            self.assertEqual(slots_map[0].state, "live")
            self.assertEqual(slots_map[1].state, "live")

        # 四秒内遮挡使用卡尔曼外推 超过四秒后转入丢锁保持
        for i in (5, 6, 7, 8):
            slots_map = {m.slot: m for m in pts[i].mates}
            self.assertIn(0, slots_map)
            self.assertEqual(slots_map[0].state, "estimated")
            self.assertEqual(slots_map[0].source, "kalman")
        for i in (9, 10):
            slots_map = {m.slot: m for m in pts[i].mates}
            self.assertIn(0, slots_map)
            self.assertEqual(slots_map[0].state, "lost_hold")
            self.assertEqual(slots_map[0].source, "hold")
            self.assertIsNone(slots_map[0].dist_m)

        # 槽位零倒地遮挡期间冻结在最后位置且状态为倒地
        s0_14 = {m.slot: m for m in pts[14].mates}[0]
        s0_15 = {m.slot: m for m in pts[15].mates}[0]
        s0_16 = {m.slot: m for m in pts[16].mates}[0]
        self.assertEqual(s0_15.state, "knocked")
        self.assertEqual(s0_16.state, "knocked")
        self.assertEqual(s0_15.xy, s0_16.xy)
        self.assertAlmostEqual(s0_15.xy[0], s0_14.xy[0], delta=0.002)
        self.assertAlmostEqual(s0_15.xy[1], s0_14.xy[1], delta=0.002)

        # 槽位一阵亡后不得出现在存活列表与超距方位列表中并记录阵亡槽位
        for i in range(11, n_frames):
            self.assertIn(1, pts[i].dead_slots)
            self.assertNotIn(1, {m.slot for m in pts[i].mates})
            self.assertNotIn(1, {o.slot for o in pts[i].oor_slots})

    def test_replay_teammates_oor_bearing_and_static_border_rejection(self):
        """校验东北边缘超距方位角解算与屏幕静态伪影剔除"""
        import inmatch_micro_hud as imh
        import minimap_vo as mvo
        import replay_teammates as rt
        from replay_vision.atlas import MapTrackPoint

        atlas = np.full((512, 512, 3), 36, dtype=np.uint8)
        map_calib = {"span_meters": 2288.84, "minimap_sz4k_tiers": [664, 830]}
        n_frames = 5
        frames: list[np.ndarray] = []
        vo_steps: list[mvo.VoStep] = []
        vitals_ticks: list[imh.SquadVitalsTick] = []
        pts_static: list[MapTrackPoint] = []
        pts_moving: list[MapTrackPoint] = []

        for i in range(n_frames):
            t_val = float(i)
            mm = np.full((96, 96, 3), 36, dtype=np.uint8)
            # 东北角边缘放置三乘三亮绿钳制箭头 方位角约四十五度
            mm[4:7, 89:92] = (0, 255, 0)
            frames.append(mm)
            vo_steps.append(
                mvo.VoStep(
                    t=t_val,
                    segment_id=0,
                    dx_px=0.0,
                    dy_px=0.0,
                    cum_x_px=0.0,
                    cum_y_px=0.0,
                    method="lk",
                    state="ok",
                    confidence=0.95,
                    inliers=20,
                    psr=10.0,
                    dt=1.0,
                    heading_deg=0.0,
                    minimap_rotate=False,
                )
            )
            vitals_ticks.append(
                imh.SquadVitalsTick(
                    t=t_val,
                    segment_id=0,
                    self_hp=100,
                    self_shield=50,
                    shield_tier=2,
                    mate1_hue=120.0,
                    mate1_state="alive",
                )
            )
            pts_static.append(
                MapTrackPoint(
                    t=t_val,
                    segment_id=0,
                    minimap_xy=(0.5, 0.5),
                    minimap_conf=0.95,
                    minimap_state="ok",
                )
            )
            pts_moving.append(
                MapTrackPoint(
                    t=t_val,
                    segment_id=0,
                    minimap_xy=(0.5 + i * 0.004, 0.5),
                    minimap_conf=0.95,
                    minimap_state="ok",
                )
            )

        res_valid, _ = rt.solve_teammate_tracks_atlas(
            frames,
            pts_static,
            vo_steps,
            map_calib,
            map_atlas_bgr=atlas,
            vitals_ticks=vitals_ticks,
            minimap_rotate=False,
        )
        self.assertTrue(len(res_valid) == n_frames)
        self.assertTrue(all(len(p.oor_slots) == 1 for p in res_valid))
        for p in res_valid:
            oor = p.oor_slots[0]
            self.assertEqual(oor.slot, 0)
            self.assertAlmostEqual(oor.bearing_deg, 45.0, delta=3.0)

        # 玩家位移超过二十五米且边缘像素纹丝不动时判定为静态伪影
        res_rejected, _ = rt.solve_teammate_tracks_atlas(
            frames,
            pts_moving,
            vo_steps,
            map_calib,
            map_atlas_bgr=atlas,
            vitals_ticks=vitals_ticks,
            minimap_rotate=False,
        )
        self.assertTrue(all(len(p.oor_slots) == 0 for p in res_rejected))

    def test_replay_teammates_fullmap_calibration_and_telemetry_schema(self):
        """校验大地图校准 色度回退与遥测版本号字段结构"""
        import cv2
        import inmatch_micro_hud as imh
        import minimap_vo as mvo
        import replay_io as rio
        import replay_teammates as rt
        import replay_telemetry as rtel
        from replay_vision.atlas import MapTrackPoint

        self.assertEqual(rio.ANALYSIS_REVISION, 6)
        self.assertEqual(rtel.ANALYSIS_REVISION, 6)

        atlas = np.full((512, 512, 3), 36, dtype=np.uint8)
        map_calib = {"span_meters": 2288.84, "minimap_sz4k_tiers": [664, 830]}
        npp = (830.0 / 4096.0) / 96.0
        n_frames = 6
        frames_bgr: list[np.ndarray] = []
        frames_y: list[np.ndarray] = []
        frames_crcb: list[np.ndarray] = []
        track_pts: list[MapTrackPoint] = []
        vo_steps: list[mvo.VoStep] = []
        vitals_ticks: list[imh.SquadVitalsTick] = []

        for i in range(n_frames):
            t_val = float(i)
            mm = np.full((96, 96, 3), 36, dtype=np.uint8)
            x0 = 37 + i
            y0 = 37
            mm[y0 - 1 : y0 + 2, x0 - 1 : x0 + 2] = (0, 255, 0)
            # 东北边缘放置琥珀色超距队友箭头用于校验方位字段
            mm[4:7, 89:92] = (0, 128, 255)
            frames_bgr.append(mm)
            frames_y.append(cv2.cvtColor(mm, cv2.COLOR_BGR2YCrCb)[:, :, 0])
            crcb = rt.encode_minimap_crcb_48(mm)
            assert crcb is not None
            frames_crcb.append(crcb)
            track_pts.append(
                MapTrackPoint(
                    t=t_val,
                    segment_id=0,
                    minimap_xy=(0.5, 0.5),
                    minimap_conf=0.95,
                    minimap_state="ok",
                )
            )
            vo_steps.append(
                mvo.VoStep(
                    t=t_val,
                    segment_id=0,
                    dx_px=0.0,
                    dy_px=0.0,
                    cum_x_px=0.0,
                    cum_y_px=0.0,
                    method="lk",
                    state="ok",
                    confidence=0.95,
                    inliers=20,
                    psr=10.0,
                    dt=1.0,
                    heading_deg=0.0,
                    minimap_rotate=False,
                )
            )
            vitals_ticks.append(
                imh.SquadVitalsTick(
                    t=t_val,
                    segment_id=0,
                    self_hp=100,
                    self_shield=50,
                    shield_tier=2,
                    mate1_hue=120.0,
                    mate2_hue=30.0,
                    mate1_state="alive",
                    mate2_state="alive",
                    valid=True,
                )
            )

        fm_wx = 0.5 + (39.0 - 47.5) * npp
        fm_wy = 0.5 + (37.0 - 47.5) * npp
        fullmap_anchors = [{
            "t": 2.0,
            "segment_id": 0,
            "is_spectating": False,
            "teammates_xy": [(fm_wx, fm_wy)],
            "teammates_hues_deg": [120.0],
        }]

        res_bgr = rtel.synthesize_micro_hud_analytics(
            vitals_ticks=vitals_ticks,
            fused_objs=track_pts,
            vo_steps=vo_steps,
            atlas_ref=atlas,
            map_calib=map_calib,
            minimap_rotate=False,
            frames_bgr_96=frames_bgr,
            fullmap_anchors=fullmap_anchors,
        )
        sp_bgr = res_bgr["squad_spread"]
        self.assertIsInstance(sp_bgr, dict)
        self.assertIn("slot_hues_deg", sp_bgr)
        self.assertAlmostEqual(sp_bgr["slot_hues_deg"][0], 120.0, delta=5.0)
        pts_bgr = sp_bgr["points"]
        self.assertTrue(len(pts_bgr) == n_frames)
        for p in pts_bgr:
            self.assertIn("mates", p)
            self.assertIn("oor_slots", p)
            self.assertIn("mates_xy", p)
            self.assertEqual(len(p["mates_xy"]), len(p["mates"]))
            self.assertEqual(p["oor_slots"][0]["slot"], 1)
        pt_t2 = next(p for p in pts_bgr if p["t"] == 2.0)
        self.assertEqual(pt_t2["mates"][0]["source"], "fullmap")

        # 仅传入灰度亮度与四十八像素色度缓存时输出结构一致
        res_crcb = rtel.synthesize_micro_hud_analytics(
            vitals_ticks=vitals_ticks,
            fused_objs=track_pts,
            vo_steps=vo_steps,
            atlas_ref=atlas,
            map_calib=map_calib,
            minimap_rotate=False,
            frames_96=frames_y,
            frames_crcb_48=frames_crcb,
            fullmap_anchors=fullmap_anchors,
        )
        sp_crcb = res_crcb["squad_spread"]
        self.assertIsInstance(sp_crcb, dict)
        self.assertIn("slot_hues_deg", sp_crcb)
        self.assertTrue(len(sp_crcb["points"]) == n_frames)
        for p in sp_crcb["points"]:
            self.assertIn("mates", p)
            self.assertIn("oor_slots", p)
            self.assertIn("mates_xy", p)

    def test_replay_teammates_static_scr_exempts_close_range(self):
        """校验外圈静态水印剔除且豁免近身跟跑观测"""
        import replay_teammates as rt
        from replay_vision.atlas import MapTrackPoint

        span_m = 2288.84
        n_frames = 10
        track_pts: list[MapTrackPoint] = []
        per_frame_obs: list[list[dict[str, object]]] = []

        # 构造玩家位移超过六十米的十帧近身与外圈水印序列
        for i in range(n_frames):
            px = 0.30 + 0.004 * i
            py = 0.50
            track_pts.append(
                MapTrackPoint(
                    t=float(i),
                    segment_id=0,
                    minimap_xy=(px, py),
                    minimap_conf=0.95,
                    minimap_state="ok",
                )
            )
            per_frame_obs.append(
                [
                    {
                        "slot": 0,
                        "dx": 4.0,
                        "dy": -3.0,
                        "r_px": 5.0,
                        "fi": i,
                        "t": float(i),
                    },
                    {
                        "slot": 0,
                        "dx": 30.0,
                        "dy": -30.0,
                        "r_px": 42.426,
                        "fi": i,
                        "t": float(i),
                    },
                ]
            )

        rt._filter_static_screen_watermarks(per_frame_obs, track_pts, span_m)

        # 全部近身观测保留且外圈重复水印被清除
        for obs in per_frame_obs:
            self.assertEqual(len(obs), 1)
            self.assertEqual(float(obs[0]["dx"]), 4.0)
            self.assertEqual(float(obs[0]["dy"]), -3.0)
            self.assertLess(float(obs[0]["r_px"]), 14.0)

    def test_replay_teammates_p2_hysteresis_center_guard_and_coast(self):
        """校验热图中心守卫 双帧滞回 续接滑行与缺失回退"""
        import inmatch_micro_hud as imh
        import minimap_vo as mvo
        import replay_teammates as rt
        from replay_vision.atlas import MapTrackPoint
        from replay_vision.teammate_heatmap import TeammateHeatmapInferencer

        # 构造轻量模拟推理器按时间戳返回预设候选峰值
        class _MockHeatmapInferencer(TeammateHeatmapInferencer):
            def __init__(self, script: list[dict[int, list[dict[str, float]]]]) -> None:
                self._script = script
                self._idx = 0
                self._thresholds = {
                    "t_birth": 0.42,
                    "t_birth_2f": 0.32,
                    "t_keep": 0.18,
                    "ctr_birth_margin": 0.20,
                }

            @property
            def available(self) -> bool:
                return True

            def predict_frame(
                self,
                mm_bgr_96,
                atlas_bgr_96,
                mate1_hue_deg,
                mate2_hue_deg,
                *,
                is_rot=False,
                min_prob=None,
                dead_slots=(),
                max_k=3,
            ):
                cur = self._script[self._idx]
                self._idx += 1
                return cur

        times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.5]
        script: list[dict[int, list[dict[str, float]]]] = [
            {0: [{"slot": 0, "dx": 4.0, "dy": 0.0, "r_px": 4.0, "prob": 0.50}]},
            {0: [{"slot": 0, "dx": 4.0, "dy": 0.0, "r_px": 4.0, "prob": 0.50}]},
            {0: [{"slot": 0, "dx": 7.5, "dy": 0.0, "r_px": 7.5, "prob": 0.35}]},
            {0: [{"slot": 0, "dx": 7.5, "dy": 0.0, "r_px": 7.5, "prob": 0.35}]},
            {0: [{"slot": 0, "dx": 7.5, "dy": 0.0, "r_px": 7.5, "prob": 0.55}]},
            {0: [{"slot": 0, "dx": 7.5, "dy": 0.0, "r_px": 7.5, "prob": 0.55}]},
            {0: [{"slot": 0, "dx": 5.0, "dy": 0.0, "r_px": 5.0, "prob": 0.22}]},
            {},
            {},
        ]

        atlas = np.full((512, 512, 3), 36, dtype=np.uint8)
        map_calib = {"span_meters": 2288.84, "minimap_sz4k_tiers": [664, 830]}
        frames_bgr: list[np.ndarray] = []
        track_pts: list[MapTrackPoint] = []
        vo_steps: list[mvo.VoStep] = []
        vitals_ticks: list[imh.SquadVitalsTick] = []

        for t_val in times:
            frames_bgr.append(np.full((96, 96, 3), 36, dtype=np.uint8))
            track_pts.append(
                MapTrackPoint(
                    t=t_val,
                    segment_id=0,
                    minimap_xy=(0.5, 0.5),
                    minimap_conf=0.95,
                    minimap_state="ok",
                )
            )
            vo_steps.append(
                mvo.VoStep(
                    t=t_val,
                    segment_id=0,
                    dx_px=0.0,
                    dy_px=0.0,
                    cum_x_px=0.0,
                    cum_y_px=0.0,
                    method="lk",
                    state="ok",
                    confidence=0.95,
                    inliers=20,
                    psr=10.0,
                    dt=1.0,
                    heading_deg=0.0,
                    minimap_rotate=False,
                )
            )
            vitals_ticks.append(
                imh.SquadVitalsTick(
                    t=t_val,
                    segment_id=0,
                    self_hp=100,
                    self_shield=50,
                    shield_tier=2,
                    mate1_hue=120.0,
                    mate2_hue=30.0,
                    mate1_state="alive",
                    mate2_state="alive",
                    valid=True,
                )
            )

        out_pts, _ = rt.solve_teammate_tracks_atlas(
            frames_bgr,
            track_pts,
            vo_steps,
            map_calib,
            map_atlas_bgr=atlas,
            vitals_ticks=vitals_ticks,
            minimap_rotate=False,
            heatmap_inferencer=_MockHeatmapInferencer(script),
        )
        by_t = {p.t: p for p in out_pts}

        # 中心区半置信峰值连续两帧均被守卫拒绝
        self.assertEqual(by_t[0.0].tracked_mates, 0)
        self.assertEqual(by_t[1.0].tracked_mates, 0)

        # 外圈连续两帧触发双帧诞生并锁定热图轨迹
        self.assertEqual(by_t[2.0].tracked_mates, 0)
        self.assertEqual(by_t[3.0].tracked_mates, 1)
        self.assertEqual(by_t[3.0].mates[0].source, "heatmap_p2")
        self.assertEqual(by_t[3.0].mates[0].state, "live")
        self.assertEqual(by_t[4.0].mates[0].source, "heatmap_p2")
        self.assertEqual(by_t[5.0].mates[0].source, "heatmap_p2")

        # 稳定锁定后低置信近身峰平滑续接轨迹
        self.assertEqual(by_t[6.0].tracked_mates, 1)
        self.assertEqual(by_t[6.0].mates[0].source, "heatmap_p2")
        self.assertEqual(by_t[6.0].mates[0].state, "live")

        # 短时遮挡滑行估测 超二点二秒后停止滑行
        self.assertEqual(by_t[7.0].tracked_mates, 1)
        self.assertEqual(by_t[7.0].mates[0].state, "estimated")
        self.assertEqual(by_t[7.0].mates[0].source, "kalman")
        self.assertEqual(by_t[8.5].tracked_mates, 0)

        # 缺失权重推理器不可用并无缝回退纯视觉解算
        missing_inf = TeammateHeatmapInferencer(model_path="nonexistent_file.onnx", strict=False)
        self.assertIs(missing_inf.available, False)
        out_fallback, _ = rt.solve_teammate_tracks_atlas(
            frames_bgr,
            track_pts,
            vo_steps,
            map_calib,
            map_atlas_bgr=atlas,
            vitals_ticks=vitals_ticks,
            minimap_rotate=False,
            heatmap_inferencer=missing_inf,
        )
        self.assertEqual(len(out_fallback), len(times))
        self.assertTrue(all(m.source != "heatmap_p2" for p in out_fallback for m in p.mates))

    def test_replay_teammates_static_world_icon_purge_and_gps_tunnel(self):
        """校验世界静态图标剔除与队友短时缺失双向隧道平滑桥接"""
        import replay_teammates as rt
        from replay_vision.atlas import MapTrackPoint

        span_m = 2288.84
        n_frames = 12
        track_pts = [
            MapTrackPoint(
                t=float(i * 2.0),
                segment_id=0,
                minimap_xy=(0.20 + i * 0.002, 0.54),
                minimap_conf=0.95,
                minimap_state="locked",
            )
            for i in range(n_frames)
        ]
        mate_states = [("alive", "alive")] * n_frames
        # 构造连续二十二秒冻结在同一世界坐标的静态进化收割机与持续移动的真实队友
        raw_obs = []
        for i in range(n_frames):
            t_val = float(i * 2.0)
            raw_obs.append(
                [
                    {
                        "slot": 0,
                        "dx": -16.0,
                        "dy": 16.0,
                        "wx": 0.179 + (0.0005 if i % 2 else -0.0005),
                        "wy": 0.587,
                        "dist_m": 110.0,
                        "fi": i,
                        "t": t_val,
                        "prob": 0.65,
                    },
                    {
                        "slot": 0,
                        "dx": 14.0,
                        "dy": -4.0,
                        "wx": 0.240 + i * 0.003,
                        "wy": 0.525,
                        "dist_m": 70.0,
                        "fi": i,
                        "t": t_val,
                        "prob": 0.55,
                    },
                ]
            )
        rt._filter_static_world_icons(raw_obs, track_pts, mate_states, [], span_m)
        for i in range(n_frames):
            self.assertEqual(len(raw_obs[i]), 1)
            self.assertGreater(raw_obs[i][0]["wx"], 0.23)

        # 校验同段六秒遮挡通过双向隧道平滑插值且不越界或跨阵亡桥接
        out_pts = []
        for i in range(6):
            t_val = float(i * 2.0)
            if i in (0, 3):
                xy = (0.25, 0.52) if i == 0 else (0.265, 0.52)
                mates = [rt.TeammateSlotFix(slot=0, xy=xy, dist_m=40.0, state="live", source="heatmap_p2")]
            else:
                mates = []
            out_pts.append(
                rt.TeammateTrackPoint(
                    t=t_val,
                    segment_id=0,
                    nearest_mate_m=40.0 if mates else None,
                    max_mate_m=40.0 if mates else None,
                    tracked_mates=len(mates),
                    out_of_range_count=0,
                    mates_xy=[m.xy for m in mates],
                    mates=mates,
                    oor_slots=[],
                )
            )
        bridged = rt._bridge_teammate_gps_tunnels(out_pts, track_pts[:6], mate_states[:6], span_m)
        self.assertEqual(bridged[1].tracked_mates, 1)
        self.assertEqual(bridged[2].tracked_mates, 1)
        self.assertEqual(bridged[1].mates[0].source, "tunnel")
        self.assertEqual(bridged[1].mates[0].state, "estimated")
        self.assertAlmostEqual(bridged[1].mates[0].xy[0], 0.255, delta=1e-4)
        self.assertAlmostEqual(bridged[2].mates[0].xy[0], 0.260, delta=1e-4)
        # 无尾部锚点的帧不得外推
        self.assertEqual(bridged[4].tracked_mates, 0)
        self.assertEqual(bridged[5].tracked_mates, 0)

    def test_replay_teammates_dart160_v2_center_guard_atlas_free_and_fallback(self):
        """校验燕尾标检测器中心三点六像素守卫 无底图推理与三级回退契约"""
        import inmatch_micro_hud as imh
        import minimap_vo as mvo
        import replay_teammates as rt
        from replay_vision.atlas import MapTrackPoint
        from replay_vision.teammate_dart160 import TeammateDart160Inferencer
        from replay_vision.teammate_heatmap import TeammateHeatmapInferencer

        class _MockDart160(TeammateDart160Inferencer):
            def __init__(self, script: list[dict[int, list[dict[str, float]]]]) -> None:
                self._script = script
                self._idx = 0
                self._thresholds = {
                    "t_birth": 0.44,
                    "t_birth_2f": 0.28,
                    "t_keep": 0.15,
                    "ctr_birth_margin": 0.12,
                }

            @property
            def available(self) -> bool:
                return True

            def predict_frame(
                self,
                mm_bgr,
                mate1_hue_deg,
                mate2_hue_deg,
                *,
                is_rot=False,
                heading_deg=None,
                min_prob=None,
                dead_slots=(),
                max_k=5,
                min_valid_bright_frac=0.45,
            ):
                cur = self._script[self._idx]
                self._idx += 1
                return cur

        class _MockHm(TeammateHeatmapInferencer):
            def __init__(self) -> None:
                self._thresholds = {
                    "t_birth": 0.42,
                    "t_birth_2f": 0.32,
                    "t_keep": 0.18,
                    "ctr_birth_margin": 0.20,
                }

            @property
            def available(self) -> bool:
                return True

            def predict_frame(
                self,
                mm_bgr_96,
                atlas_bgr_96,
                mate1_hue_deg,
                mate2_hue_deg,
                *,
                is_rot=False,
                min_prob=None,
                dead_slots=(),
                max_k=3,
            ):
                return {0: [{"slot": 0, "dx": 10.0, "dy": 0.0, "r_px": 10.0, "prob": 0.70}]}

        times = [0.0, 1.0, 2.0]
        # 帧零中心三像素低于零点五六被拦 帧一贴身四点五像素高于零点四四直接放行诞生
        script: list[dict[int, list[dict[str, float]]]] = [
            {0: [{"slot": 0, "dx": 3.0, "dy": 0.0, "r_px": 3.0, "prob": 0.50}]},
            {0: [{"slot": 0, "dx": 4.5, "dy": 0.0, "r_px": 4.5, "prob": 0.50}]},
            {0: [{"slot": 0, "dx": 4.8, "dy": 0.0, "r_px": 4.8, "prob": 0.20}]},
        ]
        map_calib = {"span_meters": 2288.84, "minimap_sz4k_tiers": [664, 830]}
        frames_160 = [np.full((160, 160, 3), 64, dtype=np.uint8) for _ in times]
        frames_96 = [np.full((96, 96, 3), 64, dtype=np.uint8) for _ in times]
        track_pts = [
            MapTrackPoint(t=t_val, segment_id=0, minimap_xy=(0.5, 0.5), minimap_conf=0.95, minimap_state="ok")
            for t_val in times
        ]
        vo_steps = [
            mvo.VoStep(
                t=t_val, segment_id=0, dx_px=0.0, dy_px=0.0, cum_x_px=0.0, cum_y_px=0.0,
                method="lk", state="ok", confidence=0.95, inliers=20, psr=10.0, dt=1.0,
                heading_deg=0.0, minimap_rotate=False,
            )
            for t_val in times
        ]
        vitals = [
            imh.SquadVitalsTick(
                t=t_val, segment_id=0, self_hp=100, self_shield=50, shield_tier=2,
                mate1_hue=72.0, mate2_hue=38.0, mate1_state="alive", mate2_state="alive", valid=True,
            )
            for t_val in times
        ]

        # 无底图状态下仅凭一百六十帧与燕尾标检测器完成解算
        out_v2, _ = rt.solve_teammate_tracks_atlas(
            (),
            track_pts,
            vo_steps,
            map_calib,
            map_atlas_bgr=None,
            vitals_ticks=vitals,
            minimap_rotate=False,
            frames_bgr_160=frames_160,
            dart160_inferencer=_MockDart160(script),
            heatmap_inferencer=False,
        )
        by_t = {p.t: p for p in out_v2}
        self.assertEqual(by_t[0.0].tracked_mates, 0)
        self.assertEqual(by_t[1.0].tracked_mates, 1)
        self.assertEqual(by_t[1.0].mates[0].source, "dart160_v2")
        self.assertEqual(by_t[2.0].tracked_mates, 1)
        self.assertEqual(by_t[2.0].mates[0].source, "dart160_v2")

        # 燕尾标权重缺失时自动回退残差热图检测器
        atlas = np.full((512, 512, 3), 36, dtype=np.uint8)
        missing_v2 = TeammateDart160Inferencer(model_path="missing_dart160.onnx", strict=False)
        self.assertIs(missing_v2.available, False)
        out_fb, _ = rt.solve_teammate_tracks_atlas(
            frames_96,
            track_pts,
            vo_steps,
            map_calib,
            map_atlas_bgr=atlas,
            vitals_ticks=vitals,
            minimap_rotate=False,
            frames_bgr_160=frames_160,
            dart160_inferencer=missing_v2,
            heatmap_inferencer=_MockHm(),
        )
        self.assertEqual(out_fb[0].mates[0].source, "heatmap_p2")

    def test_spectate_gap_bridging_and_frame_ctx_alignment(self):
        """校验观战轨迹短断档桥接 上下文对齐与瞬移禁止桥接"""
        import types
        import replay_trajectory as rtraj

        rng = np.random.default_rng(7)
        base = rng.integers(30, 180, size=(120, 120), dtype=np.uint8)
        mm96 = np.stack([base[12:108, 12:108]] * 3, axis=2)
        mm160 = np.full((160, 160, 3), 64, dtype=np.uint8)
        atlas = np.full((256, 256, 3), 48, dtype=np.uint8)
        map_calib = {"span_meters": 2288.84, "atlas_px4k_per_minimap_px96": 8.64583}

        # 构造短断档 极快位移与瞬移跳变三段测试输入
        ts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 10.0, 11.0, 12.0]
        slots = [
            {
                "t": t_val,
                "has_minimap": True,
                "frame_96": base[12:108, 12:108],
                "mm_bgr_96": mm96,
                "mm_bgr_160": mm160,
                "spectated_legend": "lifeline",
                "legend_zh": "命脉",
                "heading_deg": 10.0 + i * 5.0,
            }
            for i, t_val in enumerate(ts)
        ]

        stub_mod = types.ModuleType("map_register")

        def _mosaic(_frames, _vo, _atlas, _calib, **_kwargs):
            return []

        def _fuse(vo_steps, _anchors, _calib):
            script_by_t = {
                0.0: ((0.500, 0.500), "locked", 0.9),
                1.0: ((0.502, 0.500), "locked", 0.9),
                2.0: (None, "lost", 0.0),
                3.0: (None, "lost", 0.0),
                4.0: (None, "lost", 0.0),
                5.0: ((0.510, 0.500), "locked", 0.9),
                # 四秒内横跳约九十一米 超过十四米每秒不得桥接
                9.0: ((0.550, 0.500), "locked", 0.9),
                10.0: ((0.551, 0.500), "locked", 0.9),
                # 一秒内瞬移零点二零 超过阈值必须切分轨迹
                11.0: ((0.750, 0.500), "locked", 0.9),
                12.0: ((0.751, 0.500), "locked", 0.9),
            }
            out = []
            for st in vo_steps:
                xy, state, conf = script_by_t[float(st.t)]
                out.append(
                    {
                        "t": st.t,
                        "minimap_xy": xy,
                        "minimap_state": state,
                        "minimap_conf": conf,
                    }
                )
            return out

        stub_mod.register_vo_mosaic_to_map = _mosaic
        stub_mod.fuse_vo_and_anchors = _fuse

        ctx_out: dict[int, list[dict[str, object]]] = {}
        tracks, _ = rtraj.build_spectate_tracks(
            slots,
            atlas_ref=atlas,
            map_calib=map_calib,
            minimap_rotate=False,
            mod=stub_mod,
            out_frame_ctx=ctx_out,
        )
        self.assertEqual(len(tracks), 2)
        for tr in tracks:
            tid = tr["track_id"]
            self.assertEqual(len(ctx_out[tid]), len(tr["points"]))
            self.assertEqual(
                [round(float(c["t"]), 3) for c in ctx_out[tid]],
                [round(float(p["t"]), 3) for p in tr["points"]],
            )

        pts0 = tracks[0]["points"]
        by_t0 = {float(p["t"]): p for p in pts0}
        # 断档点二到四秒被桥接且状态为估算
        for gap_t in (2.0, 3.0, 4.0):
            self.assertIn(gap_t, by_t0)
            self.assertEqual(by_t0[gap_t]["state"], "estimated")
        # 五秒与九秒之间速度超限 不得桥接插值点
        self.assertFalse(any(5.0 < float(p["t"]) < 9.0 for p in pts0))
        # 瞬移点十一秒被切入独立第二条轨迹
        self.assertEqual([float(p["t"]) for p in tracks[1]["points"]], [11.0, 12.0])

    def test_spectate_dart160_slot_binding_probe_and_other_mate(self):
        """校验观战槽位名册绑定 燕尾标反推与未知敌人零伪造"""
        import replay_spectate_mates as rsm
        from replay_vision.teammate_dart160 import TeammateDart160Inferencer

        class _MockSpecDart(TeammateDart160Inferencer):
            def __init__(self, script):
                self._script = script
                self._idx = 0
                self._thresholds = {
                    "t_birth": 0.44,
                    "t_birth_2f": 0.28,
                    "t_keep": 0.15,
                    "ctr_birth_margin": 0.12,
                }

            @property
            def available(self) -> bool:
                return True

            def predict_frame(
                self,
                mm_bgr,
                mate1_hue_deg,
                mate2_hue_deg,
                *,
                is_rot=False,
                heading_deg=None,
                min_prob=None,
                dead_slots=(),
                max_k=5,
                min_valid_bright_frac=0.45,
            ):
                cur = self._script[self._idx % len(self._script)]
                self._idx += 1
                return cur

        map_calib = {"span_meters": 2288.84, "minimap_sz4k_tiers": [664, 830]}
        mm160 = np.full((160, 160, 3), 64, dtype=np.uint8)
        mm96 = np.full((96, 96, 3), 64, dtype=np.uint8)
        base_track = [
            {
                "track_id": 0,
                "legend": "lifeline",
                "legend_zh": "命脉",
                "points": [
                    {"t": float(i), "xy": [0.5, 0.5], "state": "locked", "conf": 0.9, "heading_deg": 0.0}
                    for i in range(4)
                ],
            }
        ]
        ctx_map = {
            0: [
                {"t": float(i), "mm_bgr_160": mm160, "mm_bgr_96": mm96, "sz4k": 664.0, "heading_deg": 0.0}
                for i in range(4)
            ]
        }

        # 名册命中命脉对应零号槽位 检测出一号存活队友
        slot1_only = [{1: [{"slot": 1, "dx": 8.0, "dy": 0.0, "r_px": 8.0, "prob": 0.75}]}]
        out_roster = rsm.enrich_spectate_tracks_with_dart160(
            base_track,
            ctx_map,
            map_calib,
            match_meta={"teammates_legend_zh": ["命脉", "寻血猎犬"]},
            slot_hues=[120.0, 35.0],
            minimap_rotate=False,
            dart160_inferencer=_MockSpecDart(slot1_only),
        )
        self.assertEqual(out_roster[0]["slot"], 0)
        self.assertEqual(out_roster[0].get("teammate_detector"), "dart160_v2")
        found_mates = [m for p in out_roster[0]["points"] for m in (p.get("mates") or ())]
        self.assertGreater(len(found_mates), 0)
        self.assertTrue(all(m["slot"] == 1 and m["source"] == "dart160_spectate" for m in found_mates))

        # 缺失名册时通过燕尾标稳定检出一号槽位反推被观战者为零号槽位
        no_leg_track = [dict(base_track[0], legend=None, legend_zh="队友")]
        out_probe = rsm.enrich_spectate_tracks_with_dart160(
            no_leg_track,
            ctx_map,
            map_calib,
            match_meta=None,
            slot_hues=[120.0, 35.0],
            minimap_rotate=False,
            dart160_inferencer=_MockSpecDart(slot1_only),
        )
        self.assertEqual(out_probe[0]["slot"], 0)
        probe_mates = [m for p in out_probe[0]["points"] for m in (p.get("mates") or ())]
        self.assertGreater(len(probe_mates), 0)
        self.assertTrue(all(m["slot"] == 1 for m in probe_mates))

        # 未知敌人无名册且抽检结论不稳定 不得绑定槽位或伪造队友
        mixed_script = [
            {0: [{"slot": 0, "dx": 8.0, "dy": 0.0, "r_px": 8.0, "prob": 0.70}]},
            {1: [{"slot": 1, "dx": 8.0, "dy": 0.0, "r_px": 8.0, "prob": 0.70}]},
        ]
        out_enemy = rsm.enrich_spectate_tracks_with_dart160(
            no_leg_track,
            ctx_map,
            map_calib,
            match_meta=None,
            slot_hues=[120.0, 35.0],
            minimap_rotate=False,
            dart160_inferencer=_MockSpecDart(mixed_script),
        )
        self.assertIsNone(out_enemy[0]["slot"])
        self.assertTrue(all(not p.get("mates") for p in out_enemy[0]["points"]))

    def test_knocked_self_position_stabilization(self):
        """校验倒地丢锁插值 成盒保持与观战样本严格隔离"""
        import replay_telemetry as rtel

        # 二十二米内短时倒地丢锁应插值补齐 观战样本严禁改动
        samples = [
            {"t": 10.0, "segment_id": 0, "minimap_xy": [0.500, 0.500], "minimap_state": "locked", "is_spectating": False},
            {"t": 12.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "lost", "is_spectating": False},
            {"t": 14.0, "segment_id": 0, "minimap_xy": [0.506, 0.500], "minimap_state": "locked", "is_spectating": False},
            {"t": 16.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "lost", "is_spectating": True},
        ]
        events = [{"t": 11.0, "type": "knocked"}]
        out = rtel._stabilize_knocked_self_positions(samples, events, map_span_meters=2288.84)
        self.assertEqual(out[1]["minimap_state"], "estimated")
        self.assertAlmostEqual(out[1]["minimap_xy"][0], 0.503, places=4)
        self.assertAlmostEqual(out[1]["minimap_xy"][1], 0.500, places=4)
        self.assertIsNone(out[3]["minimap_xy"])
        self.assertEqual(out[3]["minimap_state"], "lost")

        # 倒地后立即成盒且无后续锁定点时保持最后锁定坐标
        boxed_payload = {
            "schema_version": 1,
            "sealed": True,
            "map_span_meters": 2288.84,
            "events": [{"t": 21.0, "type": "knocked"}, {"t": 24.0, "type": "dead"}],
            "samples": [
                {"t": 20.0, "segment_id": 0, "minimap_xy": [0.400, 0.600], "minimap_state": "locked", "is_spectating": False},
                {"t": 22.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "lost", "is_spectating": False},
                {"t": 25.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "lost", "is_spectating": True},
            ],
        }
        norm = rtel.normalize_replay_payload(boxed_payload)
        self.assertEqual(norm["samples"][1]["minimap_state"], "estimated")
        self.assertEqual(norm["samples"][1]["minimap_xy"], [0.4, 0.6])
        self.assertIsNone(norm["samples"][2]["minimap_xy"])
        self.assertEqual(norm["samples"][2]["minimap_state"], "lost")

        # 间距超过二十五米且未成盒时不得强行插值
        far_samples = [
            {"t": 30.0, "segment_id": 0, "minimap_xy": [0.300, 0.500], "minimap_state": "locked", "is_spectating": False},
            {"t": 32.0, "segment_id": 0, "minimap_xy": None, "minimap_state": "lost", "is_spectating": False},
            {"t": 34.0, "segment_id": 0, "minimap_xy": [0.320, 0.500], "minimap_state": "locked", "is_spectating": False},
        ]
        far_out = rtel._stabilize_knocked_self_positions(far_samples, [{"t": 31.0, "type": "knocked"}], map_span_meters=2288.84)
        self.assertIsNone(far_out[1]["minimap_xy"])
        self.assertEqual(far_out[1]["minimap_state"], "lost")

    def test_spectate_bridge_widened_8s_estimated_and_16s_lost_hold(self):
        """校验观战轨迹八秒估算桥接 十五秒保持桥接 瞬移与超长断档拒接"""
        import replay_trajectory as rtraj

        span_m = 2000.0
        mid_mm160 = np.full((160, 160, 3), 77, dtype=np.uint8)
        mid_mm96 = np.full((96, 96, 3), 55, dtype=np.uint8)

        # 八秒位移二十米应标为估算并保留中间槽位小地图图像
        pts_8 = [
            {"t": 0.0, "xy": [0.500, 0.500], "state": "locked", "heading_deg": 0.0, "conf": 0.9},
            {"t": 8.0, "xy": [0.510, 0.500], "state": "locked", "heading_deg": 20.0, "conf": 0.9},
        ]
        ctx_8 = [
            {"t": 0.0, "mm_bgr_160": None, "mm_bgr_96": None, "sz4k": 664.0, "heading_deg": 0.0},
            {"t": 8.0, "mm_bgr_160": None, "mm_bgr_96": None, "sz4k": 664.0, "heading_deg": 20.0},
        ]
        chunk_8 = [
            {"t": 0.0, "mm_bgr_160": None, "mm_bgr_96": None},
            {"t": 4.0, "mm_bgr_160": mid_mm160, "mm_bgr_96": mid_mm96},
            {"t": 8.0, "mm_bgr_160": None, "mm_bgr_96": None},
        ]
        br_p8, br_c8 = rtraj._bridge_spectate_track_gaps(
            pts_8, ctx_8, [0, 2], chunk_8, [0.0, 4.0, 8.0], [0.0, 10.0, 20.0], [object(), object(), object()], None, None, span_m
        )
        mids_8 = [p for p in br_p8 if 0.0 < float(p["t"]) < 8.0]
        self.assertGreater(len(mids_8), 0)
        self.assertTrue(all(p["state"] == "estimated" for p in mids_8))
        mid_ctx_4 = next(c for c in br_c8 if abs(float(c["t"]) - 4.0) < 1e-6)
        self.assertIs(mid_ctx_4["mm_bgr_160"], mid_mm160)

        # 十五秒位移四十五米应桥接为丢锁保持态
        pts_15 = [
            {"t": 0.0, "xy": [0.500, 0.500], "state": "locked", "heading_deg": 0.0, "conf": 0.9},
            {"t": 15.0, "xy": [0.5225, 0.500], "state": "locked", "heading_deg": 0.0, "conf": 0.9},
        ]
        ctx_15 = [
            {"t": 0.0, "mm_bgr_160": None, "mm_bgr_96": None, "sz4k": 664.0, "heading_deg": 0.0},
            {"t": 15.0, "mm_bgr_160": None, "mm_bgr_96": None, "sz4k": 664.0, "heading_deg": 0.0},
        ]
        chunk_15 = [{"t": 0.0}, {"t": 15.0}]
        br_p15, _ = rtraj._bridge_spectate_track_gaps(
            pts_15, ctx_15, [0, 1], chunk_15, [0.0, 15.0], [0.0, 0.0], [object(), object()], None, None, span_m
        )
        mids_15 = [p for p in br_p15 if 0.0 < float(p["t"]) < 15.0]
        self.assertGreater(len(mids_15), 0)
        self.assertTrue(all(p["state"] == "lost_hold" for p in mids_15))

        # 八秒瞬移两百米超过速度上限禁止桥接
        pts_tp = [
            {"t": 0.0, "xy": [0.500, 0.500], "state": "locked", "heading_deg": 0.0, "conf": 0.9},
            {"t": 8.0, "xy": [0.600, 0.500], "state": "locked", "heading_deg": 0.0, "conf": 0.9},
        ]
        br_ptp, _ = rtraj._bridge_spectate_track_gaps(
            pts_tp, ctx_8, [0, 1], [{"t": 0.0}, {"t": 8.0}], [0.0, 8.0], [0.0, 0.0], [object(), object()], None, None, span_m
        )
        self.assertEqual(len(br_ptp), 2)

        # 二十二秒断档超出二十秒上限禁止桥接
        pts_22 = [
            {"t": 0.0, "xy": [0.500, 0.500], "state": "locked", "heading_deg": 0.0, "conf": 0.9},
            {"t": 22.0, "xy": [0.510, 0.500], "state": "locked", "heading_deg": 0.0, "conf": 0.9},
        ]
        br_p22, _ = rtraj._bridge_spectate_track_gaps(
            pts_22, ctx_15, [0, 1], [{"t": 0.0}, {"t": 22.0}], [0.0, 22.0], [0.0, 0.0], [object(), object()], None, None, span_m
        )
        self.assertEqual(len(br_p22), 2)

        # 常规两秒步长相邻锁定帧不插入合成估算点
        pts_2 = [
            {"t": 10.0, "xy": [0.500, 0.500], "state": "locked", "heading_deg": 0.0, "conf": 0.9},
            {"t": 12.0, "xy": [0.503, 0.500], "state": "locked", "heading_deg": 5.0, "conf": 0.9},
        ]
        br_p2, _ = rtraj._bridge_spectate_track_gaps(
            pts_2, ctx_15, [0, 1], [{"t": 10.0}, {"t": 12.0}], [10.0, 12.0], [0.0, 5.0], [object(), object()], None, None, span_m
        )
        self.assertEqual(len(br_p2), 2)
        self.assertTrue(all(p["state"] == "locked" for p in br_p2))

    def test_teammates_16s_tunnel_lost_hold_and_dead_slots(self):
        """校验十四秒隧道桥接 存活队友保持 方位保留与阵亡立即清除"""
        import replay_teammates as rt
        from replay_vision.atlas import MapTrackPoint

        span_m = 2000.0
        ts = [0.0, 4.0, 8.0, 14.0]
        track_pts = [
            MapTrackPoint(t=tv, segment_id=0, minimap_xy=(0.50, 0.50), minimap_conf=0.95, minimap_state="ok")
            for tv in ts
        ]
        mate_states = [("alive", None)] * len(ts)
        tunnel_in = []
        for idx, tv in enumerate(ts):
            if idx == 0:
                mates = [rt.TeammateSlotFix(slot=0, xy=(0.50, 0.50), dist_m=0.0, state="live", source="dart160_v2")]
            elif idx == 3:
                mates = [rt.TeammateSlotFix(slot=0, xy=(0.53, 0.50), dist_m=60.0, state="live", source="dart160_v2")]
            else:
                mates = []
            tunnel_in.append(
                rt.TeammateTrackPoint(
                    t=tv,
                    segment_id=0,
                    nearest_mate_m=mates[0].dist_m if mates else None,
                    max_mate_m=mates[0].dist_m if mates else None,
                    tracked_mates=len(mates),
                    out_of_range_count=0,
                    mates_xy=[m.xy for m in mates],
                    mates=mates,
                    oor_slots=[],
                )
            )
        bridged = rt._bridge_teammate_gps_tunnels(tunnel_in, track_pts, mate_states, span_m)
        for idx in (1, 2):
            self.assertEqual(bridged[idx].tracked_mates, 1)
            self.assertEqual(bridged[idx].mates[0].state, "estimated")
            self.assertEqual(bridged[idx].mates[0].source, "tunnel")

        # 存活缺失帧保持坐标且不计入跟踪计数 阵亡帧立即清除并记录阵亡槽位
        hold_states = [("alive", None), ("alive", None), ("dead", None), ("alive", None)]
        hold_in = [
            rt.TeammateTrackPoint(
                t=0.0,
                segment_id=0,
                nearest_mate_m=40.0,
                max_mate_m=40.0,
                tracked_mates=1,
                out_of_range_count=0,
                mates_xy=[(0.48, 0.50)],
                mates=[rt.TeammateSlotFix(slot=0, xy=(0.48, 0.50), dist_m=40.0, state="live", source="dart160_v2")],
                oor_slots=[],
                dead_slots=(),
            ),
            rt.TeammateTrackPoint(
                t=1.0,
                segment_id=0,
                nearest_mate_m=None,
                max_mate_m=None,
                tracked_mates=0,
                out_of_range_count=1,
                mates_xy=[],
                mates=[],
                oor_slots=[rt.TeammateOorBearing(slot=0, bearing_deg=90.0)],
                dead_slots=(),
            ),
            rt.TeammateTrackPoint(
                t=2.0,
                segment_id=0,
                nearest_mate_m=None,
                max_mate_m=None,
                tracked_mates=0,
                out_of_range_count=0,
                mates_xy=[],
                mates=[],
                oor_slots=[],
                dead_slots=(0,),
            ),
            rt.TeammateTrackPoint(
                t=3.0,
                segment_id=0,
                nearest_mate_m=None,
                max_mate_m=None,
                tracked_mates=0,
                out_of_range_count=0,
                mates_xy=[],
                mates=[],
                oor_slots=[],
                dead_slots=(),
            ),
        ]
        held = rt._hold_surviving_teammates(hold_in, hold_states, track_pts)
        self.assertEqual(len(held[1].mates), 1)
        self.assertEqual(held[1].mates[0].state, "lost_hold")
        self.assertEqual(held[1].mates[0].source, "hold")
        self.assertIsNone(held[1].mates[0].dist_m)
        self.assertEqual(held[1].tracked_mates, 0)
        self.assertIsNone(held[1].nearest_mate_m)
        self.assertEqual(len(held[1].oor_slots), 1)
        self.assertEqual(held[1].oor_slots[0].slot, 0)
        self.assertEqual(held[2].mates, [])
        self.assertEqual(held[2].dead_slots, (0,))
        self.assertEqual(held[3].mates, [])

    def test_spectate_cross_track_handoff_and_no_fabrication(self):
        """校验观战跨段十五秒内种子衔接与超窗零伪造"""
        import replay_spectate_mates as rsm
        from replay_vision.teammate_dart160 import TeammateDart160Inferencer

        class _EmptyDart(TeammateDart160Inferencer):
            def __init__(self):
                self._thresholds = {"t_birth": 0.44, "t_birth_2f": 0.28, "t_keep": 0.15, "ctr_birth_margin": 0.12}

            @property
            def available(self) -> bool:
                return True

            def predict_frame(self, *args, **kwargs):
                return {}

        map_calib = {"span_meters": 2288.84, "minimap_sz4k_tiers": [664, 830]}
        mm160 = np.full((160, 160, 3), 64, dtype=np.uint8)
        mm96 = np.full((96, 96, 3), 64, dtype=np.uint8)
        meta = {"teammates_legend_zh": ["命脉", "寻血猎犬"]}

        # 跨槽位观战切换时严禁沿用旧段槽位一坐标
        tracks_switch = [
            {
                "track_id": 0,
                "legend": "bloodhound",
                "legend_zh": "寻血猎犬",
                "points": [
                    {"t": 516.0, "xy": [0.40, 0.56], "state": "locked", "conf": 0.9, "heading_deg": 0.0},
                    {"t": 518.0, "xy": [0.42, 0.58], "state": "locked", "conf": 0.9, "heading_deg": 0.0},
                ],
            },
            {
                "track_id": 1,
                "legend": "lifeline",
                "legend_zh": "命脉",
                "points": [
                    {"t": 520.0, "xy": [0.50, 0.50], "state": "locked", "conf": 0.9, "heading_deg": 0.0},
                    {"t": 522.0, "xy": [0.51, 0.50], "state": "locked", "conf": 0.9, "heading_deg": 0.0},
                ],
            },
        ]
        ctx_switch = {
            0: [{"t": 516.0, "mm_bgr_160": mm160, "mm_bgr_96": mm96, "sz4k": 664.0, "heading_deg": 0.0},
                {"t": 518.0, "mm_bgr_160": mm160, "mm_bgr_96": mm96, "sz4k": 664.0, "heading_deg": 0.0}],
            1: [{"t": 520.0, "mm_bgr_160": mm160, "mm_bgr_96": mm96, "sz4k": 664.0, "heading_deg": 0.0},
                {"t": 522.0, "mm_bgr_160": mm160, "mm_bgr_96": mm96, "sz4k": 664.0, "heading_deg": 0.0}],
        }
        out_switch = rsm.enrich_spectate_tracks_with_dart160(
            tracks_switch,
            ctx_switch,
            map_calib,
            match_meta=meta,
            slot_hues=[120.0, 35.0],
            minimap_rotate=False,
            dart160_inferencer=_EmptyDart(),
        )
        self.assertEqual(out_switch[0]["slot"], 1)
        self.assertEqual(out_switch[1]["slot"], 0)
        self.assertTrue(all(not p.get("mates") for p in out_switch[1]["points"]))

        # 同槽位短窗四秒内允许保持上一帧真实坐标 超出四秒停止保持
        pts_same = [
            {
                "t": 100.0,
                "xy": [0.50, 0.50],
                "mates": [{"slot": 1, "xy": [0.42, 0.58], "dist_m": 40.0, "state": "live", "source": "dart160_spectate"}],
            },
            {"t": 102.0, "xy": [0.51, 0.50], "mates": []},
            {"t": 104.0, "xy": [0.52, 0.50], "mates": []},
            {"t": 104.5, "xy": [0.53, 0.50], "mates": []},
        ]
        prev_end: dict[int, tuple[float, list[float]]] = {}
        rsm._apply_spectate_other_hold(pts_same, 0, prev_end, prev_spec_slot=0)
        self.assertEqual(pts_same[1]["mates"][0]["state"], "lost_hold")
        self.assertEqual(pts_same[1]["mates"][0]["xy"], [0.42, 0.58])
        self.assertEqual(pts_same[2]["mates"][0]["state"], "lost_hold")
        self.assertEqual(pts_same[3]["mates"], [])

        # 同槽位跨段两秒内衔接上一秒真实坐标
        pts_next = [
            {"t": 102.0, "xy": [0.51, 0.50], "mates": []},
            {"t": 104.0, "xy": [0.52, 0.50], "mates": []},
            {"t": 104.5, "xy": [0.53, 0.50], "mates": []},
        ]
        rsm._apply_spectate_other_hold(pts_next, 0, prev_end, prev_spec_slot=0)
        self.assertEqual(pts_next[0]["mates"][0]["state"], "lost_hold")
        self.assertEqual(pts_next[0]["mates"][0]["xy"], [0.42, 0.58])
        self.assertEqual(pts_next[1]["mates"][0]["state"], "lost_hold")
        self.assertEqual(pts_next[2]["mates"], [])

        # 断档超过四秒且无任何实测观测时禁止伪造幽灵队友
        tracks_far = [
            tracks_switch[0],
            {
                "track_id": 1,
                "legend": "lifeline",
                "legend_zh": "命脉",
                "points": [
                    {"t": 540.0, "xy": [0.50, 0.50], "state": "locked", "conf": 0.9, "heading_deg": 0.0},
                    {"t": 542.0, "xy": [0.51, 0.50], "state": "locked", "conf": 0.9, "heading_deg": 0.0},
                ],
            },
        ]
        ctx_far = {
            0: ctx_switch[0],
            1: [{"t": 540.0, "mm_bgr_160": mm160, "mm_bgr_96": mm96, "sz4k": 664.0, "heading_deg": 0.0},
                {"t": 542.0, "mm_bgr_160": mm160, "mm_bgr_96": mm96, "sz4k": 664.0, "heading_deg": 0.0}],
        }
        out_far = rsm.enrich_spectate_tracks_with_dart160(
            tracks_far,
            ctx_far,
            map_calib,
            match_meta=meta,
            slot_hues=[120.0, 35.0],
            minimap_rotate=False,
            dart160_inferencer=_EmptyDart(),
        )
        self.assertTrue(all(not p.get("mates") for p in out_far[1]["points"]))

    def test_spatial_model_js_spectate_gap_and_dead_slots_hold(self):
        """校验前端空间模型八秒估算 十五秒保持与阵亡槽位隐藏"""
        import shutil
        import subprocess

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node 不可用")
        model_path = Path(__file__).resolve().parent.parent / "panel" / "static" / "replay_spatial_model.js"
        js = (
            "const fs = require('fs');"
            "const vm = require('vm');"
            "const assert = require('assert');"
            f"const src = fs.readFileSync({json.dumps(str(model_path))}, 'utf8');"
            "const sandbox = { window: {} };"
            "vm.runInNewContext(src, sandbox);"
            "const M = sandbox.window.EvoReplaySpatialModel;"
            "const sp8 = { spectateChains: [{ track_id: 0, slot: 0, t_start: 10, t_end: 18, legend: 'lifeline', legend_zh: '命脉', points: ["
            "  { t: 10, xy: [0.40, 0.50], heading_deg: 0, state: 'locked', mates: [{ slot: 1, xy: [0.42, 0.50], dist_m: 40, state: 'live', source: 'dart160_spectate' }], oor_slots: [] },"
            "  { t: 18, xy: [0.42, 0.50], heading_deg: 20, state: 'locked', mates: [{ slot: 1, xy: [0.44, 0.50], dist_m: 42, state: 'live', source: 'dart160_spectate' }], oor_slots: [] }"
            "] }] };"
            "const p8 = M.findSpectatePoseAt(sp8, 14);"
            "assert.ok(p8);"
            "assert.strictEqual(p8.state, 'estimated');"
            "assert.strictEqual(p8.mates.length, 1);"
            "assert.strictEqual(p8.mates[0].slot, 1);"
            "const sp15 = { spectateChains: [{ track_id: 1, slot: 0, t_start: 10, t_end: 25, legend: 'lifeline', legend_zh: '命脉', points: ["
            "  { t: 10, xy: [0.40, 0.50], heading_deg: 0, state: 'locked', mates: [{ slot: 1, xy: [0.42, 0.50], dist_m: 40, state: 'live', source: 'dart160_spectate' }], oor_slots: [] },"
            "  { t: 25, xy: [0.45, 0.50], heading_deg: 0, state: 'locked', mates: [{ slot: 1, xy: [0.47, 0.50], dist_m: 44, state: 'live', source: 'dart160_spectate' }], oor_slots: [] }"
            "] }] };"
            "const p15 = M.findSpectatePoseAt(sp15, 17);"
            "assert.ok(p15);"
            "assert.strictEqual(p15.state, 'lost_hold');"
            "assert.strictEqual(p15.mates.length, 1);"
            "assert.strictEqual(p15.mates[0].state, 'lost_hold');"
            "assert.strictEqual(p15.mates[0].dist_m, null);"
            "const spTm = { spreadPts: ["
            "  { t: 10, segment_id: 0, mates: [{ slot: 0, xy: [0.30, 0.40], dist_m: 30, state: 'live', source: 'dart160_v2' }, { slot: 1, xy: [0.60, 0.40], dist_m: 50, state: 'live', source: 'dart160_v2' }], dead_slots: [] },"
            "  { t: 20, segment_id: 0, mates: [], dead_slots: [1] }"
            "], allAnchors: [] };"
            "const tm = M.interpolateTeammatesAt(spTm, 20, 0);"
            "assert.strictEqual(tm.teammateSlots.length, 1);"
            "assert.strictEqual(tm.teammateSlots[0].slot, 0);"
            "assert.strictEqual(tm.teammateSlots[0].state, 'lost_hold');"
            "assert.strictEqual(tm.teammateSlots[0].dist_m, null);"
        )
        proc = subprocess.run([node_bin, "-e", js], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_teammates_strong_out_of_gate_escape_from_weak_false_lock(self):
        """校验弱门内假峰被门外高置信真峰替代跳出"""
        import minimap_vo as mvo
        import replay_teammates as rt
        from replay_vision.atlas import MapTrackPoint
        from replay_vision.teammate_dart160 import TeammateDart160Inferencer

        class _FakeDart(TeammateDart160Inferencer):
            thresholds = {"t_birth": 0.44, "t_birth_2f": 0.28, "t_keep": 0.15, "ctr_birth_margin": 0.12}

            def __init__(self):
                self._net = object()
                self._seq = [
                    {0: [{"dx": 20.0, "dy": 34.0, "r_px": 39.4, "prob": 0.34}], 1: []},
                    {0: [{"dx": 20.0, "dy": 34.0, "r_px": 39.4, "prob": 0.33}], 1: []},
                    {
                        0: [
                            {"dx": 6.0, "dy": -3.0, "r_px": 6.7, "prob": 0.60},
                            {"dx": 20.0, "dy": 34.0, "r_px": 39.4, "prob": 0.20},
                        ],
                        1: [],
                    },
                ]
                self._i = 0

            def predict_frame(self, *args, **kwargs):
                out = self._seq[min(self._i, len(self._seq) - 1)]
                self._i += 1
                return out

        mm = np.zeros((160, 160, 3), dtype=np.uint8)
        tpts = [MapTrackPoint(t=float(i * 2), segment_id=1, minimap_xy=(0.50, 0.50), minimap_conf=0.9, minimap_state="locked") for i in range(3)]
        vos = [mvo.VoStep(t=float(i * 2), segment_id=1, dx_px=0.0, dy_px=0.0, cum_x_px=0.0, cum_y_px=0.0, method="klt", state="locked", confidence=0.9, inliers=20, psr=5.0, dt=2.0, heading_deg=0.0, minimap_rotate=False) for i in range(3)]
        pts, _ = rt.solve_teammate_tracks_atlas(
            [None, None, None],
            tpts,
            vos,
            {"span_meters": 2288.84, "minimap_sz4k_tiers": [664.0]},
            minimap_rotate=False,
            mate_hues_deg=[72.0, None],
            frames_bgr_160=[mm, mm, mm],
            dart160_inferencer=_FakeDart(),
            heatmap_inferencer=False,
        )
        # 第三帧门外零点六零主峰压过门内零点二零假峰立刻切回近身真队友
        m2 = {m.slot: m for m in pts[2].mates}[0]
        self.assertEqual(m2.state, "live")
        self.assertLess(float(m2.dist_m), 60.0)

    def test_pregame_dp_cross_hue_timing_and_slot_hues_saved(self):
        """校验跨色相饱和度动态规划切窗并保存三席位色相与排位标签"""
        import cv2
        import replay_pregame as rpg

        def _make_probe(s_l: int, s_m: int, s_r: int, grid_amp: int = 20, dark: bool = False) -> np.ndarray:
            if dark:
                return np.full((90, 160, 3), 10, dtype=np.uint8)
            hsv = np.zeros((90, 160, 3), dtype=np.uint8)
            hsv[:, :, 2] = 85
            for (x0, x1), hue_cv, sat_cv in (((4, 50), 88, s_l), ((55, 105), 19, s_m), ((110, 156), 36, s_r)):
                hsv[84:87, x0:x1] = (hue_cv, sat_cv, 180)
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            yy, xx = np.ogrid[54:73, 25:134]
            bgr[54:73, 25:134] = np.where(((yy + xx) & 1) == 0, 85 + grid_amp, 85 - grid_amp)[:, :, None]
            return bgr

        dark = _make_probe(0, 0, 0, dark=True)
        banner = np.full((90, 160, 3), 85, dtype=np.uint8)
        # 四十秒过渡帧网格方差低于一千一百 六十八秒黑帧收束选角尾边界
        probes: list[tuple[float, np.ndarray]] = [
            (0.0, dark),
            (36.0, dark),
            (40.0, _make_probe(108, 130, 78, grid_amp=4)),
        ]
        for t in (42.0, 44.0, 46.0, 48.0):
            probes.append((t, _make_probe(108, 130, 78)))
        for t in (50.0, 52.0, 54.0, 56.0):
            probes.append((t, _make_probe(60, 144, 78)))
        for t in (58.0, 60.0, 62.0, 64.0, 66.0):
            probes.append((t, _make_probe(60, 92, 116)))
        probes.extend([(68.0, dark), (72.0, banner), (76.0, banner)])

        res = rpg.detect_pregame_phases(probes, t_dropship_start=78.0, t_landing=100.0, mode="ranked")
        self.assertTrue(res["available"])
        self.assertEqual(res["slot_windows"], [[42.0, 50.0], [50.0, 58.0], [58.0, 68.0]])
        self.assertEqual(len(res["slot_hues_deg"]), 3)
        for got, exp in zip(res["slot_hues_deg"], (176.0, 38.0, 72.0)):
            diff = abs(float(got) - exp) % 360.0
            self.assertLessEqual(min(diff, 360.0 - diff), 2.0)
        by_key = {p["key"]: p for p in res["phases"]}
        self.assertEqual(by_key["squad_banner"]["label"], "小队展示")

    def test_panel_enrich_roster_backfills_pick_order_from_slot_hues(self):
        """校验面板实时补全选角顺位与排位展示标签且不改写原对象"""
        import copy
        from unittest import mock
        import panel_replay_routes as prr

        roster = {
            "id": 9001,
            "player_name": "SelfPlayer",
            "mode": "ranked",
            "legend": "octane",
            "legend_zh": "动力小子",
            "icon": "/static/legends/Octane.svg",
            "teammates": [
                {"slot": 1, "name": "MateOne", "legend": "lifeline", "legend_zh": "命脉", "icon": "/static/legends/Lifeline.svg"},
                {"slot": 2, "name": "MateTwo", "legend": "fuse", "legend_zh": "暴雷", "icon": "/static/legends/Fuse.svg"},
            ],
        }
        payload = {
            "sealed": True,
            "match": {"id": 9001, "map": "电力区域"},
            "pregame_phases": {
                "available": True,
                "phases": [
                    {"phase": "squad_banner", "key": "squad_banner", "label": "小队与捍卫者", "t_start": 68.0, "t_end": 78.0},
                ],
                "pick_order": [],
                "slot_windows": [[42.0, 50.0], [50.0, 58.0], [58.0, 68.0]],
                "slot_hues_deg": [176.0, 38.0, 72.0],
            },
            "squad_spread": {"slot_hues_deg": [72.0, 38.0]},
        }
        snapshot = copy.deepcopy(payload)
        with mock.patch.object(prr, "_match_roster_for_match_id", return_value=roster):
            enriched = prr._enrich_replay_match_roster(payload)
        assert enriched is not None
        self.assertEqual([row["legend_zh"] for row in enriched["pregame_phases"]["pick_order"]], ["动力小子", "暴雷", "命脉"])
        self.assertEqual([row["slot"] for row in enriched["pregame_phases"]["pick_order"]], [1, 2, 3])
        self.assertEqual(enriched["pregame_phases"]["phases"][0]["label"], "小队展示")
        # 确认原始复盘字典未被原地修改
        self.assertEqual(payload, snapshot)

    def test_teammates_edge_static_block_and_tiered_anti_teleport(self):
        """校验边缘静态假峰拦截与分档跨门控防瞬移阈值"""
        import minimap_vo as mvo
        import replay_teammates as rt
        from replay_vision.atlas import MapTrackPoint
        from replay_vision.teammate_dart160 import TeammateDart160Inferencer

        class _FakeDart(TeammateDart160Inferencer):
            thresholds = {"t_birth": 0.44, "t_birth_2f": 0.28, "t_keep": 0.15, "ctr_birth_margin": 0.12}

            def __init__(self, seq):
                self._net = object()
                self._seq = list(seq)
                self._i = 0

            def predict_frame(self, *args, **kwargs):
                out = self._seq[min(self._i, len(self._seq) - 1)]
                self._i += 1
                return out

        def _run_case(times: list[float], seq: list[dict[int, list[dict[str, float]]]]):
            mm = np.zeros((160, 160, 3), dtype=np.uint8)
            tpts = [MapTrackPoint(t=t, segment_id=1, minimap_xy=(0.50, 0.50), minimap_conf=0.9, minimap_state="locked") for t in times]
            vos = [
                mvo.VoStep(
                    t=t,
                    segment_id=1,
                    dx_px=0.0,
                    dy_px=0.0,
                    cum_x_px=0.0,
                    cum_y_px=0.0,
                    method="klt",
                    state="locked",
                    confidence=0.9,
                    inliers=20,
                    psr=5.0,
                    dt=(t - times[idx - 1]) if idx > 0 else 2.0,
                    heading_deg=0.0,
                    minimap_rotate=False,
                )
                for idx, t in enumerate(times)
            ]
            pts, _ = rt.solve_teammate_tracks_atlas(
                [None] * len(times),
                tpts,
                vos,
                {"span_meters": 2288.84, "minimap_sz4k_tiers": [664.0]},
                minimap_rotate=False,
                mate_hues_deg=[72.0, None],
                frames_bgr_160=[mm] * len(times),
                dart160_inferencer=_FakeDart(seq),
                heatmap_inferencer=False,
            )
            return pts

        # 边缘静态低置信假峰连续两帧不得诞生 后续近身强峰应立即诞生
        pts_edge = _run_case(
            [0.0, 2.0, 4.0],
            [
                {0: [{"dx": 20.0, "dy": 33.5, "r_px": 39.0, "prob": 0.34}], 1: []},
                {0: [{"dx": 20.0, "dy": 33.5, "r_px": 39.0, "prob": 0.33}], 1: []},
                {0: [{"dx": 6.0, "dy": -3.6, "r_px": 7.0, "prob": 0.58}], 1: []},
            ],
        )
        self.assertEqual(pts_edge[0].mates, [])
        self.assertEqual(pts_edge[1].mates, [])
        m_edge = {m.slot: m for m in pts_edge[2].mates}[0]
        self.assertEqual(m_edge.state, "live")
        self.assertLess(float(m_edge.dist_m), 40.0)

        # 中高速滑索跳变采用零点五五门限 极速不可能瞬移采用零点七八门限
        m_per_px = ((664.0 / 4096.0) / 96.0) * 2288.84
        dx_75 = 75.0 / m_per_px
        dx_180 = 180.0 / m_per_px

        pts_mid_rej = _run_case(
            [0.0, 2.5],
            [
                {0: [{"dx": 0.0, "dy": 0.0, "r_px": 5.0, "prob": 0.70}], 1: []},
                {0: [{"dx": dx_75, "dy": 0.0, "r_px": dx_75, "prob": 0.46}], 1: []},
            ],
        )
        m_mid_rej = {m.slot: m for m in pts_mid_rej[1].mates}[0]
        self.assertEqual(m_mid_rej.state, "lost_hold")
        self.assertIsNone(m_mid_rej.dist_m)
        self.assertAlmostEqual(float(m_mid_rej.xy[0]), 0.50, delta=1e-4)

        pts_mid_acc = _run_case(
            [0.0, 2.5],
            [
                {0: [{"dx": 0.0, "dy": 0.0, "r_px": 5.0, "prob": 0.70}], 1: []},
                {0: [{"dx": dx_75, "dy": 0.0, "r_px": dx_75, "prob": 0.60}], 1: []},
            ],
        )
        m_mid = {m.slot: m for m in pts_mid_acc[1].mates}[0]
        self.assertEqual(m_mid.state, "live")
        self.assertAlmostEqual(float(m_mid.dist_m), 75.0, delta=2.0)

        pts_tp_rej = _run_case(
            [0.0, 2.0],
            [
                {0: [{"dx": 0.0, "dy": 0.0, "r_px": 5.0, "prob": 0.70}], 1: []},
                {0: [{"dx": dx_180, "dy": 0.0, "r_px": dx_180, "prob": 0.65}], 1: []},
            ],
        )
        m_tp_rej = {m.slot: m for m in pts_tp_rej[1].mates}[0]
        self.assertEqual(m_tp_rej.state, "lost_hold")
        self.assertIsNone(m_tp_rej.dist_m)
        self.assertAlmostEqual(float(m_tp_rej.xy[0]), 0.50, delta=1e-4)

    def test_018_p1_hue_guard_hold_cap_reacq_and_static_jitter(self):
        """校验色相回退 四秒保持上限 重起轨速度门控与边缘静态抖动过滤"""
        import inmatch_micro_hud as imh
        import replay_spectate_mates as rsm
        import replay_teammates as rt
        from replay_vision import minimap_vo as mvo
        from replay_vision.atlas import MapTrackPoint
        from replay_vision.teammate_dart160 import TeammateDart160Inferencer

        # 三组导播污染色相统一回退标准先验 合法常规色板放行
        for bad_pair in ((32.0, 32.0), (110.0, 75.0), (8.0, 340.0)):
            out_h, fell, _ = imh.validate_or_fallback_teammate_hues(bad_pair[0], bad_pair[1], default=(176.0, 38.0))
            self.assertTrue(fell)
            self.assertEqual(out_h, (176.0, 38.0))
        ok_h, ok_fell, _ = imh.validate_or_fallback_teammate_hues(176.0, 38.0, default=(176.0, 38.0))
        self.assertFalse(ok_fell)
        self.assertEqual(ok_h, (176.0, 38.0))

        # 观战推理色相异常时记录告警并改用回退先验调用模型
        seen_hues = []

        class _SpyDart(TeammateDart160Inferencer):
            def __init__(self):
                self._thresholds = {"t_birth": 0.44, "t_birth_2f": 0.28, "t_keep": 0.15, "ctr_birth_margin": 0.12}

            @property
            def available(self) -> bool:
                return True

            def predict_frame(self, img, h0, h1, **kwargs):
                seen_hues.append((h0, h1))
                return {}

        mm160 = np.full((160, 160, 3), 64, dtype=np.uint8)
        mm96 = np.full((96, 96, 3), 64, dtype=np.uint8)
        tracks = [{"track_id": 0, "legend": "lifeline", "legend_zh": "命脉", "points": [{"t": 10.0, "xy": [0.5, 0.5], "state": "locked", "conf": 0.9, "heading_deg": 0.0}]}]
        ctx = {0: [{"t": 10.0, "mm_bgr_160": mm160, "mm_bgr_96": mm96, "sz4k": 664.0, "heading_deg": 0.0}]}
        from unittest import mock

        with mock.patch.object(rsm, "EVO_LOGW") as spy_warn:
            rsm.enrich_spectate_tracks_with_dart160(
                tracks, ctx, {"span_meters": 2288.84, "minimap_sz4k_tiers": [664.0]},
                match_meta={"teammates_legend_zh": ["命脉", "寻血猎犬"]}, slot_hues=[32.0, 32.0],
                minimap_rotate=False, dart160_inferencer=_SpyDart(),
            )
        self.assertGreaterEqual(spy_warn.call_count, 1)
        self.assertGreaterEqual(len(seen_hues), 1)
        self.assertTrue(all(32.0 not in pair and 38.0 in pair for pair in seen_hues))

        # 队友保持时长严格截断在四秒内
        tpts = [MapTrackPoint(t=t, segment_id=1, minimap_xy=(0.5, 0.5), minimap_conf=0.9, minimap_state="locked") for t in (0.0, 2.0, 4.0, 4.5)]
        obs_pts = [
            rt.TeammateTrackPoint(
                t=0.0, segment_id=1, nearest_mate_m=10.0, max_mate_m=10.0, tracked_mates=1,
                out_of_range_count=0, mates_xy=[(0.5, 0.5)],
                mates=[rt.TeammateSlotFix(slot=0, xy=(0.5, 0.5), dist_m=10.0, state="live", source="dart160_v2")],
                oor_slots=[], dead_slots=(),
            ),
            rt.TeammateTrackPoint(
                t=2.0, segment_id=1, nearest_mate_m=None, max_mate_m=None, tracked_mates=0,
                out_of_range_count=0, mates_xy=[], mates=[], oor_slots=[], dead_slots=(),
            ),
            rt.TeammateTrackPoint(
                t=4.0, segment_id=1, nearest_mate_m=None, max_mate_m=None, tracked_mates=0,
                out_of_range_count=0, mates_xy=[], mates=[], oor_slots=[], dead_slots=(),
            ),
            rt.TeammateTrackPoint(
                t=4.5, segment_id=1, nearest_mate_m=None, max_mate_m=None, tracked_mates=0,
                out_of_range_count=0, mates_xy=[], mates=[], oor_slots=[], dead_slots=(),
            ),
        ]
        held = rt._hold_surviving_teammates(obs_pts, [("live", None)] * 4, tpts)
        self.assertEqual(held[1].mates[0].state, "lost_hold")
        self.assertEqual(held[2].mates[0].state, "lost_hold")
        self.assertEqual(held[3].mates, [])

        # 边缘静态假峰抖动小于九米且低置信时不得诞生
        class _SeqDart(TeammateDart160Inferencer):
            thresholds = {"t_birth": 0.44, "t_birth_2f": 0.28, "t_keep": 0.15, "ctr_birth_margin": 0.12}

            def __init__(self, seq):
                self._net = object()
                self._seq = list(seq)
                self._i = 0

            def predict_frame(self, *args, **kwargs):
                out = self._seq[min(self._i, len(self._seq) - 1)]
                self._i += 1
                return out

        def _run_seq(times, seq):
            tp = [MapTrackPoint(t=t, segment_id=1, minimap_xy=(0.5, 0.5), minimap_conf=0.9, minimap_state="locked") for t in times]
            vo = [mvo.VoStep(t=t, segment_id=1, dx_px=0.0, dy_px=0.0, cum_x_px=0.0, cum_y_px=0.0, method="klt", state="locked", confidence=0.9, inliers=20, psr=5.0, dt=2.0, heading_deg=0.0, minimap_rotate=False) for t in times]
            out, _ = rt.solve_teammate_tracks_atlas(
                [None] * len(times), tp, vo, {"span_meters": 2288.84, "minimap_sz4k_tiers": [664.0]},
                minimap_rotate=False, mate_hues_deg=[72.0, None], frames_bgr_160=[mm160] * len(times),
                dart160_inferencer=_SeqDart(seq), heatmap_inferencer=False,
            )
            return out

        m_per_px = ((664.0 / 4096.0) / 96.0) * 2288.84
        # 抖动约六米 小于九米阈值
        pts_jit = _run_seq(
            [0.0, 2.0],
            [
                {0: [{"dx": 20.0, "dy": 33.5, "r_px": 39.0, "prob": 0.34}], 1: []},
                {0: [{"dx": 20.0 + 6.0 / m_per_px, "dy": 33.5, "r_px": 39.0, "prob": 0.33}], 1: []},
            ],
        )
        self.assertEqual(pts_jit[0].mates, [])
        self.assertEqual(pts_jit[1].mates, [])

        # 失锁重起轨速度超四十五米每秒且单帧置信度不足零点五八时拒绝吸附
        dx_110 = 110.0 / m_per_px
        pts_reacq = _run_seq(
            [0.0, 2.0],
            [
                {0: [{"dx": 0.0, "dy": 0.0, "r_px": 5.0, "prob": 0.70}], 1: []},
                {0: [{"dx": dx_110, "dy": 0.0, "r_px": dx_110, "prob": 0.50}], 1: []},
            ],
        )
        m_reacq = {m.slot: m for m in pts_reacq[1].mates}[0]
        self.assertEqual(m_reacq.state, "lost_hold")
        self.assertIsNone(m_reacq.dist_m)

    def test_governor_manual_power_override_and_route(self):
        """校验三态手动解析档位覆写与后端切换接口"""
        import panel_app
        import panel_replay_routes as prr
        import replay_governor as rg

        gov = rg.AnalyzeResourceGovernor(detector=lambda: True, cpu_count=16)
        try:
            self.assertEqual(gov.current_profile().power_mode, rg.MODE_ECO)
            self.assertEqual(gov.mode_override, rg.OVERRIDE_AUTO)

            p_turbo = gov.set_mode_override("turbo")
            self.assertEqual(p_turbo.power_mode, rg.MODE_TURBO)
            self.assertTrue(p_turbo.apex_running)
            self.assertEqual(p_turbo.mode_override, rg.OVERRIDE_TURBO)
            self.assertIn("手动", p_turbo.label)

            p_eco = gov.set_mode_override("eco")
            self.assertEqual(p_eco.power_mode, rg.MODE_ECO)
            self.assertEqual(p_eco.mode_override, rg.OVERRIDE_ECO)

            p_auto = gov.set_mode_override("auto")
            self.assertEqual(p_auto.power_mode, rg.MODE_ECO)
            self.assertEqual(p_auto.mode_override, rg.OVERRIDE_AUTO)
        finally:
            gov.stop()

        app = panel_app.app
        tok = app.config["TOKEN"]
        client = app.test_client()
        prev_ov = prr._replay_analyze_mgr._mode_override
        try:
            self.assertEqual(client.post("/recordings/replay/power-mode", data={"token": "bad", "mode": "turbo"}).status_code, 403)
            with mock.patch.object(rg, "is_apex_running", return_value=True):
                r1 = client.post("/recordings/replay/power-mode", data={"token": tok, "mode": "turbo"})
                self.assertEqual(r1.status_code, 200)
                d1 = r1.get_json()
                self.assertTrue(d1["ok"])
                self.assertEqual(d1["power_override"], "turbo")
                self.assertEqual(d1["power_mode"], rg.MODE_TURBO)
                self.assertTrue(d1["apex_running"])

                r2 = client.post("/recordings/replay/power-mode", data={"token": tok, "mode": "auto"})
                self.assertEqual(r2.status_code, 200)
                d2 = r2.get_json()
                self.assertEqual(d2["power_override"], "auto")
                self.assertEqual(d2["power_mode"], rg.MODE_ECO)
        finally:
            prr._replay_analyze_mgr.set_mode_override(prev_ov)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPostMatchReplay)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
