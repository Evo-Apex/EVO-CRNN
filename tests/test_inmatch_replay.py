"""Unit tests for post-match in-match cropper, ring clock solver, and compass reader."""

from __future__ import annotations

import time
import unittest

import cv2
import numpy as np

from model.decode_v2 import FIELD_GRAMMAR_RE, decode_batch_v2, field_kind_for_name
from preprocess.compass_reader import (
    CompassReading,
    bridge_compass_sequence,
    circular_diff_deg,
    detect_minimap_rotation_mode,
    estimate_compass_strip_shift_px,
)
from preprocess.inmatch_cropper import (
    COMPASS_HEADING_ROI,
    COMPASS_STRIP_ROI,
    MINIMAP_ROI,
    RING_CLOCK_CLOSE_ROI,
    RING_CLOCK_WAIT_ROI,
    RING_CLOSING_BAR_ROI,
    RING_PHASE_BADGE_ROI,
    RingClockSample,
    _load_ring_phase_templates,
    crop_inmatch_regions,
    detect_ring_closing_bar,
    has_minimap_frame,
    read_ring_phase_badge,
    read_ring_phase_badge_crop,
    solve_ring_clock_timeline,
)


class InMatchReplayTests(unittest.TestCase):
    def test_decode_v2_ring_clock_and_compass_heading_grammar(self) -> None:
        self.assertEqual(field_kind_for_name("ring_clock"), "ring_clock")
        self.assertEqual(field_kind_for_name("ring_clock_wait"), "ring_clock")
        self.assertEqual(field_kind_for_name("ring_clock_close"), "ring_clock")
        self.assertEqual(field_kind_for_name("compass_heading"), "compass_heading")
        self.assertEqual(field_kind_for_name("heading_deg"), "compass_heading")
        # 确认既有字段映射不受影响
        self.assertEqual(field_kind_for_name("summary_survival_time"), "duration")
        self.assertEqual(field_kind_for_name("damage"), "integer")

        rc_re = FIELD_GRAMMAR_RE["ring_clock"]
        for ok in ("00:46", "01:13", "00:00", "4:15", "1:28", "59:59"):
            self.assertIsNotNone(rc_re.fullmatch(ok), msg=ok)
        for bad in ("60:00", "01:60", "001:10", "12:5", "", "00:4"):
            self.assertIsNone(rc_re.fullmatch(bad), msg=bad)

        # 原有 duration 仍继续拒绝前导零格式
        self.assertIsNone(FIELD_GRAMMAR_RE["duration"].fullmatch("00:46"))
        self.assertIsNotNone(FIELD_GRAMMAR_RE["duration"].fullmatch("0:46"))

        ch_re = FIELD_GRAMMAR_RE["compass_heading"]
        for deg in range(0, 360):
            self.assertIsNotNone(ch_re.fullmatch(str(deg)), msg=str(deg))
            self.assertIsNotNone(ch_re.fullmatch(f"{deg:03d}"), msg=f"{deg:03d}")
            if deg < 100:
                self.assertIsNotNone(ch_re.fullmatch(f"{deg:02d}"), msg=f"{deg:02d}")
        for bad_deg in range(360, 1000):
            self.assertIsNone(ch_re.fullmatch(str(bad_deg)), msg=str(bad_deg))
        for bad in ("", "0000", "0360", "-1", "12:3"):
            self.assertIsNone(ch_re.fullmatch(bad), msg=bad)

        # 原有 integer 仍继续拒绝前导零 045
        self.assertIsNone(FIELD_GRAMMAR_RE["integer"].fullmatch("045"))
        self.assertIsNotNone(FIELD_GRAMMAR_RE["integer"].fullmatch("45"))

        # 构造伪造 logits 验证 decode_batch_v2 对 ring_clock 与 compass_heading 的端到端解码
        from model.charset import CHARSET_V2, charset_maps

        c2i, _ = charset_maps(CHARSET_V2)
        logits = np.full((20, 2, len(CHARSET_V2) + 1), -8.0, dtype=np.float32)
        logits[:, :, 0] = 8.0
        for t, ch in enumerate("00:46"):
            logits[t * 2 + 1, 0, 0] = -8.0
            logits[t * 2 + 1, 0, c2i[ch]] = 8.0
        for t, ch in enumerate("045"):
            logits[t * 2 + 1, 1, 0] = -8.0
            logits[t * 2 + 1, 1, c2i[ch]] = 8.0
        valid_logits = np.array([5.0, 5.0], dtype=np.float32)
        out = decode_batch_v2(
            logits,
            fields=["ring_clock", "compass_heading"],
            valid_logits=valid_logits,
        )
        self.assertFalse(out[0].rejected)
        self.assertEqual(out[0].text, "00:46")
        self.assertFalse(out[1].rejected)
        self.assertEqual(out[1].text, "045")

    def test_detect_ring_closing_bar_and_crop_shapes(self) -> None:
        # 纯黑空图不触发缩圈条
        blank = np.zeros((24, 244, 3), dtype=np.uint8)
        closing, ratio = detect_ring_closing_bar(blank)
        self.assertFalse(closing)
        self.assertEqual(ratio, 0.0)

        # 模拟左侧持续橙红进度条触发缩圈状态
        bar = np.full((24, 244, 3), (35, 35, 35), dtype=np.uint8)
        bar[5:17, 2:140] = (40, 95, 215)
        closing2, ratio2 = detect_ring_closing_bar(bar)
        self.assertTrue(closing2)
        self.assertGreater(ratio2, 0.45)

        # 模拟仅 2% 橙色填充但带全宽白框的刚开缩进度条
        bar_empty = np.full((16, 244, 3), (40, 40, 45), dtype=np.uint8)
        bar_empty[1, 4:240] = (210, 210, 210)
        bar_empty[13, 4:240] = (210, 210, 210)
        closing3, ratio3 = detect_ring_closing_bar(bar_empty)
        self.assertTrue(closing3)
        self.assertGreater(ratio3, 0.70)

        # 4 比 3 拉伸帧反拉伸后小地图应恢复近似正方形 且无白框图被 has_minimap_frame 拒识
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        mm_blank, _ = has_minimap_frame(frame, aspect="16:9", bars=None)
        self.assertFalse(mm_blank)
        # 在 16 比 9 基准小地图位置绘出上下白边与右中段白刻度
        frame_mm = np.full((1080, 1920, 3), 45, dtype=np.uint8)
        frame_mm[48, 60:285] = 220
        frame_mm[290, 60:285] = 220
        frame_mm[110:230, 293] = 220
        mm_ok, _ = has_minimap_frame(frame_mm, aspect="16:9", bars=None)
        self.assertTrue(mm_ok)

        crops = crop_inmatch_regions(frame, aspect="4:3-stretch", bars=None)
        mh, mw = crops.minimap.shape[:2]
        self.assertAlmostEqual(mw / max(1, mh), 1.0, delta=0.05)

    def test_minimap_layout_json_matches_constants(self) -> None:
        import json
        from pathlib import Path

        cfg_path = Path(__file__).resolve().parents[1] / "preprocess" / "assets" / "minimap_layout.json"
        self.assertTrue(cfg_path.exists())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        regs = cfg["regions"]
        self.assertEqual(tuple(regs["minimap"]["roi"]), MINIMAP_ROI)
        self.assertEqual(tuple(regs["ring_closing_bar"]["roi"]), RING_CLOSING_BAR_ROI)
        self.assertEqual(tuple(regs["ring_clock_wait"]["roi"]), RING_CLOCK_WAIT_ROI)
        self.assertEqual(tuple(regs["ring_clock_close"]["roi"]), RING_CLOCK_CLOSE_ROI)
        self.assertEqual(tuple(regs["compass_strip"]["roi"]), COMPASS_STRIP_ROI)
        self.assertEqual(tuple(regs["compass_heading"]["roi"]), COMPASS_HEADING_ROI)

    def test_ring_clock_ransac_phase_lock_denoise_and_backfill(self) -> None:
        # 模拟 30 秒等待倒计时 中间穿插 10 秒天空过曝丢失和 2 帧错误读数
        samples: list[RingClockSample] = []
        t_zero = 120.0
        for sec in range(0, 30):
            t = float(sec)
            true_rem = int(t_zero - t)
            if 10 <= sec <= 19:
                raw = None
            elif sec == 5:
                raw = "09:59"
            elif sec == 24:
                raw = "00:01"
            else:
                m, s = divmod(true_rem, 60)
                raw = f"{m:02d}:{s:02d}"
            samples.append(RingClockSample(t=t, raw_text=raw, ring_closing=False, confidence=0.95))

        solved = solve_ring_clock_timeline(samples)
        self.assertEqual(len(solved), 30)
        for sec, item in enumerate(solved):
            self.assertTrue(item.locked)
            self.assertEqual(item.ring_clock_sec, int(t_zero - sec))

        # 仅 1 帧孤立噪声不锁相 严守不确定输出 None
        noisy = [
            RingClockSample(t=0.0, raw_text="01:20", ring_closing=False),
            RingClockSample(t=1.0, raw_text=None, ring_closing=False),
            RingClockSample(t=2.0, raw_text="03:11", ring_closing=False),
        ]
        solved_noisy = solve_ring_clock_timeline(noisy)
        self.assertTrue(all(not x.locked and x.ring_clock is None for x in solved_noisy))

    def test_compass_1d_phase_correlation_and_dropout_bridge(self) -> None:
        # 构造周期刻度加非周期主方向纹理的虚拟指南针长带
        rng = np.random.default_rng(42)
        world_w = 1800
        h = 36
        canvas = np.full((h, world_w, 3), 90, dtype=np.uint8)
        px_per_deg = 5.0
        for deg in range(0, 360, 15):
            x = int(deg * px_per_deg)
            cv2.line(canvas, (x, 4), (x, 16), (235, 235, 235), 2)
        for deg, lbl in ((0, "N"), (45, "NE"), (90, "E"), (135, "SE"), (180, "S"), (270, "W")):
            x = int(deg * px_per_deg)
            cv2.putText(canvas, lbl, (x - 8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (250, 250, 250), 2)
        canvas = np.clip(canvas.astype(np.int16) + rng.integers(-6, 7, size=canvas.shape), 0, 255).astype(np.uint8)

        def render_strip(heading_deg: float, width: int = 600) -> np.ndarray:
            cx = int(round((heading_deg % 360.0) * px_per_deg))
            xs = (np.arange(width) - width // 2 + cx) % world_w
            return canvas[:, xs, :].copy()

        s0 = render_strip(100.0)
        s1 = render_strip(107.0)
        # 预热一次消除首次 FFT 初始化抖动
        dx, resp = estimate_compass_strip_shift_px(s0, s1)
        t0 = time.perf_counter()
        for _ in range(50):
            dx, resp = estimate_compass_strip_shift_px(s0, s1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        # 朝向增加 7 度 刻度向左移动 -35 px
        self.assertAlmostEqual(dx, -35.0, delta=0.8)
        self.assertGreater(resp, 0.35)
        self.assertLess(elapsed_ms, 2.0)

        # 测试 6 帧序列 中间 2 帧过曝丢失通过在线自标定桥接恢复
        true_headings = [90.0, 96.0, 102.0, 109.0, 115.0, 120.0]
        t_secs = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]
        strips = [render_strip(hd) for hd in true_headings]
        raw_readings = [
            CompassReading(90.0, "90", 0.99, 0.99, "crnn"),
            CompassReading(96.0, "96", 0.99, 0.99, "crnn"),
            CompassReading(None, "", 0.0, 0.0, "none"),
            CompassReading(None, "", 0.0, 0.0, "none"),
            CompassReading(115.0, "115", 0.99, 0.99, "crnn"),
            CompassReading(120.0, "120", 0.99, 0.99, "crnn"),
        ]
        bridged, est_ppd = bridge_compass_sequence(raw_readings, strips, t_secs)
        self.assertAlmostEqual(est_ppd, px_per_deg, delta=0.25)
        for idx in (2, 3):
            self.assertEqual(bridged[idx].source, "phase_bridge")
            self.assertIsNotNone(bridged[idx].heading_deg)
            err = abs(circular_diff_deg(bridged[idx].heading_deg, true_headings[idx]))
            self.assertLess(err, 1.2)

    def test_detect_minimap_rotation_mode_synthetic(self) -> None:
        # 生成高纹理虚拟底图块 验证固定北向与旋转模式的区分能力 叠加静态中心视锥干扰
        sz = 128
        rng = np.random.default_rng(7)
        base = np.full((sz, sz, 3), 50, dtype=np.uint8)
        for _ in range(45):
            x0, y0 = int(rng.integers(10, 108)), int(rng.integers(10, 108))
            w0, h0 = int(rng.integers(6, 18)), int(rng.integers(6, 18))
            col = int(rng.integers(110, 210))
            cv2.rectangle(base, (x0, y0), (x0 + w0, y0 + h0), (col, col, col), -1)
            cv2.rectangle(base, (x0, y0), (x0 + w0, y0 + h0), (30, 30, 30), 1)

        headings = [0.0, 22.0, 46.0, 72.0, 98.0]
        fixed_crops = [base.copy() for _ in headings]
        mode_fixed, _ = detect_minimap_rotation_mode(fixed_crops, headings)
        self.assertEqual(mode_fixed, "fixed_north")

        c = (sz - 1) / 2.0
        rot_crops = []
        for h in headings:
            patch = cv2.warpAffine(base, cv2.getRotationMatrix2D((c, c), h, 1.0), (sz, sz))
            # 叠加旋转模式下固定朝上的中心玩家箭头与视锥边线 验证抗静态前景干扰
            cv2.line(patch, (64, 64), (30, 22), (225, 225, 225), 2)
            cv2.line(patch, (64, 64), (98, 22), (225, 225, 225), 2)
            rot_crops.append(patch)
        mode_rot, _ = detect_minimap_rotation_mode(rot_crops, headings)
        self.assertEqual(mode_rot, "rotate")

    def test_ring_clock_sub10s_decimal_alias_guard(self) -> None:
        # 复现实机缩圈最后十秒小数点误读成冒号的完整尾段序列 验证全部被过滤并顺延归零
        raw_seq = [
            (366.0, "0:13", True),
            (367.0, "0:12", True),
            (368.0, "0:11", True),
            (369.0, "0:10", True),
            (370.0, "9:22", True),
            (371.0, "8:23", True),
            (372.0, None, True),
            (373.0, None, True),
            (374.0, "5:22", True),
            (375.0, "4:21", True),
            (376.0, "3:21", True),
            (377.0, "2:22", True),
            (378.0, "1:21", True),
            (379.0, "0:21", True),
            (380.0, "0:00", True),
            (381.0, "0:00", True),
            (382.0, None, True),
            (385.0, "01:58", False),
            (386.0, "01:57", False),
            (387.0, "01:56", False),
        ]
        samples = [
            RingClockSample(t=t, raw_text=txt, ring_closing=cls, confidence=0.98)
            for t, txt, cls in raw_seq
        ]
        solved = solve_ring_clock_timeline(samples)
        self.assertEqual(len(solved), len(raw_seq))
        # 从十三秒一路严格递减至零秒 无任何九分二十二秒或四分二十一秒别名泄漏
        for i in range(14):
            self.assertTrue(solved[i].locked, msg=f"idx={i}")
            self.assertEqual(solved[i].ring_clock_sec, 13 - i, msg=f"idx={i}")
        # 归零滞留读数保留零秒 空白尾帧返回空值 不伪造零
        self.assertEqual(solved[14].ring_clock_sec, 0)
        self.assertEqual(solved[15].ring_clock_sec, 0)
        self.assertIsNone(solved[16].ring_clock_sec)
        # 下一轮等待态重新锁相
        self.assertEqual(solved[17].ring_clock, "01:58")
        self.assertEqual(solved[19].ring_clock, "01:56")

    def test_minimap_vo_dual_path_sign_parity_and_rotation(self) -> None:
        from preprocess.minimap_vo import estimate_trajectory_odometry

        # 生成高纹理大图并沿已知北向玩家轨迹裁出九十六乘九十六小地图块
        rng = np.random.default_rng(123)
        world = np.full((320, 320, 3), 55, dtype=np.uint8)
        for _ in range(220):
            x0, y0 = int(rng.integers(10, 295)), int(rng.integers(10, 295))
            w0, h0 = int(rng.integers(6, 20)), int(rng.integers(6, 20))
            col = int(rng.integers(95, 215))
            cv2.rectangle(world, (x0, y0), (x0 + w0, y0 + h0), (col, col, col), -1)
            cv2.rectangle(world, (x0, y0), (x0 + w0, y0 + h0), (30, 30, 30), 1)

        # 玩家向东加四像素向南加二像素移动 地形相对玩家反向移动
        positions = [(140.0 + i * 4.0, 140.0 + i * 2.0) for i in range(6)]
        bgr_frames = []
        gray_frames = []
        png_frames = []
        for cx, cy in positions:
            M = np.float32([[1.0, 0.0, 47.5 - cx], [0.0, 1.0, 47.5 - cy]])
            patch = cv2.warpAffine(world, M, (96, 96), flags=cv2.INTER_LINEAR)
            bgr_frames.append(patch)
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            gray_frames.append(gray)
            ok, buf = cv2.imencode(".png", gray)
            self.assertTrue(ok)
            png_frames.append(buf.tobytes())

        t_secs = [i * 0.5 for i in range(6)]
        segs = [0] * 6
        steps_bgr = estimate_trajectory_odometry(bgr_frames, t_secs, segs, minimap_rotate=False)
        steps_gray = estimate_trajectory_odometry(gray_frames, t_secs, segs, minimap_rotate=False)
        steps_png = estimate_trajectory_odometry(png_frames, t_secs, segs, minimap_rotate=False)

        # 灰度与彩色输入以及无损压缩字节输出完全一致
        self.assertEqual(steps_bgr, steps_gray)
        self.assertEqual(steps_bgr, steps_png)
        self.assertEqual(steps_bgr[0].method, "anchor")
        for s in steps_bgr[1:]:
            self.assertEqual(s.state, "locked")
            self.assertIsNotNone(s.dx_px)
            self.assertIsNotNone(s.dy_px)
            self.assertAlmostEqual(s.dx_px, 4.0, delta=0.15)
            self.assertAlmostEqual(s.dy_px, 2.0, delta=0.15)
        self.assertAlmostEqual(steps_bgr[-1].cum_x_px, 20.0, delta=0.4)
        self.assertAlmostEqual(steps_bgr[-1].cum_y_px, 10.0, delta=0.4)

        # 旋转模式反旋测试 朝向持续旋转且中间夹杂朝向缺失帧时仍能依靠刚体光流无断点还原北向位移
        headings = [0.0, 12.0, 24.0, 36.0, 52.0, 68.0]
        rot_frames = []
        for g, h in zip(gray_frames, headings):
            # 旋转小地图朝向 h 时地形相对正北逆时针旋转 h 度
            rm = cv2.getRotationMatrix2D((47.5, 47.5), h, 1.0)
            rot_frames.append(cv2.warpAffine(g, rm, (96, 96), flags=cv2.INTER_LINEAR))
        steps_rot = estimate_trajectory_odometry(
            rot_frames, t_secs, segs, headings_deg=headings, minimap_rotate=True
        )
        self.assertAlmostEqual(steps_rot[-1].cum_x_px, 20.0, delta=1.5)
        self.assertAlmostEqual(steps_rot[-1].cum_y_px, 10.0, delta=1.5)

        # 中间帧指南针过曝丢失时刚体光流自动递推朝向 不断帧不丢步
        headings_gap = [0.0, 12.0, None, None, 52.0, 68.0]
        steps_rot_gap = estimate_trajectory_odometry(
            rot_frames, t_secs, segs, headings_deg=headings_gap, minimap_rotate=True
        )
        for s in steps_rot_gap[1:]:
            self.assertNotEqual(s.state, "lost")
        self.assertAlmostEqual(steps_rot_gap[-1].cum_x_px, 20.0, delta=2.0)
        self.assertAlmostEqual(steps_rot_gap[-1].cum_y_px, 10.0, delta=2.0)

        # 分段切换与超长断档校验 不跨段连线 断档返回空值失锁
        segs_split = [0, 0, 0, 1, 1, 1]
        t_gap = [0.0, 0.5, 6.5, 7.0, 7.5, 8.0]
        steps_split = estimate_trajectory_odometry(gray_frames, t_gap, segs_split, minimap_rotate=False)
        self.assertEqual(steps_split[2].state, "lost")
        self.assertIsNone(steps_split[2].dx_px)
        self.assertEqual(steps_split[3].method, "anchor")
        self.assertEqual(steps_split[3].cum_x_px, 0.0)

    def test_ring_phase_badge_6_templates_and_rejection(self) -> None:
        loaded = _load_ring_phase_templates()
        self.assertIsNotNone(loaded)
        assert loaded is not None
        tpl_flat, rounds = loaded
        self.assertEqual(rounds.tolist(), [1, 2, 3, 4, 5, 6])

        # 用内置 6 模板构造带偏移与外圈白环的合成徽章 验证全 6 圈识别精确且拒绝空白或缩圈态
        from preprocess.inmatch_cropper import RING_PHASE_TEMPLATES_PATH

        tpl_u8 = np.load(RING_PHASE_TEMPLATES_PATH, allow_pickle=False)["templates_u8"]
        for k in range(6):
            badge = np.full((32, 32, 3), (38, 42, 46), dtype=np.uint8)
            cv2.circle(badge, (16, 18), 11, (240, 240, 240), 2)
            cv2.circle(badge, (16, 18), 9, (22, 24, 26), -1)
            patch = np.clip(tpl_u8[k].astype(np.float32) * 0.9 + 24.0, 0, 255).astype(np.uint8)
            badge[12:25, 11:22] = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
            pred, sc = read_ring_phase_badge_crop(badge)
            self.assertEqual(pred, k + 1, msg=f"round={k+1} score={sc}")
            self.assertGreater(sc, 0.85)

        # 纯黑空图与无白环亮色背景必须拒识
        pred_blank, _ = read_ring_phase_badge_crop(np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertIsNone(pred_blank)
        pred_noise, _ = read_ring_phase_badge_crop(np.full((32, 32, 3), 210, dtype=np.uint8))
        self.assertIsNone(pred_noise)
        # 缩圈态显式短路直接返回空
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pred_close, _ = read_ring_phase_badge(frame, aspect="16:9", bars=None, ring_closing=True)
        self.assertIsNone(pred_close)


if __name__ == "__main__":
    unittest.main()
