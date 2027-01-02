from __future__ import annotations

import unittest

import cv2
import numpy as np

from preprocess.screen_cropper import ScreenMapping, detect_bars_universal
from preprocess.summary_gate import (
    DEFAULT_MIN_INNER_SPAN,
    SummaryTopAnchor,
    TopBannerStillnessGate,
    _match_template_guarded,
    _neutralize_banner_border_stripes,
    crop_summary_gated,
    has_banner_toast_occlusion,
    has_card_hover_occlusion,
    has_foreground_signal,
)


class SummaryGateTests(unittest.TestCase):
    def test_universal_bars_handles_asymmetric_letterbox_without_false_crop(self) -> None:
        # 构造 16:10 画布含上下不对称黑边 顶 104 像素 底 116 像素 验证能精准识别且不误裁纯正常图
        frame = np.full((1250, 2000, 3), 90, dtype=np.uint8)
        frame[:104, :, :] = 2
        frame[1250 - 116 :, :, :] = 1
        bars = detect_bars_universal(frame)
        self.assertIsNotNone(bars)
        assert bars is not None
        self.assertAlmostEqual(bars[0], 0.0, places=3)
        self.assertAlmostEqual(bars[1], 104 / 1250, places=3)
        self.assertAlmostEqual(bars[2], 0.0, places=3)
        self.assertAlmostEqual(bars[3], 104 / 1250, places=3)

        # 正常无黑边图仅底栏最末 12 像素偏暗 不得误判为黑边
        normal = np.full((1080, 1920, 3), 80, dtype=np.uint8)
        normal[-12:, :, :] = 0
        self.assertIsNone(detect_bars_universal(normal))

    def test_has_foreground_signal_rejects_gold_watermark_accepts_digits(self) -> None:
        # 冠军金条加微弱暗水印色差约 12 应直接拦截
        gold = np.full((64, 160, 3), (18, 72, 92), dtype=np.uint8)
        gold[:8, :, :] = (28, 102, 130)
        gold[18:50, 68:78] = (22, 82, 104)
        self.assertFalse(has_foreground_signal(gold))

        # 真实浅色文字在灰底上色差大于 80 应正常放行
        real = np.full((64, 160, 3), (45, 45, 45), dtype=np.uint8)
        cv2.putText(real, "10", (42, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (220, 220, 220), 3)
        self.assertTrue(has_foreground_signal(real))

    def test_top_anchor_templates_loaded_and_rejects_blank_banner(self) -> None:
        anchor = SummaryTopAnchor()
        self.assertTrue(anchor.available)
        blank = np.full((1080, 1920, 3), (18, 72, 92), dtype=np.uint8)
        res = anchor.locate_placement(blank, aspect="16:9", bars=None)
        self.assertEqual(res.status, "no_prefix")
        self.assertIsNone(res.crop_bgr)

    def test_top_banner_stillness_gate_tracks_motion_to_rest(self) -> None:
        gate = TopBannerStillnessGate()
        f1 = np.full((1080, 1920, 3), 30, dtype=np.uint8)
        f2 = f1.copy()
        f2[150:200, 1600:1700] = 220
        f3 = f2.copy()
        self.assertFalse(gate.is_still(f1, aspect="16:9", bars=None))
        self.assertFalse(gate.is_still(f2, aspect="16:9", bars=None))
        self.assertTrue(gate.is_still(f3, aspect="16:9", bars=None))

    def test_crop_summary_gated_skips_empty_teammates_and_mode_fields(self) -> None:
        blank = np.full((1080, 1920, 3), 25, dtype=np.uint8)
        crops, skipped = crop_summary_gated(blank, aspect="16:9", bars=None, skip_fields=("revives", "respawns"))
        self.assertEqual(len(crops), 0)
        self.assertEqual(skipped.get("summary_revives"), "mode_skipped")
        self.assertEqual(skipped.get("summary_left_damage"), "empty_teammate_slot")

    def test_screen_mapping_pure_vbars_prevents_false_ultrawide_dx(self) -> None:
        # 纯上下黑边且比例未确认时 禁止误入带鱼屏分支产生右移
        for bar_y in (0.0833, 0.0454, 0.1094):
            m = ScreenMapping.create((1440, 2560, 3), anchor="center", game_aspect=None, bars=(0.0, bar_y, 0.0, bar_y))
            self.assertEqual(m.dx, 0.0)
            self.assertAlmostEqual(m.sy, 1440 * (1.0 - 2.0 * bar_y) / 1200.0, places=4)

        # 不匹配窄比例的纯上下黑边亦不得产生超宽右移
        m_clamp = ScreenMapping.create((1080, 1920, 3), anchor="center", game_aspect=None, bars=(0.0, 0.18, 0.0, 0.18))
        self.assertEqual(m_clamp.dx, 0.0)

        # 真正 21 比 9 超宽画面仍保留右移语义
        m_uw = ScreenMapping.create((1440, 3440, 3), anchor="center", game_aspect=None, bars=None)
        self.assertGreater(m_uw.dx, 0.0)

    def test_neutralize_banner_border_stripes_replaces_bright_red_edges(self) -> None:
        # 构造顶底高亮纯红边框线 验证仅替换外缘带且不改形状
        piece = np.full((77, 220, 3), (18, 58, 162), dtype=np.uint8)
        piece[:11, :, :] = (8, 46, 203)
        piece[66:, :, :] = (7, 47, 199)
        piece[28:50, 90:110, :] = (230, 230, 230)
        cleaned = _neutralize_banner_border_stripes(piece)
        self.assertEqual(cleaned.shape, piece.shape)
        self.assertEqual(cleaned.dtype, np.uint8)
        self.assertLess(abs(float(np.median(cleaned[:11, :, 2])) - 162.0), 2.0)
        self.assertLess(abs(float(np.median(cleaned[66:, :, 2])) - 162.0), 2.0)
        self.assertTrue(np.array_equal(cleaned[28:50, 90:110], piece[28:50, 90:110]))

        # 过矮裁片直接返回拷贝不做改动
        tiny = np.full((12, 40, 3), (0, 0, 240), dtype=np.uint8)
        tiny_out = _neutralize_banner_border_stripes(tiny)
        self.assertTrue(np.array_equal(tiny_out, tiny))
        self.assertIsNot(tiny_out, tiny)

    def test_has_banner_toast_occlusion_detects_magenta_and_dark_toast(self) -> None:
        # 暖红金正常横幅不得误触
        clean = np.full((66, 160, 3), (22, 62, 145), dtype=np.uint8)
        cv2.putText(clean, "14", (48, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (240, 240, 240), 3)
        self.assertFalse(has_banner_toast_occlusion(clean))

        # 霓虹洋红角标应命中遮挡
        mag = clean.copy()
        mag[:18, 120:160] = (78, 0, 231)
        self.assertTrue(has_banner_toast_occlusion(mag))

        # 深灰平坦弹窗条带上方白字且下沿存在阶跃应命中遮挡
        toast = np.full((66, 136, 3), (12, 12, 14), dtype=np.uint8)
        toast[:28, :] = (40, 39, 40)
        cv2.putText(toast, "CLIP", (8, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1)
        cv2.putText(toast, "14", (40, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (240, 240, 240), 3)
        self.assertTrue(has_banner_toast_occlusion(toast))

    def test_has_card_hover_occlusion_detects_corner_box_only(self) -> None:
        # 暗底卡片左下角侵入亮灰直角框悬停面板应命中遮挡
        card = np.full((49, 184, 3), (10, 8, 8), dtype=np.uint8)
        cv2.putText(card, "674", (42, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 245, 245), 2)
        card[24:26, :66] = (170, 170, 170)
        card[24:, 65:67] = (170, 170, 170)
        card[26:, :65] = (40, 42, 46)
        self.assertTrue(has_card_hover_occlusion(card))

        # 正常清晰暗底数字卡片不得误触
        clean = np.full((49, 184, 3), (10, 8, 8), dtype=np.uint8)
        cv2.putText(clean, "674", (42, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 245, 245), 2)
        self.assertFalse(has_card_hover_occlusion(clean))

    def test_guarded_template_matcher_suppresses_flat_regions(self) -> None:
        # 纯平零方差区域必须被抑制为负一 不得抢占真实纹理峰值
        reg = np.zeros((40, 80), dtype=np.float32)
        tpl = np.zeros((10, 10), dtype=np.float32)
        tpl[2:8, 2:8] = 12.0
        tpl -= tpl.mean()
        reg[15:25, 45:55] = tpl
        res = _match_template_guarded(reg, tpl)
        self.assertEqual(float(res[0, 0]), -1.0)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        self.assertGreater(max_val, 0.99)
        self.assertEqual(max_loc, (45, 15))

    def test_min_inner_span_default_and_no_prefix_squad_kills_gate(self) -> None:
        self.assertEqual(DEFAULT_MIN_INNER_SPAN, 18.0)
        # 构造无前缀但小队总击杀高对比画面 必须拦截并标为 no_prefix
        mixtape = np.full((1080, 1920, 3), 25, dtype=np.uint8)
        cv2.putText(mixtape, "973", (1716, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (235, 235, 235), 4)
        crops, skipped = crop_summary_gated(mixtape, aspect="16:9", bars=None)
        self.assertNotIn("summary_squad_kills", crops)
        self.assertEqual(skipped.get("summary_squad_kills"), "no_prefix")

        # 构造卡片悬停遮挡画面 必须拦截并标为 occluded_overlay
        hovered = np.full((1080, 1920, 3), 10, dtype=np.uint8)
        x0, y0 = 748, 479
        hovered[y0 + 20 : y0 + 22, x0 : x0 + 50] = (170, 170, 170)
        hovered[y0 + 20 : y0 + 37, x0 + 49 : x0 + 51] = (170, 170, 170)
        hovered[y0 + 22 : y0 + 37, x0 : x0 + 49] = (44, 46, 50)
        crops2, skipped2 = crop_summary_gated(hovered, aspect="16:9", bars=None)
        self.assertNotIn("summary_damage", crops2)
        self.assertEqual(skipped2.get("summary_damage"), "occluded_overlay")

    def test_16x10_canvas_with_16x9_letterbox_bars_keeps_16x9(self) -> None:
        # 画布本身为十六比十且上下各带百分之五黑边时 内画布为真实十六比九 绝不能误压为十六比十
        m = ScreenMapping.create((1600, 2560, 3), anchor="top", game_aspect=None, bars=(0.0, 0.05, 0.0, 0.05))
        self.assertAlmostEqual(m.dx, 0.0, places=4)
        self.assertAlmostEqual(m.dy, 0.0, places=4)
        self.assertAlmostEqual(m.sx, 2560.0 / 1920.0, places=4)
        self.assertAlmostEqual(m.sy, (1600.0 * 0.90) / 1080.0, places=4)


if __name__ == "__main__":
    unittest.main()
