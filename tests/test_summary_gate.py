from __future__ import annotations

import unittest

import cv2
import numpy as np

from preprocess.screen_cropper import detect_bars_universal
from preprocess.summary_gate import (
    SummaryTopAnchor,
    TopBannerStillnessGate,
    crop_summary_gated,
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


if __name__ == "__main__":
    unittest.main()
