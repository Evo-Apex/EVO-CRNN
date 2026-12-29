from __future__ import annotations

import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class PreprocessCropTests(unittest.TestCase):
    def test_bg_dist_preserves_equiluminant_red_on_gray(self) -> None:
        from model.preprocess_crop import crop_bgr_to_tensor

        # Gray panel (75, 75, 75) with equiluminant-like red text (30, 30, 210) in BGR.
        img = np.full((32, 64, 3), 75, dtype=np.uint8)
        img[8:24, 16:48] = (30, 30, 210)
        t_gray = crop_bgr_to_tensor(img, input_mode="1ch_gray")
        t_dist = crop_bgr_to_tensor(img, input_mode="1ch_bg_dist")
        self.assertEqual(t_gray.shape, (1, 32, 96))
        self.assertEqual(t_dist.shape, (1, 32, 96))
        # Background distance must strongly separate red text from gray panel.
        fg_dist = float(t_dist[0, 10:22, 20:44].mean())
        bg_dist = float(t_dist[0, 0:4, 0:60].mean())
        self.assertGreater(fg_dist - bg_dist, 0.7)

    def test_bg_dist_preserves_white_and_black_on_red_panel(self) -> None:
        from model.preprocess_crop import crop_bgr_to_tensor

        for text_bgr in ((255, 255, 255), (20, 20, 20)):
            img = np.full((32, 64, 3), (30, 30, 200), dtype=np.uint8)
            img[8:24, 16:48] = text_bgr
            t_dist = crop_bgr_to_tensor(img, input_mode="1ch_bg_dist")
            fg_dist = float(t_dist[0, 10:22, 20:44].mean())
            bg_dist = float(t_dist[0, 0:4, 0:60].mean())
            self.assertGreater(fg_dist - bg_dist, 0.7)

    def test_all_input_modes_shapes(self) -> None:
        from model.preprocess_crop import INPUT_MODES, crop_bgr_to_tensor, input_channels_for_mode

        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(34, 48, 3), dtype=np.uint8)
        for mode in INPUT_MODES:
            t = crop_bgr_to_tensor(img, height=32, width=96, input_mode=mode, augment_shift=True)
            self.assertEqual(t.shape, (input_channels_for_mode(mode), 32, 96))
            self.assertEqual(t.dtype, np.float32)


@unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
class ModelTests(unittest.TestCase):
    def test_charset_roundtrip(self) -> None:
        from model.charset import CHARSET, NUM_CLASSES, decode_text, encode_text

        self.assertEqual(CHARSET, "0123456789+-?")
        self.assertEqual(NUM_CLASSES, 14)
        text = "-48+?10"
        self.assertEqual(decode_text(encode_text(text)), text)

    def test_crnn_and_conv_ctc_output_shapes(self) -> None:
        from model.charset import NUM_CLASSES
        from model.conv_ctc import ConvCTC
        from model.crnn import CRNN

        for in_ch in (1, 2):
            model = CRNN(num_classes=NUM_CLASSES, in_channels=in_ch).eval()
            self.assertEqual(model.in_channels, in_ch)
            with torch.no_grad():
                logits = model(torch.randn(2, in_ch, 32, 96))
            self.assertEqual(tuple(logits.shape), (24, 2, 14))

            fast_model = ConvCTC(num_classes=NUM_CLASSES, in_channels=in_ch).eval()
            self.assertLess(sum(p.numel() for p in fast_model.parameters()), 90_000)
            with torch.no_grad():
                fast_logits = fast_model(torch.randn(2, in_ch, 32, 96))
            self.assertEqual(tuple(fast_logits.shape), (24, 2, 14))

    def test_conv_ctc_handles_non_32_heights(self) -> None:
        from model.charset import NUM_CLASSES
        from model.conv_ctc import ConvCTC

        fast_model = ConvCTC(num_classes=NUM_CLASSES, in_channels=1).eval()
        with torch.no_grad():
            logits_48 = fast_model(torch.randn(2, 1, 48, 96))
        self.assertEqual(tuple(logits_48.shape), (24, 2, 14))
        with self.assertRaises(ValueError):
            fast_model(torch.randn(1, 1, 16, 96))


class SplitAndDetectorRegressionTests(unittest.TestCase):
    def test_split_dedup_preserves_transitive_match_keys(self) -> None:
        from data_pipeline.split import deduplicate_and_group_rows

        rows = [
            {"id": "001", "field": "kills", "text": "1"},
            {"id": "002", "field": "kills", "text": "1"},
            {"id": "003", "field": "kills", "text": "2"},
        ]
        source_rows = {
            "001": {"id": "001", "sha256": "aaa111", "match_key": ""},
            "002": {"id": "002", "sha256": "aaa111", "match_key": "match_alpha"},
            "003": {"id": "003", "sha256": "bbb222", "match_key": "match_alpha"},
        }
        deduped, groups, file_matches, skipped = deduplicate_and_group_rows(rows, source_rows)
        self.assertEqual(skipped, 1)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(list(groups.keys()), ["match_alpha"])
        self.assertEqual({r["id"] for r in groups["match_alpha"]}, {"001", "003"})
        self.assertEqual(file_matches["aaa111"], {"match_alpha"})

    def test_fast_early_exit_does_not_break_below_min_score(self) -> None:
        from preprocess.detector import HudDetector
        from preprocess.layout import AnchorSpec, CanvasSpec, LayoutConfig, MatcherSpec

        # Build a tiny synthetic feature map where template 1 scores ~0.78 (< min_score=0.85)
        # and template 2 matches identically (score=1.0). With early_exit_threshold=0.70,
        # detector must NOT exit on template 1 and falsely reject the anchor.
        rng = np.random.default_rng(123)
        feat = rng.uniform(0.0, 255.0, size=(40, 40)).astype(np.float32)
        tpl2 = feat[10:22, 10:22].copy()
        tpl1 = (tpl2 + rng.normal(0.0, 52.0, size=tpl2.shape)).clip(0.0, 255.0).astype(np.float32)

        from pathlib import Path

        detector = object.__new__(HudDetector)
        detector.fast_early_exit = True
        detector.early_exit_threshold = 0.70
        detector.config = LayoutConfig(
            canvas=CanvasSpec(width=40, height=40, min_aspect_ratio=0.5, max_aspect_ratio=2.0),
            matcher=MatcherSpec(blur_ksize=3, sobel_ksize=3),
            anchors=(),
            fields=(),
            config_path=Path("test.json"),
        )

        anchor = AnchorSpec(
            name="player",
            templates=(Path("player_red.png"), Path("player_light.png")),
            search_box=(0, 0, 40, 40),
            min_score=0.85,
        )
        detector._templates = {"player": (tpl1, tpl2)}
        det = detector._match_anchor(anchor, feat, 40, 40)
        self.assertTrue(det.accepted)
        self.assertEqual(det.template, "player_light.png")
        self.assertGreater(det.score, 0.99)


if __name__ == "__main__":
    unittest.main()
