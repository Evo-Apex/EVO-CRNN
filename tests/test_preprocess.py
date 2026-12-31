from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from preprocess import HudDetector, HudPreprocessor, load_layout_config
from preprocess.cli import main as cli_main
from preprocess.visualize import draw_overlay

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path(os.environ.get("EVO_POOL", "evo-pool"))
RED_REFERENCE = DATASET_ROOT / "files/bf/bf7ce434098ececf5eb7d6421c900a7079cdb73edcb6a5676c6d07e9909164b4.png"
LIGHT_REFERENCE = DATASET_ROOT / "files/09/09f24fd490c393a75cd48fea2fa6bb2ed3a68f4feee43cff3a83294e013e38df.png"


class PreprocessUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_layout_config()
        self.detector = HudDetector(self.config)

    def test_bundle_config_and_templates(self) -> None:
        self.assertEqual(len(self.config.anchors), 6)
        self.assertEqual(len(self.config.fields), 7)
        self.assertEqual(
            {a.name for a in self.config.anchors},
            {"player", "skull", "handshake", "participation", "damage", "rp"},
        )
        self.assertEqual(
            {f.name for f in self.config.fields},
            {
                "remaining_squads",
                "players",
                "kills",
                "assists",
                "participation",
                "damage",
                "rp_delta",
            },
        )
        for anchor in self.config.anchors:
            self.assertGreaterEqual(len(anchor.templates), 2)
            for path in anchor.templates:
                self.assertTrue(path.is_file(), path)
        manual_boxes = PROJECT_ROOT / "preprocess/assets/manual_boxes.json"
        self.assertTrue(manual_boxes.is_file())

    def test_aspect_gate(self) -> None:
        full_screen = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame = self.detector.detect(full_screen)
        self.assertEqual(frame.status, "skipped_aspect")
        self.assertIsNone(frame.canonical)

        ultra_flat = np.zeros((80, 1000, 3), dtype=np.uint8)
        frame_flat = self.detector.detect(ultra_flat)
        self.assertEqual(frame_flat.status, "skipped_aspect")
        self.assertIsNone(frame_flat.canonical)

    def test_stretched_5x4_hud_strip_accepted(self) -> None:
        # 校验 5 比 4 拉伸到 16 比 9 与 4 比 3 拉伸到 21 比 9 的扁平条带都能正常归一
        strip_5x4 = np.zeros((85, 585, 3), dtype=np.uint8)
        frame_5x4 = self.detector.detect(strip_5x4)
        self.assertEqual(frame_5x4.status, "ok")
        self.assertEqual(frame_5x4.canonical.shape[:2], (120, 585))

        strip_4x3_uw = np.zeros((90, 768, 3), dtype=np.uint8)
        frame_uw = self.detector.detect(strip_4x3_uw)
        self.assertEqual(frame_uw.status, "ok")
        self.assertEqual(frame_uw.canonical.shape[:2], (120, 585))

    def test_canonicalization_from_small_hud(self) -> None:
        small = np.zeros((90, 439, 3), dtype=np.uint8)
        frame = self.detector.detect(small)
        self.assertEqual(frame.status, "ok")
        self.assertEqual(frame.canonical.shape[:2], (120, 585))

    def test_all_anchors_reject_blank_hud(self) -> None:
        canvas = np.full((120, 585, 3), 80, dtype=np.uint8)
        frame = self.detector.detect(canvas)
        self.assertEqual(frame.status, "ok")
        self.assertFalse(any(a.accepted for a in frame.anchors.values()))

    @unittest.skipUnless(RED_REFERENCE.is_file(), "evo-pool reference image is not available")
    def test_red_reference_extracts_all_fields(self) -> None:
        preprocessor = HudPreprocessor(self.config)
        result = preprocessor.process_file(RED_REFERENCE)
        self.assertEqual(result.status, "ok")
        self.assertTrue(
            all(a.accepted for a in result.anchors.values()),
            {k: v.score for k, v in result.anchors.items()},
        )
        self.assertTrue(all(f.present for f in result.fields.values()))
        self.assertEqual(result.canonical_image.shape[:2], (120, 585))
        for name in ("players", "kills", "assists", "participation", "damage", "rp_delta"):
            crop = result.fields[name]
            self.assertIsNotNone(crop.image)
            self.assertGreaterEqual(crop.image.shape[0], 20, name)
            self.assertGreaterEqual(crop.image.shape[1], 20, name)

        overlay = draw_overlay(result, upscale=2)
        self.assertEqual(overlay.shape[0], 24 + 120 * 2)
        self.assertEqual(overlay.shape[1], 585 * 2)

    @unittest.skipUnless(LIGHT_REFERENCE.is_file(), "evo-pool reference image is not available")
    def test_light_reference_extracts_all_fields(self) -> None:
        preprocessor = HudPreprocessor(self.config)
        result = preprocessor.process_file(LIGHT_REFERENCE)
        self.assertEqual(result.status, "ok")
        self.assertTrue(all(a.accepted for a in result.anchors.values()))
        self.assertTrue(all(f.present for f in result.fields.values()))

    def test_excluded_id_filter_removes_single_image(self) -> None:
        if not RED_REFERENCE.is_file():
            self.skipTest("evo-pool reference image is not available")
        with tempfile.TemporaryDirectory() as tmp:
            exclude = Path(tmp) / "excluded.txt"
            exclude.write_text(RED_REFERENCE.stem + "\n", encoding="utf-8")
            out_dir = Path(tmp) / "out"
            code = cli_main([
                "--image", str(RED_REFERENCE),
                "--exclude-ids", str(exclude),
                "--out", str(out_dir),
            ])
            self.assertEqual(code, 0)
            summary = json.loads((out_dir / "summary.json").read_text())
            self.assertEqual(summary["images_total"], 0)
            self.assertEqual(summary["excluded_ids"], 1)

    @unittest.skipUnless(RED_REFERENCE.is_file(), "evo-pool reference image is not available")
    def test_cli_single_image_outputs_manifest_and_crops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            code = cli_main(
                [
                    "--image",
                    str(RED_REFERENCE),
                    "--out",
                    str(out_dir),
                    "--save-crops",
                    "--save-overlays",
                ]
            )
            self.assertEqual(code, 0)
            summary = json.loads((out_dir / "summary.json").read_text())
            self.assertEqual(summary["images_total"], 1)
            self.assertEqual(summary["ok_images"], 1)
            manifest = json.loads((out_dir / "manifest.jsonl").read_text().splitlines()[0])
            self.assertEqual(manifest["status"], "ok")
            self.assertTrue((out_dir / "crops/damage").is_dir())
            self.assertTrue(list((out_dir / "crops/damage").glob("*.png")))
            self.assertTrue(list((out_dir / "overlays").glob("*.jpg")))
            crop_rows = (out_dir / "crop_manifest.jsonl").read_text().splitlines()
            self.assertEqual(len(crop_rows), 7)
            self.assertNotIn('"field": "rank_division"', "\n".join(crop_rows))


if __name__ == "__main__":
    unittest.main()
