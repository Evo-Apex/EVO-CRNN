from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from preprocess import (
    HudDetector,
    HudPreprocessor,
    load_layout_config,
    locate_damage_bbox,
    locate_remaining_squads_bbox,
)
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
        # 校验 5 比 4 拉伸到 16 比 9 与 21 比 9 的扁平条带都能正常归一
        strip_5x4 = np.zeros((85, 585, 3), dtype=np.uint8)
        frame_5x4 = self.detector.detect(strip_5x4)
        self.assertEqual(frame_5x4.status, "ok")
        self.assertEqual(frame_5x4.canonical.shape[:2], (120, 585))

        strip_4x3_uw = np.zeros((90, 768, 3), dtype=np.uint8)
        frame_uw = self.detector.detect(strip_4x3_uw)
        self.assertEqual(frame_uw.status, "ok")
        self.assertEqual(frame_uw.canonical.shape[:2], (120, 585))

        strip_5x4_uw = np.zeros((64, 592, 3), dtype=np.uint8)
        frame_5x4_uw = self.detector.detect(strip_5x4_uw)
        self.assertEqual(frame_5x4_uw.status, "ok")
        self.assertEqual(frame_5x4_uw.canonical.shape[:2], (120, 585))

    def test_rp_delta_bottom_trim_excludes_badge_border(self) -> None:
        # 校验局内 RP 框底边收紧至 26 像素 避开段位徽章底边红线与色盲品红条
        rp_spec = next(f for f in self.config.fields if f.name == "rp_delta")
        self.assertEqual(rp_spec.bbox, (-52, 0, -3, 26))
        dmg_spec = next(f for f in self.config.fields if f.name == "damage")
        self.assertEqual(dmg_spec.bbox, (39, -5, 132, 29))
        player_spec = self.config.anchor_map()["player"]
        self.assertAlmostEqual(player_spec.min_score, 0.74, places=3)

    def test_player_search_box_covers_shifted_wildcard_positions(self) -> None:
        # 校验扩宽后的玩家锚点搜索窗覆盖 2560x1600 外卡纵向下移与右移位置
        player_spec = self.config.anchor_map()["player"]
        self.assertEqual(player_spec.search_box, (240, 0, 545, 68))

        tpl = self.detector._templates["player"][0]
        th, tw = tpl.shape[:2]
        for px, py in ((365, 31), (510, 35)):
            feat = np.zeros((120, 585), dtype=np.float32)
            feat[py : py + th, px : px + tw] = tpl
            dets = self.detector._detect_anchors(feat)
            self.assertTrue(dets["player"].accepted, (px, py, dets["player"].score))
            self.assertEqual(dets["player"].bbox[0], px)
            self.assertEqual(dets["player"].bbox[1], py)

    def test_rp_color_sobel_fallback_recovers_isoluminant_red_on_cyan(self) -> None:
        # 构造灰度等亮度但红蓝色彩对比强烈的排位分画布 验证色差梯度兜底生效
        bg_bgr = np.array([230.0, 120.0, 45.0], dtype=np.float32)
        fg_bgr = np.array([45.0, 59.0, 235.0], dtype=np.float32)
        canvas = np.broadcast_to(bg_bgr.astype(np.uint8), (120, 585, 3)).copy()
        # 用等灰度亮度的红字绘制排位分标签 灰度图几乎无边界而红蓝通道梯度清晰
        mask = np.zeros((120, 585), dtype=np.uint8)
        cv2.putText(mask, "RP", (529, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 3, cv2.LINE_AA)
        alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
        blended = canvas.astype(np.float32) * (1.0 - alpha) + fg_bgr[None, None, :] * alpha
        canvas = np.clip(blended, 0, 255).astype(np.uint8)

        gray_roi = self.detector.feature_map(canvas)[65:120, 450:585]
        color_roi = self.detector._color_feature_roi(canvas[65:120, 450:585])
        self.assertLess(float(gray_roi.max()), 10.0)
        self.assertGreater(float(color_roi.max()), 200.0)
        gray_only = self.detector._detect_anchors(self.detector.feature_map(canvas), canonical_bgr=None)["rp"]
        with_color = self.detector.detect(canvas).anchors["rp"]
        self.assertGreater(with_color.score, gray_only.score + 0.3)
        self.assertTrue(with_color.accepted)

    def test_pubs_and_custom_shifted_anchors_with_flat_guard(self) -> None:
        # 校验普通匹配与自定义局右移图标均可命中 且纯色零方差区域不会产出虚假高分
        def _paste_template(feat: np.ndarray, name: str, x: int, y: int) -> None:
            tpl = self.detector._templates[name][0]
            th, tw = tpl.shape[:2]
            feat[y : y + th, x : x + tw] = tpl

        # 构造普通匹配右移布局 无参与图标且无排位分图标
        feat_pubs = np.zeros((120, 585), dtype=np.float32)
        _paste_template(feat_pubs, "player", 365, 14)
        _paste_template(feat_pubs, "skull", 122, 67)
        _paste_template(feat_pubs, "handshake", 194, 68)
        _paste_template(feat_pubs, "damage", 300, 69)
        dets_pubs = self.detector._detect_anchors(feat_pubs)
        self.assertTrue(dets_pubs["player"].accepted)
        self.assertTrue(dets_pubs["skull"].accepted)
        self.assertEqual(dets_pubs["skull"].bbox[0], 122)
        self.assertTrue(dets_pubs["handshake"].accepted)
        self.assertEqual(dets_pubs["handshake"].bbox[0], 194)
        self.assertTrue(dets_pubs["damage"].accepted)
        self.assertEqual(dets_pubs["damage"].bbox[0], 300)
        self.assertFalse(dets_pubs["participation"].accepted)
        self.assertFalse(dets_pubs["rp"].accepted)

        # 构造自定义局无右侧模式徽章整行右移约一百像素布局
        feat_custom = np.zeros((120, 585), dtype=np.float32)
        _paste_template(feat_custom, "player", 465, 14)
        _paste_template(feat_custom, "skull", 233, 67)
        _paste_template(feat_custom, "handshake", 298, 68)
        _paste_template(feat_custom, "damage", 404, 69)
        dets_custom = self.detector._detect_anchors(feat_custom)
        self.assertTrue(dets_custom["player"].accepted)
        self.assertEqual(dets_custom["player"].bbox[0], 465)
        self.assertTrue(dets_custom["skull"].accepted)
        self.assertEqual(dets_custom["skull"].bbox[0], 233)
        self.assertTrue(dets_custom["handshake"].accepted)
        self.assertEqual(dets_custom["handshake"].bbox[0], 298)
        self.assertTrue(dets_custom["damage"].accepted)
        self.assertEqual(dets_custom["damage"].bbox[0], 404)

        # 验证仅存在伤害图标时 握手图标不会跨界误吸附到伤害位置
        feat_dmg_only = np.zeros((120, 585), dtype=np.float32)
        _paste_template(feat_dmg_only, "player", 365, 14)
        _paste_template(feat_dmg_only, "damage", 300, 69)
        dets_dmg = self.detector._detect_anchors(feat_dmg_only)
        self.assertTrue(dets_dmg["damage"].accepted)
        self.assertFalse(dets_dmg["handshake"].accepted)
        self.assertFalse(dets_dmg["skull"].accepted)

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

    @staticmethod
    def _make_synthetic_squads_canvas(
        bevel_x_mid: int,
        digit_widths: tuple[int, ...],
        *,
        ax: int = 365,
        ay: int = 14,
        outer_red_bevel: bool = False,
    ) -> np.ndarray:
        # 构造模拟规范画布 包含斜平行四边形胶囊 亮白左斜边 数字块 暗沟与右侧语言标签
        canvas = np.full((120, 585, 3), 38, dtype=np.uint8)
        y_top, y_bot = ay - 4, ay + 29
        mid_y = (y_top + y_bot) // 2
        # 绘制半透明深灰胶囊底色与顶部底部边框
        for y in range(y_top, y_bot):
            lx = int(round(bevel_x_mid - (y - mid_y) * 0.58))
            rx = int(round((ax - 12) - (y - mid_y) * 0.58))
            if lx < rx:
                canvas[y, max(0, lx) : min(585, rx)] = (66, 66, 70)
            if 0 <= lx < 584:
                canvas[y, lx : lx + 2] = (230, 230, 235)
        if outer_red_bevel:
            # 模拟毒圈警告外侧平行红框装饰斜边 验证不会错误吸附到外红框
            outer_xm = bevel_x_mid - 22
            for y in range(y_top, y_bot):
                ox = int(round(outer_xm - (y - mid_y) * 0.58))
                lx = int(round(bevel_x_mid - (y - mid_y) * 0.58))
                if ox < lx:
                    canvas[y, max(0, ox) : min(585, lx)] = (25, 25, 130)
                if 0 <= ox < 584:
                    canvas[y, ox : ox + 2] = (240, 240, 245)

        # 绘制紧贴左斜边内侧的数字笔画 两位数字间保留三像素窄缝
        cur_x = bevel_x_mid + 13
        for idx, dw in enumerate(digit_widths):
            if idx > 0:
                cur_x += 3
            canvas[ay + 4 : ay + 22, cur_x : cur_x + dw] = (248, 248, 248)
            cur_x += dw

        # 保留十二像素字间距暗沟后绘制右侧语言标签文字块
        lbl_x = cur_x + 12
        while lbl_x + 14 < ax - 24:
            canvas[ay + 4 : ay + 22, lbl_x : lbl_x + 12] = (240, 240, 240)
            lbl_x += 16
        return canvas

    def test_locate_remaining_squads_language_agnostic_shifts(self) -> None:
        # 验证繁中短标签右移 简中长标签 宽两位数以及吃毒外红框干扰下均能精准包住完整数字
        ax, ay = 365, 14
        # 模拟繁中短标签两位数 右移约二十五像素
        can_tw = self._make_synthetic_squads_canvas(158, (10, 14), ax=ax, ay=ay)
        x1, y1, x2, y2 = locate_remaining_squads_bbox(can_tw, ax, ay)
        self.assertLessEqual(x1, 171)
        self.assertGreaterEqual(x2, 198)
        self.assertLessEqual(x2, 209)
        self.assertEqual((y1, y2), (11, 42))

        # 模拟简中宽两位数与吃毒外红框干扰斜线 校验不腰斩且不吸附外红框
        can_cn_red = self._make_synthetic_squads_canvas(
            130, (16, 16), ax=ax, ay=ay, outer_red_bevel=True
        )
        rx1, _, rx2, _ = locate_remaining_squads_bbox(can_cn_red, ax, ay)
        self.assertGreaterEqual(rx1, 128)
        self.assertLessEqual(rx1, 143)
        self.assertGreaterEqual(rx2, 178)
        self.assertLessEqual(rx2, 189)

        # 空白纯色低对比画面必须安全回退默认相对框
        blank = np.full((120, 585, 3), 80, dtype=np.uint8)
        fb = locate_remaining_squads_bbox(blank, ax, ay, default_bbox=(-220, -3, -174, 28))
        self.assertEqual(fb, (145, 11, 191, 42))

    @staticmethod
    def _make_synthetic_damage_canvas(
        bevel_x_bot: int,
        digit_widths: tuple[int, ...],
        *,
        ax: int = 300,
        ay: int = 69,
        outside_bgr: tuple[int, int, int] = (242, 246, 250),
        semi_edge_x_bot: int | None = None,
    ) -> np.ndarray:
        # 构造模拟伤害胶囊规范画布 包含左对齐白色数字 六十度右斜边与胶囊外亮天
        canvas = np.full((120, 585, 3), outside_bgr, dtype=np.uint8)
        y1, y2 = ay - 5, ay + 29
        for y in range(y1, y2):
            rx = int(round(bevel_x_bot + (y2 - 1 - y) * 0.58))
            canvas[y, max(0, ax + 34) : min(585, rx)] = (62, 60, 72)
            if semi_edge_x_bot is not None:
                sx = int(round(semi_edge_x_bot + (y2 - 1 - y) * 0.58))
                if sx < rx:
                    canvas[y, max(0, sx) : min(585, rx)] = (108, 106, 118)
            if 0 <= rx < 583:
                canvas[y, rx : rx + 2] = (238, 238, 242)

        cur_x = ax + 41
        for idx, dw in enumerate(digit_widths):
            if idx > 0:
                cur_x += 3
            canvas[ay + 6 : ay + 22, cur_x : cur_x + dw] = (250, 250, 250)
            cur_x += dw
        return canvas

    def test_locate_damage_bbox_trims_bright_sky_and_protects_digits(self) -> None:
        # 验证两位数伤害在亮天外缘下紧贴右斜边裁切 避免右界亮天反相背景取样
        ax, ay = 300, 69
        can_2d = self._make_synthetic_damage_canvas(ax + 74, (13, 13), ax=ax, ay=ay)
        x1, y1, x2, y2 = locate_damage_bbox(can_2d, ax, ay)
        self.assertEqual((x1, y1, y2), (ax + 39, ay - 5, ay + 29))
        self.assertGreaterEqual(x2, ax + 89)
        self.assertLessEqual(x2, ax + 98)

        # 验证四位数在胶囊内存在半透明亮墙斜线干扰时仍被竖直笔画守卫完整保护
        can_4d = self._make_synthetic_damage_canvas(
            ax + 106,
            (12, 12, 12, 12),
            ax=ax,
            ay=ay,
            semi_edge_x_bot=ax + 72,
        )
        dx1, _, dx2, _ = locate_damage_bbox(can_4d, ax, ay)
        self.assertEqual(dx1, ax + 39)
        self.assertGreaterEqual(dx2, ax + 120)

        # 验证低对比纯色画布安全回退默认相对框
        blank = np.full((120, 585, 3), 80, dtype=np.uint8)
        fb = locate_damage_bbox(blank, ax, ay, default_bbox=(39, -5, 132, 29))
        self.assertEqual(fb, (ax + 39, ay - 5, ax + 132, ay + 29))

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
