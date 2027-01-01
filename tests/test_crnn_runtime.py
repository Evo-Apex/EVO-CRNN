"""EVO-CRNN 热插拔运行时、38 格 DFA 与流式棘轮单元测试。"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import crnn_runtime as cr


def _make_logits_for_text(text: str, charset: str = cr.CHARSET_V2, high: float = 8.0) -> np.ndarray:
    c2i, _ = cr.charset_maps(charset)
    num_c = len(charset) + 1
    t_len = max(2 * len(text) + 1, 6)
    logits = np.full((1, num_c, 1, t_len), -4.0, dtype=np.float32)
    logits[0, cr.BLANK_INDEX, 0, :] = 3.0
    for idx, ch in enumerate(text):
        pos = idx * 2 + 1
        logits[0, :, 0, pos] = -4.0
        logits[0, c2i[ch], 0, pos] = high
    return logits


class TestCrnnRuntime(unittest.TestCase):
    def test_v31_dfa_leading_zero_clock_and_heading(self):
        # 缩圈时钟允许两位前导零 MM:SS 原有 duration 仍拒绝前导零
        clk_logits = _make_logits_for_text("01:15")
        v_ok = np.array([[[[5.0]]]], dtype=np.float32)
        dec_ring = cr.decode_batch_v2(clk_logits, fields=["ring_clock"], valid_logits=v_ok)[0]
        self.assertFalse(dec_ring.rejected)
        self.assertEqual(dec_ring.text, "01:15")
        self.assertEqual(cr.parse_clock_seconds(dec_ring.text), 75)

        dec_dur = cr.decode_batch_v2(clk_logits, fields=["survival_time"], valid_logits=v_ok)[0]
        self.assertTrue(dec_dur.rejected)

        # 指南针 0-359 允许前导零 超出 359 必须拒识
        h_ok = cr.decode_batch_v2(_make_logits_for_text("045"), fields=["compass_heading"], valid_logits=v_ok)[0]
        self.assertFalse(h_ok.rejected)
        self.assertEqual(h_ok.text, "045")

        h_bad = cr.decode_batch_v2(_make_logits_for_text("360"), fields=["compass_heading"], valid_logits=v_ok)[0]
        self.assertTrue(h_bad.rejected)

        # 低 valid_logit 必须拒识
        v_low = np.array([[[[-4.0]]]], dtype=np.float32)
        dec_low = cr.decode_batch_v2(_make_logits_for_text("2165"), fields=["damage"], valid_logits=v_low)[0]
        self.assertTrue(dec_low.rejected)

    def test_hot_swap_resolution_and_colorblind_priority(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bg = d / "conv_ctc_v2_15ch_bg_dist_zpad.onnx"
            pca = d / "conv_ctc_v2_15ch_pca_fast.onnx"
            bg.write_bytes(b"fake-bg")
            pca.write_bytes(b"fake-pca")

            # 默认优先 bg_dist_zpad
            self.assertEqual(cr.resolve_model_path(d, variant="auto", colorblind_mode="0"), bg)
            # 探测到开启色盲模式自动优先 pca_fast
            self.assertEqual(cr.resolve_model_path(d, variant="auto", colorblind_mode="2"), pca)
            # 显式指定覆盖自动选择
            self.assertEqual(cr.resolve_model_path(d, variant="bg_dist_zpad", colorblind_mode="2"), bg)
            self.assertEqual(cr.resolve_model_path(d, variant="pca_fast", colorblind_mode="0"), pca)

            # 缺失首选时回退另一枚可用权重
            bg.unlink()
            self.assertEqual(cr.resolve_model_path(d, variant="auto", colorblind_mode="0"), pca)

            # 无权重目录时优雅返回 None
            empty = d / "empty"
            empty.mkdir()
            old_env = os.environ.pop(cr.ENV_MODEL_DIR, None)
            try:
                self.assertIsNone(cr.resolve_model_path(empty))
                self.assertIsNone(cr.load_hot_inferencer(empty))
            finally:
                if old_env is not None:
                    os.environ[cr.ENV_MODEL_DIR] = old_env

    def test_read_game_priors_profile_cfg(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "profile.cfg"
            cfg.write_text(
                'colorblind_mode "2"\nhud_setting_minimapRotate "0"\n',
                encoding="utf-8",
            )
            priors = cr.read_game_priors(cfg)
            self.assertEqual(priors.get("colorblind_mode"), "2")
            self.assertIs(priors.get("minimap_rotate"), False)

    def test_damage_ratchet_and_fight_segmenter(self):
        tracker = cr.DamageStreamTracker()
        seg = cr.FightSegmenter(gap_timeout=6.0)
        seq = [
            (10.0, 120, 0),
            (10.3, 120, 0),   # 确认 120
            (10.6, 12, 0),    # 向下遮挡毛刺 必须忽略
            (10.9, 890, 0),   # 单帧暴涨毛刺 暂不确认
            (11.2, 120, 0),   # 回落原值 彻底中和向上尖刺
            (11.5, 280, 1),
            (11.8, 280, 1),   # 确认 280 与 1 杀
            (20.0, 410, 1),
            (20.3, 410, 1),   # 间隔超 6s 开第 2 波交火
        ]
        for t, dmg, k in seq:
            d = tracker.update(t, damage=dmg, kills=k)
            seg.ingest(t, segment_id=0, delta_damage=d["delta_damage"], delta_kills=d["delta_kills"])
        fights = seg.flush()
        self.assertEqual(tracker.damage_committed, 410)
        self.assertEqual(tracker.kills_committed, 1)
        self.assertEqual(len(fights), 2)
        self.assertEqual(fights[0].total_damage, 280)
        self.assertEqual(fights[0].kills_gained, 1)
        self.assertEqual(fights[1].total_damage, 130)

    def test_zero_damage_late_assist_never_spawns_empty_fight(self):
        seg = cr.FightSegmenter(gap_timeout=12.0)
        seg.ingest(10.0, segment_id=0, delta_damage=120, delta_kills=0, delta_assists=0)
        # 25 秒后延迟补刀助攻 +1 但伤害为 0 严禁新开空波次
        seg.ingest(35.0, segment_id=0, delta_damage=0, delta_kills=0, delta_assists=1)
        fights = seg.flush()
        self.assertEqual(len(fights), 1)
        self.assertEqual(fights[0].total_damage, 120)

    def test_real_onnx_cv2_dnn_if_env_model_dir_set(self):
        env_dir = os.environ.get(cr.ENV_MODEL_DIR, "").strip()
        if not env_dir or not Path(env_dir).is_dir():
            self.skipTest("未设置 EVO_CRNN_MODEL_DIR，跳过真权重实测")
        engine = cr.load_hot_inferencer(env_dir, variant="bg_dist_zpad", backend="cv2", threads=1)
        self.assertIsNotNone(engine)
        assert engine is not None
        self.assertEqual(engine.backend, "cv2")
        # 纯黑空白图在物理底噪地板下必须被稳定拒识 严守原则 4
        blank = np.zeros((28, 72, 3), dtype=np.uint8)
        dec = engine.infer_crops([blank], fields=["damage"], width=96)[0]
        self.assertTrue(dec.rejected)

    def test_hud_cropper_5x4_aspect_and_squads_locator(self):
        cropper = cr.CanonicalHudCropper()
        self.assertGreaterEqual(cropper.max_aspect, 9.5)
        self.assertTrue(cropper.dynamic_remaining_squads)
        rp_spec = next(f for f in cropper.cfg["fields"] if f["name"] == "rp_delta")
        self.assertEqual(rp_spec["bbox"], [-52, 0, -3, 26])
        from replay_vision.squads_locator import locate_remaining_squads_bbox
        blank = np.zeros((120, 585, 3), dtype=np.uint8)
        # 空白画布无斜边信号时必须稳定回退默认相对框
        box = locate_remaining_squads_bbox(blank, 340, 20, default_bbox=(-220, -3, -174, 28))
        self.assertEqual(box, (120, 17, 166, 48))

    def test_hud_cropper_c5a5635_three_guards(self):
        cropper = cr.CanonicalHudCropper()
        anchors = {a["name"]: a for a in cropper.cfg["anchors"]}
        self.assertEqual(anchors["player"]["search_box"], [240, 0, 545, 68])
        self.assertEqual(anchors["skull"]["search_box"], [0, 50, 290, 110])
        self.assertEqual(anchors["handshake"]["search_box"], [35, 50, 360, 110])
        self.assertEqual(anchors["damage"]["search_box"], [220, 50, 510, 110])
        # 纯黑和纯红零方差画面必须被积分图方差门控拦截 零误报锚点
        for fill in ((0, 0, 0), (15, 20, 180), (200, 200, 200)):
            flat = np.full((120, 585, 3), fill, dtype=np.uint8)
            self.assertEqual(cropper.crop_strip(flat), {})
        # _match_template_guarded 对零方差搜索区必须返回 -1.0
        tpl = np.array([[0.0, 10.0], [10.0, 0.0]], dtype=np.float32)
        flat_feat = np.full((20, 40), 5.0, dtype=np.float32)
        score, _ = cr._match_template_guarded(flat_feat, tpl)
        self.assertLess(score, 0.0)

    def test_hud_cropper_4caa183_rp_sign_and_damage_right(self):
        cropper = cr.CanonicalHudCropper()
        anchors = {a["name"]: a for a in cropper.cfg["anchors"]}
        fields = {f["name"]: f for f in cropper.cfg["fields"]}
        self.assertAlmostEqual(float(anchors["player"]["min_score"]), 0.74, places=2)
        self.assertEqual(fields["damage"]["bbox"], [39, -5, 132, 29])
        self.assertTrue(cropper.dynamic_damage_bbox)
        from replay_vision.damage_locator import locate_damage_bbox
        blank_dmg = np.zeros((120, 585, 3), dtype=np.uint8)
        # 空白画布无斜边信号时伤害动态框必须安全回退默认相对框
        self.assertEqual(
            locate_damage_bbox(blank_dmg, 300, 70, default_bbox=(39, -5, 132, 29)),
            (339, 65, 432, 99),
        )
        # rp_delta 与 xp_rp_shown 非零强制显式正负号 xp_combat_total 走 xp_signed 允许裸正数
        self.assertEqual(cr.field_kind_for_name("rp_delta"), "rp_delta")
        self.assertEqual(cr.field_kind_for_name("xp_rp_shown"), "rp_delta")
        self.assertEqual(cr.field_kind_for_name("xp_combat_total"), "xp_signed")
        self.assertFalse(cr._grammar_valid("rp_delta", "53"))
        self.assertTrue(cr._grammar_valid("rp_delta", "-53"))
        self.assertTrue(cr._grammar_valid("rp_delta", "+24"))
        self.assertTrue(cr._grammar_valid("rp_delta", "0"))
        self.assertTrue(cr._grammar_valid("xp_signed", "53"))
        # 三通道色差梯度兜底在纯等亮度红蓝交界处可产出非零梯度
        roi = np.zeros((40, 80, 3), dtype=np.uint8)
        roi[:, :40] = (180, 60, 60)
        roi[:, 40:] = (60, 60, 180)
        cfeat = cropper._color_feature_roi(roi)
        self.assertGreater(float(cfeat.max()), 10.0)

    def test_p0_1_slim_beats_legacy_pca_fast_for_colorblind(self):
        """校验瘦身权重优先于旧版色盲权重 缺失时色盲仍回退旧版"""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            slim = d / "conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx"
            legacy_bg = d / "conv_ctc_v2_15ch_bg_dist_zpad.onnx"
            legacy_pca = d / "conv_ctc_v2_15ch_pca_fast.onnx"
            slim.write_bytes(b"fake-slim")
            legacy_bg.write_bytes(b"fake-bg")
            legacy_pca.write_bytes(b"fake-pca")

            # 双权重共存时自动模式不得将色盲用户降级到旧版权重
            self.assertEqual(cr.resolve_model_path(d, variant="auto", colorblind_mode="2"), slim)
            self.assertEqual(cr.resolve_model_path(d, variant="auto", colorblind_mode="0"), slim)
            self.assertEqual(cr.resolve_model_path(d, variant="bg_dist_zpad", colorblind_mode="2"), slim)
            self.assertEqual(cr.resolve_model_path(d, variant="pca_fast", colorblind_mode="0"), legacy_pca)

            # 瘦身权重缺失时色盲模式仍选择旧版色盲权重
            slim.unlink()
            self.assertEqual(cr.resolve_model_path(d, variant="auto", colorblind_mode="2"), legacy_pca)
            self.assertEqual(cr.resolve_model_path(d, variant="auto", colorblind_mode="0"), legacy_bg)

    def test_p0_2_bare_xp_field_kinds_and_grammar(self):
        """校验裸经验字段映射与正负号语法边界"""
        self.assertEqual(cr.field_kind_for_name("rp_shown"), "rp_delta")
        self.assertFalse(cr._grammar_valid("rp_delta", "48"))
        self.assertTrue(cr._grammar_valid("rp_delta", "-48"))
        self.assertTrue(cr._grammar_valid("rp_delta", "+48"))
        self.assertTrue(cr._grammar_valid("rp_delta", "0"))

        for bare_key in ("combat_total", "bonus_total", "placement_total", "entry_fee"):
            self.assertEqual(cr.field_kind_for_name(bare_key), "xp_signed")
        self.assertTrue(cr._grammar_valid("xp_signed", "-48"))
        self.assertTrue(cr._grammar_valid("xp_signed", "48"))
        self.assertTrue(cr._grammar_valid("xp_signed", "+48"))
        self.assertTrue(cr._grammar_valid("xp_signed", "0"))

    def test_select_width_bucket_and_crop_strip_with_anchors(self):
        """校验动态宽度分桶与带锚点裁剪返回结构"""
        narrow = np.zeros((32, 24, 3), dtype=np.uint8)
        mid_64 = np.zeros((32, 48, 3), dtype=np.uint8)
        mid_96 = np.zeros((32, 72, 3), dtype=np.uint8)
        wide = np.zeros((32, 110, 3), dtype=np.uint8)
        ultra = np.zeros((32, 200, 3), dtype=np.uint8)

        self.assertEqual(cr.select_width_bucket([narrow]), 48)
        self.assertEqual(cr.select_width_bucket([narrow, mid_64]), 64)
        self.assertEqual(cr.select_width_bucket([mid_64, mid_96]), 96)
        self.assertEqual(cr.select_width_bucket([wide]), 128)
        self.assertEqual(cr.select_width_bucket([ultra]), 128)

        cropper = cr.CanonicalHudCropper()
        blank = np.zeros((120, 585, 3), dtype=np.uint8)
        crops, anchors_hit = cropper.crop_strip_with_anchors(blank)
        self.assertIsInstance(crops, dict)
        self.assertIsInstance(anchors_hit, dict)
        self.assertEqual(crops, {})
        self.assertEqual(anchors_hit, {})

        bad_aspect = np.zeros((120, 120, 3), dtype=np.uint8)
        self.assertEqual(cropper.crop_strip_with_anchors(bad_aspect), ({}, {}))

    def test_main_crnn_mode_and_reset_shared_inferencer(self):
        """校验主链路模式环境变量解析与共享缓存重置"""
        old_env = os.environ.get(cr.ENV_MAIN_CRNN)
        try:
            os.environ.pop(cr.ENV_MAIN_CRNN, None)
            self.assertEqual(cr.main_crnn_mode(), "primary")

            os.environ[cr.ENV_MAIN_CRNN] = "primary"
            self.assertEqual(cr.main_crnn_mode(), "primary")

            os.environ[cr.ENV_MAIN_CRNN] = "shadow"
            self.assertEqual(cr.main_crnn_mode(), "shadow")

            for off_val in ("off", "0", "false", "no", "disable", "disabled"):
                os.environ[cr.ENV_MAIN_CRNN] = off_val
                self.assertEqual(cr.main_crnn_mode(), "off")
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env

        cr._SHARED_INF_CACHE["sentinel_key"] = None
        cr.reset_shared_crnn_inferencer()
        self.assertEqual(cr._SHARED_INF_CACHE, {})


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCrnnRuntime)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
