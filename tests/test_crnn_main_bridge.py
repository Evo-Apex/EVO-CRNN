"""主链路轻量识别桥接与回退契约单元测试"""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))

import crnn_main_bridge as bridge
import crnn_runtime as cr
import hud as hud_mod
import ocr
import replay_crops
import xp_page


class _FakeOcrEngine:
    def __init__(self, texts_by_call=None, default_text="", default_score=0.99):
        self.texts_by_call = list(texts_by_call or [])
        self.default_text = default_text
        self.default_score = default_score
        self.calls = 0

    def __call__(self, piece):
        idx = self.calls
        self.calls += 1
        if idx < len(self.texts_by_call):
            txt, sc = self.texts_by_call[idx]
        else:
            txt, sc = self.default_text, self.default_score
        if not txt:
            return SimpleNamespace(txts=(), scores=(), boxes=())
        return SimpleNamespace(txts=(txt,), scores=(sc,), boxes=(np.zeros((4, 2), dtype=np.float32),))


class _FakeCrnn:
    def __init__(self, mapping: dict[str, tuple[str, float, bool]]):
        self.mapping = mapping
        self.calls = 0
        self.last_fields: list[str] = []
        self.last_width = None

    def infer_crops(self, crops, *, fields=None, width=96, **_kwargs):
        self.calls += 1
        self.last_fields = list(fields or [])
        self.last_width = width
        out = []
        for fname in self.last_fields:
            text, conf, rejected = self.mapping.get(fname, ("", 0.0, True))
            out.append(
                cr.DecodedField(
                    text=text,
                    confidence=conf,
                    valid_prob=0.99 if not rejected else 0.1,
                    grammar_ok=not rejected,
                    grammar_delta=0.0 if not rejected else -5.0,
                    rejected=rejected,
                )
            )
        return out


class _FakeCropper:
    def __init__(self, crops: dict[str, np.ndarray], anchors_hit: dict[str, tuple[int, int, float]]):
        self._crops = crops
        self._anchors_hit = anchors_hit

    def crop_strip_with_anchors(self, _strip_bgr):
        return dict(self._crops), dict(self._anchors_hit)


class TestCrnnMainBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg_hud = ocr.load_config(hud_mod.CONFIG_NAME, "zh-CN")
        cls.cfg_xp_cn = ocr.load_config(xp_page.CONFIG_NAME, "zh-CN")
        cls.cfg_xp_tw = ocr.load_config(xp_page.CONFIG_NAME, "zh-TW")
        cls.cfg_xp_en = ocr.load_config(xp_page.CONFIG_NAME, "en")

    def _make_hud(self, engine):
        dummy_legends = SimpleNamespace(scaled=lambda _scale: {})
        return hud_mod.Hud(engine=engine, legends=dummy_legends, cfg=self.cfg_hud, lang="zh-CN")

    def _make_top_snip(self, *, custom: bool = False):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        top = self.cfg_hud["top_right"]
        snip = hud_mod.Snip(frame, top["box"], self.cfg_hud["base_resolution"], top.get("anchor"))
        snip.custom = custom
        return snip

    def test_fake_engine_never_triggers_crnn(self):
        """校验假引擎函数永不触发共享推理器"""
        fake_engine = _FakeOcrEngine(default_text="12", default_score=0.99)
        fake_xp_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        hud_inst = self._make_hud(fake_engine)
        snip = self._make_top_snip()

        with mock.patch.object(cr, "get_shared_crnn_inferencer") as spy_shared:
            self.assertEqual(bridge.resolve_main_crnn(fake_engine), ("off", None))
            hud_inst.read_top(snip)
            xp_page.read_rp(fake_engine, fake_xp_img, self.cfg_xp_cn)
            self.assertEqual(spy_shared.call_count, 0)

    def test_replay_crops_fallback_passes_pad_zero(self):
        """校验裁剪回退路径始终传递零填充参数"""
        hud_inst = self._make_hud(None)
        hud_inst._icon_outline = np.zeros((8, 8), dtype=np.float32)
        hud_inst._kp_icons = lambda _snip, _row: {"kills": (1500, 1520), "assists": (1580, 1600)}
        snip = self._make_top_snip(custom=True)
        pads: list[int | None] = []
        orig_crop = snip.crop

        def _spy_crop(roi, upscale=1, gray=True, pad=0):
            pads.append(pad)
            return orig_crop(roi, upscale=upscale, gray=gray, pad=pad)

        snip.crop = _spy_crop
        snip.region = lambda _roi: snip
        with (
            mock.patch.object(replay_crops, "get_canonical_hud_cropper", return_value=None),
            mock.patch.object(hud_mod, "_best_match_region", return_value=(0.95, 4, 2)),
        ):
            crops = replay_crops.extract_hud_field_crops(hud_inst, snip)

        self.assertIn("squads_left", crops)
        self.assertIn("damage", crops)
        self.assertIn("kills", crops)
        self.assertGreater(len(pads), 0)
        self.assertTrue(all(p == 0 for p in pads))

    def test_hud_read_top_primary_zero_ocr_and_per_field_fallback(self):
        """校验右上角主模式零回退 全锚点可见集与单字段回退"""
        piece = np.full((24, 64, 3), 128, dtype=np.uint8)
        all_crops = {
            "squads_left": piece,
            "rp_delta": piece,
            "damage": piece,
            "kills": piece,
            "assists": piece,
            "participation": piece,
        }
        all_anchors = {
            "player": (100, 20, 0.9),
            "rp": (400, 20, 0.9),
            "skull": (120, 70, 0.9),
            "handshake": (200, 70, 0.9),
            "participation": (280, 70, 0.9),
            "damage": (360, 70, 0.9),
        }
        ok_crnn = _FakeCrnn(
            {
                "squads_left": ("12", 0.97, False),
                "rp_delta": ("-24", 0.96, False),
                "damage": ("1234", 0.95, False),
                "kills": ("3", 0.98, False),
                "assists": ("1", 0.94, False),
                "participation": ("2", 0.93, False),
            }
        )
        engine_ok = _FakeOcrEngine()
        hud_inst = self._make_hud(engine_ok)
        snip = self._make_top_snip()

        with mock.patch.object(cr, "get_canonical_hud_cropper", return_value=_FakeCropper(all_crops, all_anchors)):
            values, scores, shown = hud_inst.read_top(snip, crnn=ok_crnn)

        self.assertEqual(engine_ok.calls, 0)
        self.assertEqual(values["squads_left"], 12)
        self.assertEqual(values["rp_delta"], -24)
        self.assertEqual(values["damage"], 1234)
        self.assertEqual(values["kills"], 3)
        self.assertEqual(values["assists"], 1)
        self.assertEqual(values["participation"], 2)
        self.assertEqual(scores["ranked_rp"], 0.96)
        self.assertEqual(shown, {"squads_left", "rp_delta", "damage", "kills", "assists", "participation"})

        # 缺失排位锚点时不得写入 ranked_rp
        no_rp_anchors = {k: v for k, v in all_anchors.items() if k != "rp"}
        with mock.patch.object(cr, "get_canonical_hud_cropper", return_value=_FakeCropper(all_crops, no_rp_anchors)):
            _, scores_no_rp, _ = hud_inst.read_top(snip, crnn=ok_crnn)
        self.assertNotIn("ranked_rp", scores_no_rp)

        # 仅伤害字段拒识时只回退伤害到旧引擎 其余字段保留主推理结果
        dmg_fail_crnn = _FakeCrnn(
            {
                "squads_left": ("10", 0.97, False),
                "rp_delta": ("+15", 0.96, False),
                "damage": ("", 0.0, True),
                "kills": ("2", 0.98, False),
                "assists": ("1", 0.94, False),
                "participation": ("0", 0.93, False),
            }
        )
        engine_fb = _FakeOcrEngine(default_text="777", default_score=0.98)
        hud_fb = self._make_hud(engine_fb)
        hud_fb._icon_outline = np.zeros((8, 8), dtype=np.float32)
        with (
            mock.patch.object(cr, "get_canonical_hud_cropper", return_value=_FakeCropper(all_crops, all_anchors)),
            mock.patch.object(hud_mod, "_best_match_region", return_value=(0.95, 4, 2)),
        ):
            fb_vals, fb_scores, fb_shown = hud_fb.read_top(snip, crnn=dmg_fail_crnn)

        self.assertEqual(engine_fb.calls, 1)
        self.assertEqual(fb_vals["squads_left"], 10)
        self.assertEqual(fb_vals["rp_delta"], 15)
        self.assertEqual(fb_vals["kills"], 2)
        self.assertEqual(fb_vals["damage"], 777)
        self.assertEqual(fb_scores["damage"], 0.98)
        self.assertIn("damage", fb_shown)

        # 无任何锚点命中时零次调用旧引擎且可见集为空
        engine_empty = _FakeOcrEngine()
        hud_empty = self._make_hud(engine_empty)
        with mock.patch.object(cr, "get_canonical_hud_cropper", return_value=_FakeCropper({}, {})):
            empty_vals, _, empty_shown = hud_empty.read_top(snip, crnn=ok_crnn)
        self.assertEqual(engine_empty.calls, 0)
        self.assertEqual(empty_shown, set())
        self.assertTrue(all(v is None for v in empty_vals.values()))

    def test_xp_read_rp_primary_algebraic_lock_and_fallback(self):
        """校验经验页代数锁定 跨三语言正则兼容与异常回退"""
        img = np.full((1080, 1920, 3), 64, dtype=np.uint8)
        ok_neg = _FakeCrnn(
            {
                "xp_rp_shown": ("-28", 0.97, False),
                "xp_combat_total": ("10", 0.96, False),
                "xp_bonus_total": ("2", 0.95, False),
                "xp_placement_total": ("-40", 0.98, False),
            }
        )
        for lang_tag, cfg in (("zh-CN", self.cfg_xp_cn), ("zh-TW", self.cfg_xp_tw), ("en", self.cfg_xp_en)):
            eng = _FakeOcrEngine()
            rp_val, raw = xp_page.read_rp(eng, img, cfg, crnn=ok_neg)
            self.assertEqual(eng.calls, 0, lang_tag)
            self.assertEqual(rp_val, -28, lang_tag)
            self.assertEqual(raw["rp_shown"], "-28", lang_tag)
            for key in ("combat_total", "bonus_total", "placement_total"):
                self.assertIsNotNone(re.match(cfg["patterns"]["points"], raw[key]), f"{lang_tag}:{key}:{raw[key]}")

        # 零值与正值格式核对
        ok_zero = _FakeCrnn(
            {
                "xp_rp_shown": ("0", 0.97, False),
                "xp_combat_total": ("20", 0.96, False),
                "xp_bonus_total": ("0", 0.95, False),
                "xp_placement_total": ("-20", 0.98, False),
            }
        )
        rp_z, raw_z = xp_page.read_rp(_FakeOcrEngine(), img, self.cfg_xp_cn, crnn=ok_zero)
        self.assertEqual(rp_z, 0)
        self.assertEqual(raw_z["rp_shown"], "0")

        # 代数和不匹配时回退旧引擎
        bad_sum = _FakeCrnn(
            {
                "xp_rp_shown": ("-20", 0.97, False),
                "xp_combat_total": ("10", 0.96, False),
                "xp_bonus_total": ("5", 0.95, False),
                "xp_placement_total": ("-40", 0.98, False),
            }
        )
        eng_sum_fb = _FakeOcrEngine(
            texts_by_call=[("+12", 0.99), ("10 RP", 0.99), ("2 RP", 0.99), ("0 RP", 0.99)]
        )
        rp_fb, _ = xp_page.read_rp(eng_sum_fb, img, self.cfg_xp_cn, crnn=bad_sum)
        self.assertEqual(eng_sum_fb.calls, 4)
        self.assertEqual(rp_fb, 12)

        # 单字段拒识时回退旧引擎
        one_rej = _FakeCrnn(
            {
                "xp_rp_shown": ("-28", 0.97, False),
                "xp_combat_total": ("", 0.0, True),
                "xp_bonus_total": ("2", 0.95, False),
                "xp_placement_total": ("-40", 0.98, False),
            }
        )
        eng_rej_fb = _FakeOcrEngine(
            texts_by_call=[("+5", 0.99), ("5 RP", 0.99), ("0 RP", 0.99), ("0 RP", 0.99)]
        )
        rp_rej, _ = xp_page.read_rp(eng_rej_fb, img, self.cfg_xp_cn, crnn=one_rej)
        self.assertEqual(eng_rej_fb.calls, 4)
        self.assertEqual(rp_rej, 5)

        # 显式传入自定义区域框时跳过主推理直接回退旧引擎
        calls_before_roi = ok_neg.calls
        eng_roi_fb = _FakeOcrEngine(
            texts_by_call=[("+9", 0.99), ("9 RP", 0.99), ("0 RP", 0.99), ("0 RP", 0.99)]
        )
        rp_roi, _ = xp_page.read_rp(
            eng_roi_fb,
            img,
            self.cfg_xp_cn,
            field_rois={"rp_shown": (830, 214, 170, 50)},
            crnn=ok_neg,
        )
        self.assertEqual(ok_neg.calls, calls_before_roi)
        self.assertEqual(eng_roi_fb.calls, 4)
        self.assertEqual(rp_roi, 9)

    def test_shadow_mode_runs_ocr_and_logs_diff(self):
        """校验影子模式保留旧引擎结果并在差异时记录日志"""
        old_env = os.environ.get(cr.ENV_MAIN_CRNN)
        os.environ[cr.ENV_MAIN_CRNN] = "shadow"
        try:
            piece = np.full((24, 64, 3), 128, dtype=np.uint8)
            crops = {"squads_left": piece}
            anchors = {"player": (100, 20, 0.9)}
            crnn_hud = _FakeCrnn({"squads_left": ("15", 0.97, False)})
            engine_hud = _FakeOcrEngine(default_text="14", default_score=0.99)
            hud_inst = self._make_hud(engine_hud)
            snip = self._make_top_snip()

            with (
                mock.patch.object(cr, "get_canonical_hud_cropper", return_value=_FakeCropper(crops, anchors)),
                mock.patch.object(bridge, "log_crnn_ab_diff") as spy_log,
            ):
                vals, _, _ = hud_inst.read_top(snip, crnn=crnn_hud)

            self.assertGreater(engine_hud.calls, 0)
            self.assertEqual(vals["squads_left"], 14)
            self.assertTrue(
                any(call.args[:3] == ("hud_top", "squads_left", 15) and call.args[4] == 14 for call in spy_log.call_args_list)
            )

            img = np.full((1080, 1920, 3), 64, dtype=np.uint8)
            crnn_xp = _FakeCrnn(
                {
                    "xp_rp_shown": ("-28", 0.97, False),
                    "xp_combat_total": ("10", 0.96, False),
                    "xp_bonus_total": ("2", 0.95, False),
                    "xp_placement_total": ("-40", 0.98, False),
                }
            )
            eng_xp = _FakeOcrEngine(
                texts_by_call=[("+10", 0.99), ("10 RP", 0.99), ("0 RP", 0.99), ("0 RP", 0.99)]
            )
            with mock.patch.object(bridge, "log_crnn_ab_diff") as spy_log_xp:
                rp_val, _ = xp_page.read_rp(eng_xp, img, self.cfg_xp_cn, crnn=crnn_xp)

            self.assertEqual(eng_xp.calls, 4)
            self.assertEqual(rp_val, 10)
            spy_log_xp.assert_called_once_with("xp_rp", "rp_delta", -28, None, 10, None)
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCrnnMainBridge)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
