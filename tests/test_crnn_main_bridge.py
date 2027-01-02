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
import summary_page
import teammates
import xp_page
from replay_vision import summary_gate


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
        cls.cfg_sum = ocr.load_config(summary_page.CONFIG_NAME, "zh-CN")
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
            spy_log_xp.assert_called_once_with("xp_rp", "rp_delta", -28, 0.95, 10, None)
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env

    def test_summary_gate_templates_and_universal_bars(self):
        """校验总结页顶栏模板可用性与通用黑边检测"""
        self.assertTrue(summary_gate.get_shared_summary_top_anchor().available)

        full_frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)
        self.assertIsNone(summary_gate.detect_bars_universal(full_frame))

        letterbox = np.zeros((1080, 1920, 3), dtype=np.uint8)
        letterbox[135:945, :, :] = 120
        lb_bars = summary_gate.detect_bars_universal(letterbox)
        self.assertIsNotNone(lb_bars)
        self.assertAlmostEqual(lb_bars[0], 0.0, places=3)
        self.assertAlmostEqual(lb_bars[1], 135 / 1080, places=3)
        self.assertAlmostEqual(lb_bars[2], 0.0, places=3)
        self.assertAlmostEqual(lb_bars[3], 135 / 1080, places=3)

        pillarbox = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pillarbox[:, 240:1680, :] = 120
        pb_bars = summary_gate.detect_bars_universal(pillarbox)
        self.assertIsNotNone(pb_bars)
        self.assertAlmostEqual(pb_bars[0], 240 / 1920, places=3)
        self.assertAlmostEqual(pb_bars[1], 0.0, places=3)
        self.assertAlmostEqual(pb_bars[2], 240 / 1920, places=3)
        self.assertAlmostEqual(pb_bars[3], 0.0, places=3)

    def test_summary_read_primary_sliding_suppression_memo_and_fallback(self):
        """校验总结页主推理 缓存复用 滑入抑制 单字段回退与影子模式"""
        img = np.full((1080, 1920, 3), 64, dtype=np.uint8)
        piece = np.full((24, 64, 3), 128, dtype=np.uint8)
        all_names = (
            "summary_placement",
            "summary_squad_kills",
            "summary_kda",
            "summary_damage",
            "summary_survival_time",
            "summary_revives",
            "summary_respawns",
        )
        all_crops = {k: piece for k in all_names}
        ok_map = {
            "summary_placement": ("4", 0.98, False),
            "summary_squad_kills": ("9", 0.97, False),
            "summary_kda": ("3/1/2", 0.99, False),
            "summary_damage": ("1234", 0.96, False),
            "summary_survival_time": ("12:34", 0.95, False),
            "summary_revives": ("1", 0.94, False),
            "summary_respawns": ("0", 0.93, False),
        }
        fake_crnn = _FakeCrnn(ok_map)
        eng_ok = _FakeOcrEngine()
        memo: dict = {}

        with mock.patch.object(summary_gate, "crop_summary_gated", return_value=(all_crops, {})):
            res, probs = summary_page.read_summary(eng_ok, img, self.cfg_sum, memo=memo, crnn=fake_crnn)

        self.assertEqual(eng_ok.calls, 0)
        self.assertEqual(probs, [])
        self.assertTrue(all(r["status"] == "ok" for r in res.values()))
        self.assertEqual(res["kda"]["value"], (3, 1, 2))
        self.assertEqual(res["damage"]["value"], 1234)
        self.assertEqual(res["survival_time"]["value"], "12:34")
        self.assertEqual(res["placement"]["value"], 4)
        self.assertEqual(res["squad_kills"]["value"], 9)
        self.assertEqual(res["revives"]["value"], 1)
        self.assertEqual(res["respawns"]["value"], 0)

        # 同图同缓存二次读取命中复用 不重复调用主推理器
        calls_after_first = fake_crnn.calls
        with mock.patch.object(summary_gate, "crop_summary_gated", return_value=(all_crops, {})):
            res_reused, _ = summary_page.read_summary(eng_ok, img, self.cfg_sum, memo=memo, crnn=fake_crnn)
        self.assertEqual(eng_ok.calls, 0)
        self.assertEqual(fake_crnn.calls, calls_after_first)
        self.assertTrue(all(r.get("reused") is True for r in res_reused.values()))

        # 右缘截断与滑入期门控抑制时不唤醒旧引擎
        sup_crops = {k: piece for k in all_names if k not in ("summary_placement", "summary_squad_kills")}
        sup_skipped = {"summary_placement": "edge_clipped", "summary_squad_kills": "placement_sliding"}
        eng_sup = _FakeOcrEngine()
        with mock.patch.object(summary_gate, "crop_summary_gated", return_value=(sup_crops, sup_skipped)):
            res_sup, _ = summary_page.read_summary(eng_sup, img, self.cfg_sum, memo={}, crnn=_FakeCrnn(ok_map))
        self.assertEqual(eng_sup.calls, 0)
        self.assertEqual(res_sup["placement"]["status"], "not_found")
        self.assertEqual(res_sup["squad_kills"]["status"], "not_found")
        self.assertEqual(res_sup["damage"]["status"], "ok")

        # 缺失前缀连续前两次压制 第三次才允许回退旧引擎
        np_crops = {k: piece for k in all_names if k != "summary_placement"}
        np_skipped = {"summary_placement": "no_prefix"}
        memo_np: dict = {}
        eng_np = _FakeOcrEngine(default_text="7", default_score=0.99)
        with mock.patch.object(summary_gate, "crop_summary_gated", return_value=(np_crops, np_skipped)):
            r1, _ = summary_page.read_summary(eng_np, img, self.cfg_sum, memo=memo_np, crnn=_FakeCrnn(ok_map))
            self.assertEqual(eng_np.calls, 0)
            self.assertEqual(r1["placement"]["status"], "not_found")
            r2, _ = summary_page.read_summary(eng_np, img, self.cfg_sum, memo=memo_np, crnn=_FakeCrnn(ok_map))
            self.assertEqual(eng_np.calls, 0)
            self.assertEqual(r2["placement"]["status"], "not_found")
            r3, _ = summary_page.read_summary(eng_np, img, self.cfg_sum, memo=memo_np, crnn=_FakeCrnn(ok_map))
            self.assertEqual(eng_np.calls, 1)
            self.assertEqual(r3["placement"]["value"], 7)

        # 仅伤害字段拒识时只回退伤害到旧引擎 其余六项保留主推理结果
        dmg_rej_map = {**ok_map, "summary_damage": ("", 0.0, True)}
        eng_dmg_fb = _FakeOcrEngine(default_text="555", default_score=0.99)
        with mock.patch.object(summary_gate, "crop_summary_gated", return_value=(all_crops, {})):
            res_fb, _ = summary_page.read_summary(eng_dmg_fb, img, self.cfg_sum, memo={}, crnn=_FakeCrnn(dmg_rej_map))
        self.assertEqual(eng_dmg_fb.calls, 1)
        self.assertEqual(res_fb["damage"]["value"], 555)
        self.assertEqual(res_fb["kda"]["value"], (3, 1, 2))
        self.assertEqual(res_fb["placement"]["value"], 4)

        # 传入自定义区域覆盖时完全跳过主推理器
        crnn_skip = _FakeCrnn(ok_map)
        eng_roi = _FakeOcrEngine(default_text="1", default_score=0.99)
        summary_page.read_summary(
            eng_roi, img, self.cfg_sum, roi_overrides={"damage": (748, 472, 180, 46)}, crnn=crnn_skip
        )
        self.assertEqual(crnn_skip.calls, 0)

        # 影子模式返回旧引擎结果并在数值差异时记录比对日志
        old_env = os.environ.get(cr.ENV_MAIN_CRNN)
        os.environ[cr.ENV_MAIN_CRNN] = "shadow"
        try:
            eng_sh = _FakeOcrEngine(default_text="5", default_score=0.99)
            with (
                mock.patch.object(summary_gate, "crop_summary_gated", return_value=(all_crops, {})),
                mock.patch.object(bridge, "log_crnn_ab_diff") as spy_log,
            ):
                res_sh, _ = summary_page.read_summary(eng_sh, img, self.cfg_sum, crnn=_FakeCrnn(ok_map))
            self.assertEqual(eng_sh.calls, 7)
            self.assertEqual(res_sh["damage"]["value"], 5)
            self.assertTrue(
                any(
                    c.args[:3] == ("summary", "damage", 1234) and c.args[4] == 5
                    for c in spy_log.call_args_list
                )
            )
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env

    def test_teammates_read_primary_empty_slot_wildcard_and_fallback(self):
        """校验队友主推理 空槽位跳过 外卡跳过 单字段回退与覆盖跳过"""
        img = np.full((1080, 1920, 3), 64, dtype=np.uint8)
        piece = np.full((24, 64, 3), 128, dtype=np.uint8)
        left_fields = ("kda", "damage", "survival_time", "revives", "respawns")
        crops_left = {f"summary_left_{f}": piece for f in left_fields}
        skipped_right = {f"summary_right_{f}": "empty_teammate_slot" for f in left_fields}
        tm_map = {
            "summary_left_kda": ("2/1/3", 0.98, False),
            "summary_left_damage": ("888", 0.97, False),
            "summary_left_survival_time": ("08:45", 0.96, False),
            "summary_left_revives": ("1", 0.95, False),
            "summary_left_respawns": ("0", 0.94, False),
        }
        # 仅左侧姓名与编号调用旧引擎 右侧空槽位直接跳过不再识别姓名与编号
        eng_ok = _FakeOcrEngine(
            texts_by_call=[("AlphaMate", 0.99), ("01234567890123456", 0.99)]
        )
        with mock.patch.object(summary_gate, "crop_teammates_gated", return_value=(crops_left, skipped_right)):
            mates = teammates.read_teammates(eng_ok, img, self.cfg_sum, crnn=_FakeCrnn(tm_map))

        self.assertEqual(eng_ok.calls, 2)
        self.assertEqual(len(mates), 1)
        left = mates[0]
        self.assertEqual(left["slot"], "left")
        self.assertEqual((left["kills"], left["assists"], left["knockdowns"]), (2, 1, 3))
        self.assertEqual(left["damage"], 888)
        self.assertEqual(left["survival_time"], 525)
        self.assertEqual(left["revives"], 1)
        self.assertEqual(left["respawns"], 0)

        # 外卡模式跳过急救与重生两项
        crnn_wc = _FakeCrnn(tm_map)
        crops_wc = {f"summary_left_{f}": piece for f in ("kda", "damage", "survival_time")}
        eng_wc = _FakeOcrEngine(
            texts_by_call=[("AlphaMate", 0.99), ("01234567890123456", 0.99)]
        )
        with mock.patch.object(summary_gate, "crop_teammates_gated", return_value=(crops_wc, skipped_right)):
            mates_wc = teammates.read_teammates(eng_wc, img, self.cfg_sum, mode="wildcard", crnn=crnn_wc)
        self.assertEqual(eng_wc.calls, 2)
        self.assertNotIn("summary_left_revives", crnn_wc.last_fields)
        self.assertNotIn("summary_left_respawns", crnn_wc.last_fields)
        self.assertIsNone(mates_wc[0]["revives"])
        self.assertIsNone(mates_wc[0]["respawns"])

        # 左侧仅伤害拒识时只有伤害回退旧引擎 右侧空槽位跳过姓名与编号
        tm_dmg_rej = {**tm_map, "summary_left_damage": ("", 0.0, True)}
        eng_fb = _FakeOcrEngine(
            texts_by_call=[("999", 0.99), ("AlphaMate", 0.99), ("01234567890123456", 0.99)]
        )
        with mock.patch.object(summary_gate, "crop_teammates_gated", return_value=(crops_left, skipped_right)):
            mates_fb = teammates.read_teammates(eng_fb, img, self.cfg_sum, crnn=_FakeCrnn(tm_dmg_rej))
        self.assertEqual(eng_fb.calls, 3)
        self.assertEqual(mates_fb[0]["damage"], 999)
        self.assertEqual((mates_fb[0]["kills"], mates_fb[0]["assists"], mates_fb[0]["knockdowns"]), (2, 1, 3))

        # 传入自定义区域覆盖时跳过主推理器
        crnn_roi = _FakeCrnn(tm_map)
        eng_roi = _FakeOcrEngine(default_text="", default_score=0.0)
        teammates.read_teammates(
            eng_roi, img, self.cfg_sum, roi_overrides={"damage": (748, 472, 180, 46)}, crnn=crnn_roi
        )
        self.assertEqual(crnn_roi.calls, 0)

    def test_xp_read_xp_primary_s31_gate_dual_lock_and_trilingual(self):
        """校验经验明细主推理 三语兼容 旧版布局保护 双代数锁与影子模式"""
        img = np.full((1080, 1920, 3), 64, dtype=np.uint8)
        base_map = {
            "xp_rp_shown": ("12", 0.98, False),
            "xp_combat_total": ("30", 0.97, False),
            "xp_bonus_total": ("2", 0.96, False),
            "xp_placement_total": ("-20", 0.98, False),
            "xp_kills_count": ("2", 0.97, False),
            "xp_kills_pts": ("20", 0.97, False),
            "xp_assists_count": ("1", 0.96, False),
            "xp_assists_pts": ("10", 0.96, False),
            "xp_placement_rank": ("11", 0.98, False),
            "xp_placement_pts": ("20", 0.97, False),
            "xp_entry_fee": ("-40", 0.98, False),
            "xp_progress": ("707", 0.97, False),
        }

        for lang_tag, cfg, next_txt in (
            ("zh-CN", self.cfg_xp_cn, "43 RP ▶ 黄金 IV"),
            ("zh-TW", self.cfg_xp_tw, "43 RP ▶ 黃金 IV"),
            ("en", self.cfg_xp_en, "43 RP ▶ GOLD IV"),
        ):
            eng = _FakeOcrEngine(texts_by_call=[(next_txt, 0.99)])
            fake_crnn = _FakeCrnn(base_map)
            res, probs = xp_page.read_xp(eng, img, cfg, crnn=fake_crnn)
            self.assertEqual(eng.calls, 1, lang_tag)
            self.assertEqual(fake_crnn.calls, 1, lang_tag)
            self.assertEqual(probs, [], lang_tag)
            self.assertEqual(res["placement"], 11, lang_tag)
            self.assertEqual(res["kills"], 2, lang_tag)
            self.assertEqual(res["assists"], 1, lang_tag)
            self.assertEqual(res["rp_delta"], 12, lang_tag)
            self.assertEqual(res["rank_progress"], 707, lang_tag)

        # 旧赛季布局下禁用主推理进度裁片 防止误读零起点并由旧引擎兜底
        eng_s30_cn = _FakeOcrEngine(
            texts_by_call=[("下一段位：白金 II", 0.99), ("0 排位点数", 0.99), ("120 排位点数", 0.99)]
        )
        crnn_s30_cn = _FakeCrnn(base_map)
        res_s30_cn, _ = xp_page.read_xp(eng_s30_cn, img, self.cfg_xp_cn, crnn=crnn_s30_cn)
        self.assertNotIn("xp_progress", crnn_s30_cn.last_fields)
        self.assertEqual(res_s30_cn["rank_progress"], 120)

        eng_s30_en = _FakeOcrEngine(
            texts_by_call=[("NEXT RANK: PLATINUM I", 0.99), ("306 RP", 0.99)]
        )
        crnn_s30_en = _FakeCrnn(base_map)
        res_s30_en, _ = xp_page.read_xp(eng_s30_en, img, self.cfg_xp_en, crnn=crnn_s30_en)
        self.assertNotIn("xp_progress", crnn_s30_en.last_fields)
        self.assertEqual(res_s30_en["rank_progress"], 306)

        # 第二重代数锁失配时同时丢弃名次与参赛花费交由旧引擎重读
        bad_lock_map = {**base_map, "xp_placement_pts": ("5", 0.97, False)}
        eng_lock_fb = _FakeOcrEngine(
            texts_by_call=[("43 RP ▶ 黄金 IV", 0.99), ("第11 20 RP", 0.99), ("-40 RP", 0.99)]
        )
        res_lock, probs_lock = xp_page.read_xp(eng_lock_fb, img, self.cfg_xp_cn, crnn=_FakeCrnn(bad_lock_map))
        self.assertEqual(eng_lock_fb.calls, 3)
        self.assertEqual(res_lock["placement"], 11)
        self.assertEqual(res_lock["raw"]["entry_fee"], "-40 RP")
        self.assertEqual(probs_lock, [])

        # 显式传入自定义区域框时完全跳过主推理器
        crnn_roi = _FakeCrnn(base_map)
        eng_roi = _FakeOcrEngine(default_text="", default_score=0.0)
        xp_page.read_xp(
            eng_roi, img, self.cfg_xp_cn, field_rois={"rp_shown": (830, 214, 170, 50)}, crnn=crnn_roi
        )
        self.assertEqual(crnn_roi.calls, 0)

        # 影子模式保留旧引擎结果并按明细字段记录差异日志
        old_env = os.environ.get(cr.ENV_MAIN_CRNN)
        os.environ[cr.ENV_MAIN_CRNN] = "shadow"
        try:
            eng_sh = _FakeOcrEngine(
                texts_by_call=[
                    ("+20", 0.99),
                    ("707 RP", 0.99),
                    ("43 RP ▶ 黄金 IV", 0.99),
                    ("38 RP", 0.99),
                    ("2 RP", 0.99),
                    ("-20 RP", 0.99),
                    ("2 20 RP", 0.99),
                    ("1 10 RP", 0.99),
                    ("第11 20 RP", 0.99),
                    ("-40 RP", 0.99),
                ]
            )
            with mock.patch.object(bridge, "log_crnn_ab_diff") as spy_log:
                res_sh, _ = xp_page.read_xp(eng_sh, img, self.cfg_xp_cn, crnn=_FakeCrnn(base_map))
            self.assertEqual(res_sh["rp_delta"], 20)
            self.assertTrue(
                any(
                    c.args[:3] == ("xp_detail", "rp_shown", 12) and c.args[4] == 20
                    for c in spy_log.call_args_list
                )
            )
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env

    def test_018_p0_p1_letterbox_conf_occlusion_bypass_and_fallbacks(self):
        """校验黑边钳制 置信度门槛 遮挡回退 覆盖旁路与空框回退"""
        import crnn_postmatch_bridge as pbridge
        import layout

        # P0 1 16 比 9 画布上下黑边钳制窄比例 16 比 10 画布保留内帧 16 比 9
        old_asp, old_bars = layout.game_aspect(), layout.bars()
        try:
            layout.set_game_aspect(None)
            layout.set_bars(None)
            sa_43 = summary_gate.resolve_safe_game_aspect((1440, 2560, 3), aspect=None, bars=(0.0, 1 / 12, 0.0, 1 / 12))
            self.assertAlmostEqual(sa_43, (16.0 / 10.0) * (10.0 / 12.0), places=3)
            sa_1610_lb = summary_gate.resolve_safe_game_aspect((1600, 2560, 3), aspect=None, bars=(0.0, 0.05, 0.0, 0.05))
            self.assertAlmostEqual(sa_1610_lb, 1.60, places=3)
            m_xp = summary_gate.make_safe_mapping((1600, 2560, 3), (1920, 1080), "top", aspect=None, bars=(0.0, 0.05, 0.0, 0.05))
            self.assertEqual(m_xp.box((830, 214, 170, 50)), (1107, 365, 1333, 432))
        finally:
            layout.set_game_aspect(old_asp)
            layout.set_bars(old_bars)

        # P0 2 总结页低于零点九零置信度强制回退 且上下亮红框线被内带中位数覆盖
        img = np.full((1080, 1920, 3), 64, dtype=np.uint8)
        piece = np.full((24, 64, 3), 128, dtype=np.uint8)
        low_conf_map = {"summary_damage": ("501", 0.867, False)}
        with mock.patch.object(summary_gate, "crop_summary_gated", return_value=({"summary_damage": piece}, {})):
            part, fbs = pbridge.read_summary_via_crnn(img, self.cfg_sum, _FakeCrnn(low_conf_map), memo={})
        self.assertNotIn("damage", part)
        self.assertIn("damage", fbs)

        red_border = np.full((28, 60, 3), (40, 40, 40), dtype=np.uint8)
        red_border[:4, :, 2] = 200
        red_border[-4:, :, 2] = 200
        neutral = summary_gate._neutralize_banner_border_stripes(red_border)
        self.assertLess(float(np.median(neutral[:4, :, 2])), 60.0)
        self.assertLess(float(np.median(neutral[-4:, :, 2])), 60.0)

        # P0 3 洋红角标遮挡检测与队友遮挡或无前缀原因进入回退集合
        toast = np.full((36, 80, 3), (30, 30, 30), dtype=np.uint8)
        toast[:12, :20] = (120, 20, 220)
        self.assertTrue(summary_gate.has_banner_toast_occlusion(toast))
        tm_skip = {"summary_left_damage": "occluded_overlay", "summary_left_kda": "no_prefix"}
        with mock.patch.object(summary_gate, "crop_teammates_gated", return_value=({}, tm_skip)):
            _, tm_fb, _ = pbridge.read_teammates_numeric_via_crnn(img, self.cfg_sum, _FakeCrnn({}))
        self.assertIn("damage", tm_fb["left"])
        self.assertIn("kda", tm_fb["left"])

        # P0 4 携带自定义区域标识或区域缓存时跳过主推理
        hud_inst = self._make_hud(_FakeOcrEngine())
        snip_custom_roi = self._make_top_snip()
        snip_custom_roi.custom_roi = True
        self.assertIsNone(bridge.read_top_via_crnn(hud_inst, snip_custom_roi, _FakeCrnn({})))
        snip_regions = self._make_top_snip()
        snip_regions.regions = {(0, 0, 10, 10): snip_regions}
        self.assertIsNone(bridge.read_top_via_crnn(hud_inst, snip_regions, _FakeCrnn({})))

        # P1 1 命中锚点时缺失小队数与伤害补回退 空锚点时不触发回退
        with mock.patch.object(cr, "get_canonical_hud_cropper", return_value=_FakeCropper({"kills": piece}, {"player": (10, 10, 0.9), "skull": (20, 60, 0.9)})):
            _, _, _, fb_hit = bridge.read_top_via_crnn(hud_inst, self._make_top_snip(), _FakeCrnn({"kills": ("1", 0.95, False)}))
        self.assertIn("squads_left", fb_hit)
        self.assertIn("damage", fb_hit)
        self.assertIn("assists", fb_hit)
        with mock.patch.object(cr, "get_canonical_hud_cropper", return_value=_FakeCropper({}, {})):
            _, _, _, fb_empty = bridge.read_top_via_crnn(hud_inst, self._make_top_snip(), _FakeCrnn({}))
        self.assertEqual(fb_empty, set())

        # P1 2 经验页传入空字典区域覆盖仍走主推理路径
        ok_xp = _FakeCrnn({
            "xp_rp_shown": ("-10", 0.97, False),
            "xp_combat_total": ("10", 0.96, False),
            "xp_bonus_total": ("0", 0.95, False),
            "xp_placement_total": ("-20", 0.98, False),
        })
        eng_xp = _FakeOcrEngine()
        rp_val, _ = xp_page.read_rp(eng_xp, img, self.cfg_xp_cn, field_rois={}, crnn=ok_xp)
        self.assertEqual(rp_val, -10)
        self.assertEqual(eng_xp.calls, 0)

    def test_ab_diff_value_pair_dedup_and_write_failure_non_poisoning(self):
        """校验值对去重 抑制计数结转与写入失败不污染状态"""
        import json
        import logging

        import crnn_diagnostics
        import evo_log

        records: list[logging.LogRecord] = []

        class _MemHandler(logging.Handler):
            def emit(self, record):
                records.append(record)

        logger = logging.getLogger("evo")
        old_level = logger.level
        handler = _MemHandler()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        bridge.reset_ab_dedup()
        crnn_diagnostics.current_diagnostics().reset_match(7)
        try:
            # 第一次写入抛出异常不得写入去重表 下次恢复后立即输出
            with mock.patch.object(evo_log, "EVO_LOGI", side_effect=RuntimeError("disk full")):
                ok_fail = bridge.log_crnn_ab_diff("hud_top", "damage", 100, 0.91, 90, 0.88, match_seq=7)
            self.assertFalse(ok_fail)
            self.assertEqual(len(records), 0)

            ok_retry = bridge.log_crnn_ab_diff("hud_top", "damage", 100, 0.91, 90, 0.88, match_seq=7)
            self.assertTrue(ok_retry)
            self.assertEqual(len(records), 1)

            # 相同值对折叠并累计抑制次数 不再重复落日志
            self.assertFalse(bridge.log_crnn_ab_diff("hud_top", "damage", 100, 0.91, 90, 0.88, match_seq=7))
            self.assertFalse(bridge.log_crnn_ab_diff("hud_top", "damage", 100, 0.91, 90, 0.88, match_seq=7))
            self.assertEqual(len(records), 1)

            # 数值变化时无需等待五秒立即发出 并携带前序抑制次数
            ok_changed = bridge.log_crnn_ab_diff("hud_top", "damage", 120, 0.93, 95, 0.87, match_seq=7)
            self.assertTrue(ok_changed)
            self.assertEqual(len(records), 2)
            payload_changed = json.loads(records[-1].getMessage())
            self.assertEqual(payload_changed["suppressed"], 2)
            self.assertEqual(payload_changed["crnn_val"], 120)
            self.assertEqual(payload_changed["ocr_val"], 95)
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)
            bridge.reset_ab_dedup()

    def test_ab_diff_bidirectional_compact_json_schema(self):
        """校验双向差异单行紧凑格式与全部契约字段"""
        import json
        import logging

        import crnn_diagnostics

        captured: list[str] = []

        class _MemHandler(logging.Handler):
            def emit(self, record):
                if getattr(record, "evo_module", None) == "crnn_ab":
                    captured.append(record.getMessage())

        logger = logging.getLogger("evo")
        old_level = logger.level
        handler = _MemHandler()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        bridge.reset_ab_dedup()
        crnn_diagnostics.current_diagnostics().reset_match(3)
        try:
            bridge.log_crnn_ab_diff(
                "summary", "damage", 1234, 0.95123, 1200, 0.88123, valid_prob=0.99234, reason="mismatch", match_seq=3
            )
            bridge.log_crnn_ab_diff(
                "summary", "kills", 4, 0.97, None, None, valid_prob=0.96, reason="ocr_miss", match_seq=3
            )
            bridge.log_crnn_ab_diff(
                "summary", "assists", None, None, 2, 0.94, valid_prob=0.12, reason="crnn_miss", match_seq=3
            )
        finally:
            logger.removeHandler(handler)
            logger.setLevel(old_level)
            bridge.reset_ab_dedup()

        self.assertEqual(len(captured), 3)
        expected_keys = {
            "kind",
            "scope",
            "field",
            "crnn_val",
            "crnn_conf",
            "valid_prob",
            "ocr_val",
            "ocr_conf",
            "reason",
            "match_seq",
            "suppressed",
            "crop_id",
        }
        parsed = []
        for line in captured:
            self.assertNotIn("\n", line)
            self.assertNotIn(": ", line)
            self.assertNotIn(", ", line)
            obj = json.loads(line)
            self.assertTrue(expected_keys.issubset(obj.keys()))
            parsed.append(obj)
        self.assertEqual([p["kind"] for p in parsed], ["DIFF_VAL", "CRNN_ONLY", "OCR_ONLY"])
        self.assertEqual(parsed[0]["crnn_conf"], 0.9512)
        self.assertEqual(parsed[0]["valid_prob"], 0.9923)
        self.assertEqual(parsed[0]["ocr_conf"], 0.8812)
        self.assertEqual(parsed[0]["reason"], "mismatch")
        self.assertEqual(parsed[0]["match_seq"], 3)
        self.assertIsNone(parsed[0]["crop_id"])

    def test_resolve_main_crnn_respects_env_off_and_explicit_false(self):
        """校验显式传入推理器时环境变量关闭模式不会被覆盖"""
        fake_crnn = _FakeCrnn({})
        fake_eng = _FakeOcrEngine()
        old_env = os.environ.get(cr.ENV_MAIN_CRNN)
        os.environ[cr.ENV_MAIN_CRNN] = "off"
        try:
            self.assertEqual(bridge.resolve_main_crnn(fake_eng, crnn=fake_crnn), ("off", None))
            self.assertEqual(bridge.resolve_main_crnn(fake_eng, crnn=False), ("off", None))
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env

    def test_read_top_via_crnn_length_mismatch_falls_back_safely(self):
        """校验批量解码长度不一致时安全全量回退不做静默截断"""
        piece = np.full((24, 64, 3), 128, dtype=np.uint8)
        crops = {"squads_left": piece, "kills": piece, "damage": piece}
        anchors = {"player": (10, 10, 0.9), "skull": (20, 60, 0.9), "damage": (100, 60, 0.9)}

        class _ShortCrnn:
            def infer_crops(self, _crops, *, fields=None, width=96, **_kwargs):
                del fields, width
                return [
                    cr.DecodedField(
                        text="12",
                        confidence=0.99,
                        valid_prob=0.99,
                        grammar_ok=True,
                        grammar_delta=0.0,
                        rejected=False,
                    )
                ]

        hud_inst = self._make_hud(_FakeOcrEngine())
        with mock.patch.object(cr, "get_canonical_hud_cropper", return_value=_FakeCropper(crops, anchors)):
            vals, _, _, fb = bridge.read_top_via_crnn(hud_inst, self._make_top_snip(), _ShortCrnn())
        self.assertTrue(all(v is None for v in vals.values()))
        self.assertTrue({"squads_left", "kills", "damage"}.issubset(fb))

    def test_xp_shadow_glued_zh_cn_empty_norm_known_and_ocr_conf(self):
        """校验经验明细影子模式中文粘连零误报 空串归一 置信度透传与已知复用"""
        import json
        import logging

        import crnn_diagnostics
        import crnn_postmatch_bridge

        captured: list[dict] = []

        class _MemHandler(logging.Handler):
            def emit(self, record):
                if getattr(record, "evo_module", None) == "crnn_ab":
                    captured.append(json.loads(record.getMessage()))

        logger = logging.getLogger("evo")
        old_level = logger.level
        handler = _MemHandler()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        old_env = os.environ.get(cr.ENV_MAIN_CRNN)
        os.environ[cr.ENV_MAIN_CRNN] = "shadow"
        bridge.reset_ab_dedup()
        crnn_diagnostics.current_diagnostics().reset_match(11)
        try:
            img = np.full((1080, 1920, 3), 64, dtype=np.uint8)
            known = {
                "rp_shown": "-10",
                "combat_total": "0 排位点数",
                "bonus_total": "0 排位点数",
                "placement_total": "-10 排位点数",
            }
            # 第820 排位点数配合定级合计负十与参赛花费负三十 解析为名次八与分数二十
            eng_glued = _FakeOcrEngine(
                texts_by_call=[
                    ("707 RP", 0.96),
                    ("43 RP ▶ 黄金 IV", 0.99),
                    ("2 20 排位点数", 0.95),
                    ("", 0.0),
                    ("第820 排位点数", 0.94),
                    ("-30 排位点数", 0.97),
                ]
            )
            seen_known: list[dict] = []
            orig_xp_detail = crnn_postmatch_bridge.read_xp_details_via_crnn

            def _spy_xp_detail(*args, **kwargs):
                seen_known.append(dict(kwargs.get("known") or {}))
                return orig_xp_detail(*args, **kwargs)

            crnn_xp = _FakeCrnn(
                {
                    "xp_rp_shown": ("-10", 0.98, False),
                    "xp_combat_total": ("0", 0.98, False),
                    "xp_bonus_total": ("0", 0.98, False),
                    "xp_placement_total": ("-10", 0.98, False),
                    "xp_kills_count": ("2", 0.98, False),
                    "xp_kills_pts": ("20", 0.98, False),
                    "xp_assists_count": ("1", 0.97, False),
                    "xp_assists_pts": ("10", 0.97, False),
                    "xp_placement_rank": ("8", 0.98, False),
                    "xp_placement_pts": ("20", 0.98, False),
                    "xp_entry_fee": ("-30", 0.98, False),
                    "xp_progress": ("999", 0.95, False),
                }
            )
            with mock.patch.object(crnn_postmatch_bridge, "read_xp_details_via_crnn", side_effect=_spy_xp_detail):
                res, _ = xp_page.read_xp(eng_glued, img, self.cfg_xp_cn, known=known, crnn=crnn_xp)

            self.assertEqual(res["placement"], 8)
            self.assertEqual(seen_known[0], known)
            # 粘连中文名次与已知四项均不得产生误报
            self.assertFalse(any(row["field"] == "placement" for row in captured))
            self.assertFalse(any(row["field"] in known for row in captured))
            # 空识别文本归一为空值 并记录仅主模型命中的差异
            assists_rows = [row for row in captured if row["field"] == "assists"]
            self.assertEqual(len(assists_rows), 1)
            self.assertEqual(assists_rows[0]["kind"], "CRNN_ONLY")
            self.assertIsNone(assists_rows[0]["ocr_val"])
            # 进度差异必须透传旧引擎置信度
            prog_rows = [row for row in captured if row["field"] == "progress"]
            self.assertEqual(len(prog_rows), 1)
            self.assertEqual(prog_rows[0]["ocr_val"], 707)
            self.assertEqual(prog_rows[0]["crnn_val"], 999)
            self.assertAlmostEqual(prog_rows[0]["ocr_conf"], 0.96, places=4)
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env
            logger.removeHandler(handler)
            logger.setLevel(old_level)
            bridge.reset_ab_dedup()

    def test_teammates_shadow_dual_frame_alignment_and_ocr_conf(self):
        """校验队友影子模式双帧补读对齐命中帧并透传置信度"""
        import json
        import logging

        import crnn_diagnostics
        import crnn_postmatch_bridge

        captured: list[dict] = []

        class _MemHandler(logging.Handler):
            def emit(self, record):
                if getattr(record, "evo_module", None) == "crnn_ab":
                    captured.append(json.loads(record.getMessage()))

        logger = logging.getLogger("evo")
        old_level = logger.level
        handler = _MemHandler()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        old_env = os.environ.get(cr.ENV_MAIN_CRNN)
        os.environ[cr.ENV_MAIN_CRNN] = "shadow"
        bridge.reset_ab_dedup()
        crnn_diagnostics.current_diagnostics().reset_match(12)
        try:
            img_new = np.full((1080, 1920, 3), 10, dtype=np.uint8)
            img_old = np.full((1080, 1920, 3), 20, dtype=np.uint8)
            # 主帧左侧伤害为空 触发补读命中旧帧并返回九百九十九
            def _fake_read_field(_eng, frame, name, _spec, _cfg, _save, **_kw):
                is_old = int(frame[0, 0, 0]) == 20
                if name == "kda":
                    return {"status": "ok", "value": (1, 0, 0), "score": 0.99}
                if name == "damage":
                    if not is_old:
                        return {"status": "not_found", "value": None, "score": 0.0}
                    return {"status": "ok", "value": 999, "score": 0.94}
                return {"status": "ok", "value": None, "score": 0.99}

            def _fake_tm_crnn(frame, _cfg, _inf, **_kw):
                is_old = int(frame[0, 0, 0]) == 20
                val = 777 if is_old else 888
                out_confs = _kw.get("out_confs")
                if out_confs is not None:
                    out_confs["left"] = {"damage": 0.96}
                return {"left": {"damage": val}}, {"left": set(), "right": set()}, {"right"}

            eng = _FakeOcrEngine(default_text="", default_score=0.0)
            with (
                mock.patch.object(teammates, "read_field", side_effect=_fake_read_field),
                mock.patch.object(crnn_postmatch_bridge, "read_teammates_numeric_via_crnn", side_effect=_fake_tm_crnn),
            ):
                mates = teammates.read_teammates(eng, img_new, self.cfg_sum, fallback=img_old, crnn=_FakeCrnn({}))
            self.assertEqual(mates[0]["damage"], 999)
            dmg_rows = [row for row in captured if row["field"] == "left_damage"]
            self.assertEqual(len(dmg_rows), 1)
            self.assertEqual(dmg_rows[0]["crnn_val"], 777)
            self.assertEqual(dmg_rows[0]["ocr_val"], 999)
            self.assertAlmostEqual(dmg_rows[0]["ocr_conf"], 0.94, places=4)
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env
            logger.removeHandler(handler)
            logger.setLevel(old_level)
            bridge.reset_ab_dedup()

    def test_summary_shadow_passes_memo_and_logs_bidirectional_diffs(self):
        """校验总结页影子模式透传缓存并记录双向紧凑差异"""
        import json
        import logging

        import crnn_diagnostics
        import crnn_postmatch_bridge

        captured: list[dict] = []

        class _MemHandler(logging.Handler):
            def emit(self, record):
                if getattr(record, "evo_module", None) == "crnn_ab":
                    captured.append(json.loads(record.getMessage()))

        logger = logging.getLogger("evo")
        old_level = logger.level
        handler = _MemHandler()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        old_env = os.environ.get(cr.ENV_MAIN_CRNN)
        os.environ[cr.ENV_MAIN_CRNN] = "shadow"
        bridge.reset_ab_dedup()
        crnn_diagnostics.current_diagnostics().reset_match(13)
        try:
            img = np.full((1080, 1920, 3), 64, dtype=np.uint8)
            piece = np.full((24, 64, 3), 128, dtype=np.uint8)
            all_names = (
                "summary_placement",
                "summary_squad_kills",
                "summary_kda",
                "summary_damage",
                "summary_survival_time",
                "summary_revives",
                "summary_respawns",
            )
            # 缺失名次前缀 连续三次调用影子分支验证缓存计数递增
            no_prefix_crops = {k: piece for k in all_names if k != "summary_placement"}
            no_prefix_skip = {"summary_placement": "no_prefix"}
            memo: dict = {}
            crnn_map = {
                "summary_squad_kills": ("9", 0.97, False),
                "summary_kda": ("3/1/2", 0.99, False),
                "summary_damage": ("1234", 0.96, False),
                "summary_survival_time": ("12:34", 0.95, False),
                "summary_revives": ("1", 0.94, False),
                "summary_respawns": ("", 0.0, True),
            }
            eng = _FakeOcrEngine(
                texts_by_call=[
                    ("4", 0.99),
                    ("9", 0.99),
                    ("3/1/2", 0.99),
                    ("500", 0.98),
                    ("12:34", 0.99),
                    ("", 0.0),
                    ("2", 0.97),
                ]
            )
            with mock.patch.object(summary_gate, "crop_summary_gated", return_value=(no_prefix_crops, no_prefix_skip)):
                summary_page.read_summary(eng, img, self.cfg_sum, memo=memo, crnn=_FakeCrnn(crnn_map))
                self.assertEqual(memo.get("_crnn_no_prefix"), 1)
                summary_page.read_summary(eng, img, self.cfg_sum, memo=memo, crnn=_FakeCrnn(crnn_map))
                self.assertEqual(memo.get("_crnn_no_prefix"), 2)
                summary_page.read_summary(eng, img, self.cfg_sum, memo=memo, crnn=_FakeCrnn(crnn_map))
                self.assertEqual(memo.get("_crnn_no_prefix"), 3)

            by_field = {row["field"]: row for row in captured}
            self.assertEqual(by_field["damage"]["kind"], "DIFF_VAL")
            self.assertEqual(by_field["revives"]["kind"], "CRNN_ONLY")
            self.assertEqual(by_field["respawns"]["kind"], "OCR_ONLY")
            # 确保缓存对象确实传给了后置桥接
            seen_memos = []
            orig_fn = crnn_postmatch_bridge.read_summary_via_crnn

            def _spy_sum(*args, **kwargs):
                seen_memos.append(kwargs.get("memo"))
                return orig_fn(*args, **kwargs)

            with (
                mock.patch.object(summary_gate, "crop_summary_gated", return_value=(no_prefix_crops, no_prefix_skip)),
                mock.patch.object(crnn_postmatch_bridge, "read_summary_via_crnn", side_effect=_spy_sum),
            ):
                summary_page.read_summary(eng, img, self.cfg_sum, memo=memo, crnn=_FakeCrnn(crnn_map))
            self.assertIs(seen_memos[0], memo)
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env
            logger.removeHandler(handler)
            logger.setLevel(old_level)
            bridge.reset_ab_dedup()

    def test_hud_shadow_diffs_shown_set_and_ranked_rp_presence(self):
        """校验右上角影子模式记录可见集与排位标志差异"""
        import json
        import logging

        import crnn_diagnostics

        captured: list[dict] = []

        class _MemHandler(logging.Handler):
            def emit(self, record):
                if getattr(record, "evo_module", None) == "crnn_ab":
                    captured.append(json.loads(record.getMessage()))

        logger = logging.getLogger("evo")
        old_level = logger.level
        handler = _MemHandler()
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        old_env = os.environ.get(cr.ENV_MAIN_CRNN)
        os.environ[cr.ENV_MAIN_CRNN] = "shadow"
        bridge.reset_ab_dedup()
        crnn_diagnostics.current_diagnostics().reset_match(14)
        try:
            piece = np.full((24, 64, 3), 128, dtype=np.uint8)
            crops = {"squads_left": piece, "rp_delta": piece}
            anchors = {"player": (100, 20, 0.9), "rp": (400, 20, 0.9)}
            crnn_hud = _FakeCrnn({"squads_left": ("10", 0.97, False), "rp_delta": ("+12", 0.96, False)})
            hud_inst = self._make_hud(_FakeOcrEngine())
            snip = self._make_top_snip()
            with (
                mock.patch.object(cr, "get_canonical_hud_cropper", return_value=_FakeCropper(crops, anchors)),
                mock.patch.object(
                    hud_inst,
                    "_read_top_ocr",
                    return_value=({"squads_left": 10}, {"squads_left": 0.99}, {"squads_left"}),
                ),
            ):
                hud_inst.read_top(snip, crnn=crnn_hud)
        finally:
            if old_env is None:
                os.environ.pop(cr.ENV_MAIN_CRNN, None)
            else:
                os.environ[cr.ENV_MAIN_CRNN] = old_env
            logger.removeHandler(handler)
            logger.setLevel(old_level)
            bridge.reset_ab_dedup()

        by_field = {row["field"]: row for row in captured}
        self.assertIn("shown", by_field)
        self.assertEqual(by_field["shown"]["crnn_val"], ["rp_delta", "squads_left"])
        self.assertEqual(by_field["shown"]["ocr_val"], ["squads_left"])
        self.assertIn("ranked_rp", by_field)
        self.assertIs(by_field["ranked_rp"]["crnn_val"], True)
        self.assertIs(by_field["ranked_rp"]["ocr_val"], False)

    def test_queue_log_handler_non_blocking_drop_and_recovery_warning(self):
        """校验队列日志处理器满队列不阻塞 累加丢弃并发送恢复告警"""
        import logging
        import queue

        import evo_log

        q = queue.Queue(maxsize=1)
        handler = evo_log.QueueLogHandler(q)
        rec = logging.LogRecord("evo", logging.INFO, "f.py", 1, "msg", (), None)

        handler.emit(rec)
        handler.emit(rec)
        handler.emit(rec)
        self.assertEqual(handler.dropped_count, 2)

        first = q.get_nowait()
        self.assertEqual(first[2], "msg")

        # 腾出空间后下次发送会先写入恢复告警 队列仅一格所以原记录会再累计丢弃一次
        handler.emit(rec)
        warning_item = q.get_nowait()
        self.assertEqual(warning_item[1], logging.WARNING)
        self.assertIn("2", warning_item[2])
        self.assertEqual(handler.dropped_count, 1)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCrnnMainBridge)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
