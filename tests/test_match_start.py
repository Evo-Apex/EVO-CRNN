"""开局模式与地图繁简归一化及 zh-TW 容错的离线契约测试（不依赖本地截图与真实 OCR 引擎）。"""

from contextlib import ExitStack
import sys
import types
import unittest
from unittest import mock

from _bootstrap import CODE, ensure_path

ensure_path(CODE)

import game_lang


def _import_match_start():
    with ExitStack() as stack:
        try:
            import ocr  # noqa: F401
        except ModuleNotFoundError:
            # 精简环境缺少视觉依赖时仅在导入期间提供轻量 ocr 占位 退出后恢复避免污染同进程其他测试
            stub = types.ModuleType("ocr")
            stub.SMALL_CROP_PARAMS = {}
            stub.create_engine = lambda *_a, **_kw: None
            stub.load_config = game_lang.load
            stub.load_image = lambda *_a, **_kw: None
            stub.read_lines = lambda *_a, **_kw: []
            stack.enter_context(mock.patch.dict(sys.modules, {"ocr": stub}))
        import match_start

    return match_start


match_start = _import_match_start()


class MatchStartNormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg_cn = game_lang.load(match_start.CONFIG_NAME, "zh-CN")
        cls.cfg_tw = game_lang.load(match_start.CONFIG_NAME, "zh-TW")
        cls.cfg_en = game_lang.load(match_start.CONFIG_NAME, "en")

    def test_closest_map_zh_tw_and_zh_cn_cross_script_and_suffix(self):
        """closest_map 在繁简混写、跨字形及尾部粘连模式名剥离下稳定返回简体标准地图名。"""
        tw_cases = [
            ("残月", "残月"),
            ("暴風点", "风暴点"),
            ("暴风点", "风暴点"),
            ("電流区", "电力区域"),
            ("电流区", "电力区域"),
            ("世界边缘", "世界尽头"),
            ("王者峡谷", "诸王峡谷"),
            ("残月積分赛", "残月"),
            ("電流区雙排", "电力区域"),
            ("暴风点 - 积分赛", "风暴点"),
        ]
        for raw, expected in tw_cases:
            with self.subTest(lang="zh-TW", raw=raw):
                self.assertEqual(match_start.closest_map(raw, self.cfg_tw), expected)

        cn_cases = [
            ("殘月", "残月"),
            ("奧林匹斯", "奥林匹斯"),
            ("風暴點", "风暴点"),
            ("電力區域", "电力区域"),
            ("殘月排位賽", "残月"),
        ]
        for raw, expected in cn_cases:
            with self.subTest(lang="zh-CN", raw=raw):
                self.assertEqual(match_start.closest_map(raw, self.cfg_cn), expected)

        en_cases = [
            ("OLYMPUS", "奥林匹斯"),
            ("Broken Moon - Wildcard", "残月"),
            ("E-DISTRICT", "电力区域"),
        ]
        for raw, expected in en_cases:
            with self.subTest(lang="en", raw=raw):
                self.assertEqual(match_start.closest_map(raw, self.cfg_en), expected)

        negative_cases = [
            (self.cfg_tw, ""),
            (self.cfg_tw, "   "),
            (self.cfg_tw, "積分赛"),
            (self.cfg_tw, "未知地图"),
            (self.cfg_tw, "噪声文本積分赛"),
            (self.cfg_cn, "排位賽"),
            (self.cfg_en, "UNKNOWN MAP"),
        ]
        for cfg, raw in negative_cases:
            with self.subTest(lang=cfg["language"], negative=raw):
                self.assertIsNone(match_start.closest_map(raw, cfg))

    def test_read_match_start_zh_tw_mixed_banners_and_negatives(self):
        """read_match_start 对繁简混写横幅正确识别并保留原文 负样本与噪声仍返回 None。"""
        positive_cases = [
            ("積分赛", "残月", "ranked", "残月", "積分赛", "残月"),
            ("积分赛 - 空降点", "暴風点", "ranked", "风暴点", "积分赛", "暴風点"),
            ("双排", "電流区", "pubs", "电力区域", "双排", "電流区"),
            ("世界边缘（ALGS)", "世界边缘", "custom", "世界尽头", "世界边缘（ALGS)", "世界边缘"),
            ("电流区 (ALGS）", "电流区", "custom", "电力区域", "电流区(ALGS）", "电流区"),
        ]
        for mode_txt, map_txt, want_mode, want_map, want_raw_mode, want_raw_map in positive_cases:
            with self.subTest(mode_txt=mode_txt, map_txt=map_txt):
                with mock.patch.object(
                    match_start,
                    "read_lines",
                    side_effect=[[(mode_txt, 0.99)], [(map_txt, 0.99)]],
                ):
                    got = match_start.read_match_start(None, None, self.cfg_tw)
                self.assertEqual(
                    got,
                    {
                        "mode": want_mode,
                        "map": want_map,
                        "raw_mode": want_raw_mode,
                        "raw_map": want_raw_map,
                    },
                )

        negative_cases = [
            ("未知模式", "未知地图"),
            ("積分", "噪聲"),
            ("雙排測試", "空降地點"),
            ("", ""),
        ]
        for mode_txt, map_txt in negative_cases:
            with self.subTest(negative_mode=mode_txt, negative_map=map_txt):
                with mock.patch.object(
                    match_start,
                    "read_lines",
                    side_effect=[[(mode_txt, 0.99)], [(map_txt, 0.99)]],
                ):
                    got = match_start.read_match_start(None, None, self.cfg_tw)
                self.assertIsNone(got["mode"])
                self.assertIsNone(got["map"])


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
