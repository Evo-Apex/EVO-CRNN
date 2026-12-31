"""统一日志模块：前缀、级别、显式文件模块和按调用位置限频。"""

from datetime import datetime
import io
import logging
import unittest
from unittest import mock

from _bootstrap import CODE, ensure_path

ensure_path(CODE)
import evo_log


class EvoLogTest(unittest.TestCase):
    def setUp(self):
        evo_log.reset_rate_limits()
        self.logger = logging.getLogger("evo")
        self.old_handlers = self.logger.handlers[:]
        self.old_level = self.logger.level
        self.old_propagate = self.logger.propagate
        self.logger.handlers.clear()
        self.logger.setLevel(logging.DEBUG)
        self.logger.propagate = False
        self.stream = io.StringIO()
        handler = logging.StreamHandler(self.stream)
        handler.setFormatter(evo_log.EvoFormatter())
        self.logger.addHandler(handler)

    def tearDown(self):
        self.logger.handlers.clear()
        self.logger.handlers.extend(self.old_handlers)
        self.logger.setLevel(self.old_level)
        self.logger.propagate = self.old_propagate
        evo_log.reset_rate_limits()

    def lines(self):
        return self.stream.getvalue().splitlines()

    def test_macros_levels_module_and_millisecond_prefix(self):
        created = datetime(2026, 12, 23, 11, 35, 35, 123000).timestamp()
        with mock.patch("evo_log.time.monotonic", return_value=25680.199), \
             mock.patch("evo_log.time.time", return_value=created):
            evo_log.EVO_LOGD("demo_mod", "调试")
            evo_log.EVO_LOGI("demo_mod", "信息 %s", 42)
            evo_log.EVO_LOGW("demo_mod", "⚠ 警告")
            evo_log.EVO_LOGE("demo_mod", "错误")
        self.assertEqual(self.lines(), [
            "[25680.199 2026-12-23 11:35:35.123] [D|demo_mod] 调试",
            "[25680.199 2026-12-23 11:35:35.123] [I|demo_mod] 信息 42",
            "[25680.199 2026-12-23 11:35:35.123] [W|demo_mod] 警告",
            "[25680.199 2026-12-23 11:35:35.123] [E|demo_mod] 错误",
        ])

    def test_one_second_macro_limits_same_call_site(self):
        created = datetime(2026, 12, 23, 11, 35, 35, 123000).timestamp()
        with mock.patch("evo_log.time.monotonic", side_effect=[100.0, 100.2, 100.9, 101.0]), \
             mock.patch("evo_log.time.time", return_value=created):
            for _ in range(4):
                evo_log.EVO_LOGI_1s("demo_mod", "重复")
        self.assertEqual(self.lines(), [
            "[100.000 2026-12-23 11:35:35.123] [I|demo_mod] 重复",
            "[101.000 2026-12-23 11:35:35.123] [I|demo_mod] 重复",
        ])

    def test_ten_second_macro_and_different_call_sites(self):
        created = datetime(2026, 12, 23, 11, 35, 35, 123000).timestamp()
        with mock.patch("evo_log.time.monotonic", side_effect=[200.0, 205.0, 209.9, 210.0]), \
             mock.patch("evo_log.time.time", return_value=created):
            for _ in range(4):
                evo_log.EVO_LOGI_10s("demo_mod", "状态")
        self.assertEqual([line.rsplit("] ", 1)[-1] for line in self.lines()], ["状态", "状态"])
        evo_log.reset_rate_limits()
        with mock.patch("evo_log.time.monotonic", side_effect=[300.0, 300.1]), \
             mock.patch("evo_log.time.time", return_value=created):
            evo_log.EVO_LOGI_1s("demo_mod", "不同位置一")
            evo_log.EVO_LOGI_1s("demo_mod", "不同位置二")
        self.assertEqual([line.rsplit("] ", 1)[-1] for line in self.lines()[-2:]], ["不同位置一", "不同位置二"])
        self.assertTrue(all(callable(getattr(evo_log, name)) for name in (
            "EVO_LOGD", "EVO_LOGI", "EVO_LOGW", "EVO_LOGE",
            "EVO_LOGD_1s", "EVO_LOGI_10s", "EVO_LOGW_5s", "EVO_LOGE_60s",
        )))


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EvoLogTest)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    unittest.main()
