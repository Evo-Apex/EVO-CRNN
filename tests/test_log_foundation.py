"""日志底座：单调/墙上毫秒前缀、级别和文件模块、子进程转发、写盘限频与新旧格式兼容。"""

from datetime import datetime
import io
import logging
from pathlib import Path
from queue import Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

from _bootstrap import CODE, TOOLS, capture_evo_logs, ensure_path

ensure_path(CODE, TOOLS)

import fake_game  # noqa: F401 先切到临时数据目录避免碰正式配置

import evo_app
import evo_log
import fetch_logs
import live_collect
import pack_watcher
import system_load
import tester_answers
import webview2


class _FakeProc:
    def is_alive(self):
        return False


class LogFoundationTest(unittest.TestCase):
    def test_formatter_levels_and_warn_glyph_stripping(self):
        buf = io.StringIO()
        seen_raw_levelnames = []
        logger = logging.getLogger("evo")
        old_handlers, old_level, old_propagate = logger.handlers[:], logger.level, logger.propagate
        logger.handlers = []
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        stream_handler = logging.StreamHandler(buf)
        stream_handler.setFormatter(evo_log.EvoFormatter())
        spy_handler = logging.Handler()
        spy_handler.emit = lambda r: seen_raw_levelnames.append(r.levelname)
        logger.addHandler(stream_handler)
        logger.addHandler(spy_handler)
        created = datetime(2026, 12, 23, 11, 35, 35, 123000).timestamp()
        try:
            evo_log.reset_rate_limits()
            with mock.patch("evo_log.time.monotonic", return_value=25680.199), \
                 mock.patch("evo_log.time.time", return_value=created):
                evo_log.EVO_LOGI("test_log_foundation", "启动完成")
                evo_log.EVO_LOGW("test_log_foundation", "⚠ 已经 2 分钟没截到新画面")
                evo_log.EVO_LOGW("test_log_foundation", "⚠ 缺少参照图")
                evo_log.EVO_LOGE("test_log_foundation", "收尾出错")
        finally:
            logger.removeHandler(stream_handler)
            logger.removeHandler(spy_handler)
            logger.handlers = old_handlers
            logger.setLevel(old_level)
            logger.propagate = old_propagate

        lines = buf.getvalue().splitlines()
        self.assertEqual(seen_raw_levelnames, ["INFO", "WARNING", "WARNING", "ERROR"])
        prefix = "[25680.199 2026-12-23 11:35:35.123]"
        self.assertEqual(lines[0], f"{prefix} [I|test_log_foundation] 启动完成")
        self.assertEqual(lines[1], f"{prefix} [W|test_log_foundation] 已经 2 分钟没截到新画面")
        self.assertNotIn("⚠", lines[1])
        self.assertEqual(lines[2], f"{prefix} [W|test_log_foundation] 缺少参照图")
        self.assertNotIn("⚠", lines[2])
        self.assertTrue(lines[3].startswith(f"{prefix} [E|test_log_foundation] 收尾出错"))

    def test_collect_and_window_child_logger_forwarding(self):
        records = []
        logger = logging.getLogger("evo")
        old_level, old_propagate = logger.level, logger.propagate
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        catcher = logging.Handler()
        catcher.emit = lambda r: records.append((
            r.levelno, r.getMessage(), getattr(r, "evo_module", None), getattr(r, "evo_mono", None),
        ))
        logger.addHandler(catcher)
        try:
            q = Queue()
            with mock.patch("live_collect.collect", side_effect=lambda **_: evo_log.EVO_LOGW("child", "子进程告警")):
                evo_app.collect_process(None, q)
            rec = evo_app.Recorder()
            records.clear()
            rec._read(_FakeProc(), q, {"saved": 0})
            self.assertIn((logging.WARNING, "子进程告警", "child"), [item[:3] for item in records])

            wq = Queue()
            closed = []

            def fake_run(_url, _focus):
                evo_log.EVO_LOGI("window_child", "窗口子进程正常日志")

            with mock.patch.object(webview2, "available", return_value=True), \
                 mock.patch.dict(sys.modules, {"app_window": SimpleNamespace(run=fake_run)}):
                webview2.run_window("http://127.0.0.1:5000/", None, wq)
            panel = evo_app.PanelServer(on_window_closed=lambda: closed.append(True))
            records.clear()
            with mock.patch("evo_app.webbrowser.open") as open_browser:
                panel._watch_window(_FakeProc(), wq, "http://127.0.0.1:5000/")
            self.assertIn((logging.INFO, "窗口子进程正常日志", "window_child"), [item[:3] for item in records])
            self.assertTrue(all(isinstance(item[3], float) for item in records))
            self.assertEqual(closed, [True])
            open_browser.assert_not_called()
        finally:
            logger.removeHandler(catcher)
            logger.setLevel(old_level)
            logger.propagate = old_propagate

    def test_startup_env_summary_and_system_load_warn(self):
        summary = evo_app._startup_env_summary()
        self.assertTrue(summary.startswith("环境："))
        self.assertIn("截屏 ", summary)
        self.assertIn("录像 ", summary)
        self.assertIn("语言 ", summary)
        self.assertIn("比例 ", summary)

        caught = []
        evo_logger = logging.getLogger("evo")
        old_level = evo_logger.level
        evo_logger.setLevel(logging.INFO)
        handler = logging.Handler()
        handler.emit = lambda r: caught.append((r.levelno, r.getMessage()))
        evo_logger.addHandler(handler)
        try:
            bad = system_load.Watch(root=2, snap=lambda: (_ for _ in ()).throw(OSError("pdh-fail")),
                                    gpu=SimpleNamespace(read=lambda: None, close=lambda: None))
            self.assertEqual(bad.text(), "")
            self.assertTrue(bad.broken)
            self.assertEqual(bad.text(), "")
        finally:
            evo_logger.removeHandler(handler)
            evo_logger.setLevel(old_level)
        warns = [m for lvl, m in caught if lvl == logging.WARNING and "电脑负担监控出错" in m]
        self.assertEqual(len(warns), 1)
        self.assertIn("pdh-fail", warns[0])

    def test_shot_error_macro_rate_limit(self):
        with TemporaryDirectory() as tmp:
            def fail_encode(_ext, _frame):
                class _Buf:
                    def tofile(self, target_path):
                        raise PermissionError(13, "Permission denied", str(target_path))

                return True, _Buf()

            evo_log.reset_rate_limits()
            with mock.patch.object(live_collect.cv2, "imencode", side_effect=fail_encode), \
                 capture_evo_logs() as lines, \
                 mock.patch("evo_log.time.monotonic", side_effect=[100.0, 100.2, 100.9, 101.0, 131.0]):
                for i in range(5):
                    target = Path(tmp) / f"xp_08000{i}_still.png"
                    self.assertFalse(live_collect._shot(target, None))
            evo_log.reset_rate_limits()
        self.assertEqual(len(lines), 2)
        self.assertIn("截图没存下", lines[0])
        self.assertNotIn("⚠", lines[0])

    def test_parsers_compat_with_level_tags_and_packs_levels(self):
        raw_old = (
            "2026-12-17 08:00:00 [INFO] [08:00:00] 进入大厅\n"
            "2026-12-17 08:00:01 [INFO] 提示音：对局结束\n"
            "2026-12-17 08:00:02 [INFO] [08:00:00] 第 1 局（编号 1）\n"
            "2026-12-17 08:00:05 [INFO] [08:00:00] 提示音：总结页读完了\n"
            "2026-12-17 08:00:06 [INFO] 试录结果：OBS · 成功 · 5.0 秒\n"
            "2026-12-17 08:00:07 [WARN] [08:00:07] 已经 2 分钟没截到新画面\n"
        )
        raw_new = (
            "[25680.000 2026-12-17 08:00:00.000] [I|live_collect] [08:00:00] 进入大厅\n"
            "[25680.100 2026-12-17 08:00:01.000] [I|live_collect] 提示音：对局结束\n"
            "[25680.200 2026-12-17 08:00:02.000] [I|live_collect] [08:00:00] 第 1 局（编号 1）\n"
            "[25680.500 2026-12-17 08:00:05.000] [I|live_collect] [08:00:00] 提示音：总结页读完了\n"
            "[25680.600 2026-12-17 08:00:06.000] [I|live_collect] 试录结果：OBS · 成功 · 5.0 秒\n"
            "[25680.700 2026-12-17 08:00:07.000] [W|live_collect] [08:00:07] 已经 2 分钟没截到新画面\n"
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_path = root / "evo.log"
            for raw, expected_range, expected_trial in (
                (raw_old, ("2026-12-17 08:00:00", "2026-12-17 08:00:07"),
                 "2026-12-17 08:00:06 试录结果：OBS · 成功 · 5.0 秒"),
                (raw_new, ("2026-12-17 08:00:00.000", "2026-12-17 08:00:07.000"),
                 "2026-12-17 08:00:06.000 试录结果：OBS · 成功 · 5.0 秒"),
            ):
                log_path.write_text(raw, encoding="utf-8")
                trials = []
                start, end = fetch_logs.time_range(log_path, trials)
                self.assertEqual((start, end), expected_range)
                self.assertEqual(trials, [expected_trial])
                speed = subprocess.check_output(
                    [sys.executable, str(TOOLS / "log_speed.py"), str(log_path)], encoding="utf-8"
                )
                self.assertIn("中位 3 秒", speed)
                self.assertIn("中位 4 秒", speed)
            log_path.write_text(raw_new, encoding="utf-8")
            events = tester_answers.log_events(root, datetime(2026, 12, 17, 7, 59, 0), datetime(2026, 12, 17, 8, 5, 0))
            self.assertEqual(events, [(datetime(2026, 12, 17, 8, 0, 0), "lobby")])

            pack_path = root / "packs.log"
            ts = datetime(2026, 12, 17, 9, 0, 0, 123000)
            with mock.patch.object(pack_watcher.time, "monotonic", return_value=25680.199):
                pack_watcher._append_pack_log(pack_path, ts, "开箱计数器已启动")
                pack_watcher._append_pack_log(pack_path, ts, "待核对：稀有", level="WARN")
                pack_watcher._append_pack_log(pack_path, ts, "保存开箱记录失败：locked", level="ERROR")
            pack_text = pack_path.read_text(encoding="utf-8")
            self.assertIn("[25680.199 2026-12-17 09:00:00.123] [I|pack_watcher] 开箱计数器已启动", pack_text)
            self.assertIn("[25680.199 2026-12-17 09:00:00.123] [W|pack_watcher] 待核对：稀有", pack_text)
            self.assertIn("[25680.199 2026-12-17 09:00:00.123] [E|pack_watcher] 保存开箱记录失败：locked", pack_text)


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LogFoundationTest)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    unittest.main()
