"""读取本地与导出日志：新毫秒前缀、旧版日志和旧版倒序还原，兼容异常栈与原生崩溃块。"""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from _bootstrap import CODE, TOOLS, ensure_path

ensure_path(CODE)
import log_export


class ExportReadTest(unittest.TestCase):
    def test_new_prefix_and_mixed_old_new_logs_keep_order(self):
        raw = (
            "[25680.199 2026-12-16 23:59:59.123] [I|live_collect] 开始\n"
            "2026-12-17 00:00:00 [INFO] 旧格式\n"
            "[25680.299 2026-12-17 00:00:01.456] [W|live_collect] [00:00:01] 警告\n"
            "  续行\n"
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "evo.log"
            path.write_text(raw, encoding="utf-8")
            self.assertEqual(list(log_export.chronological_entries(path)), [
                ("2026-12-16 23:59:59.123", "开始"),
                ("2026-12-17 00:00:00", "旧格式"),
                ("2026-12-17 00:00:01.456", "[00:00:01] 警告\n  续行"),
            ])

    def test_chronological_log_keeps_order_and_multiline_records(self):
        trace = ('Traceback (most recent call last):\r\n  File "app.py", line 3\r\n'
                 '    raise ValueError()\r\nValueError: failed')
        raw = ("2026-12-16 23:59:59 [INFO] 旧消息\r\n"
               f"2026-12-17 00:00:00 [ERROR] 发生错误\r\n{trace}\r\n"
               "2026-12-17 00:00:00 [INFO] 重试\r\n")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "evo.log"
            path.write_bytes(raw.encode("utf-8"))
            self.assertEqual(list(log_export.chronological_entries(path)), [
                ("2026-12-16 23:59:59", "旧消息"),
                ("2026-12-17 00:00:00", f"发生错误\n{trace.replace(chr(13), '')}"),
                ("2026-12-17 00:00:00", "重试"),
            ])

    def test_legacy_reversed_pack_log_is_restored(self):
        legacy = ("\ufeff2026-12-17 10:00:59.998  │  已记账\n"
                  "2026-12-17 10:01:00.105  │  开箱\n"
                  "2026-12-17 10:01:00.100  │  选择页\n")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "packs.log.1"
            path.write_text(legacy, encoding="utf-8")
            self.assertEqual(list(log_export.chronological_entries(path)), [
                ("2026-12-17 10:01:00.100", "选择页"),
                ("2026-12-17 10:01:00.105", "开箱"),
                ("2026-12-17 10:00:59.998", "已记账"),
            ])

    def test_legacy_reversed_traceback_and_day_break_are_restored(self):
        trace = ('Traceback (most recent call last):\r\n  File "app.py", line 3\r\n'
                 '    raise ValueError()\r\nValueError: failed')
        legacy = ("2026-12-17 00:00:00  │  重试\r\n"
                  "2026-12-17 00:00:00  │  发生错误\r\n"
                  f"{trace}\r\n\r\n"
                  "2026-12-16 23:59:59  │  旧消息")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "evo.log"
            path.write_bytes(legacy.encode("utf-8"))
            self.assertEqual(list(log_export.chronological_entries(path)), [
                ("2026-12-16 23:59:59", "旧消息"),
                ("2026-12-17 00:00:00", f"发生错误\n{trace.replace(chr(13), '')}"),
                ("2026-12-17 00:00:00", "重试"),
            ])

    def test_native_crash_and_partial_start_do_not_attach_to_previous_record(self):
        for label in ("Fatal Python error: Aborted", "Windows fatal exception: access violation"):
            raw = f"一段续行\r\n2026-12-17 10:00:00 运行中\r\n{label}\n\nCurrent thread 0x123:\n  File \"main.py\", line 5"
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "evo.log"
                path.write_text(raw, encoding="utf-8")
                self.assertEqual(list(log_export.chronological_entries(path)), [
                    ("2026-12-17 10:00:00", "运行中"),
                ])

    def test_log_speed_accepts_new_old_and_legacy_reversed_logs(self):
        raw = ("2026-12-17 08:00:01 [INFO] 提示音：对局结束\n"
               "2026-12-17 08:00:02 [INFO] [08:00:00] 第 1 局（编号 1）\n"
               "2026-12-17 08:00:05 [INFO] [08:00:00] 提示音：总结页读完了\n")
        new = ("[25680.199 2026-12-17 08:00:01.000] [I|live_collect] 提示音：对局结束\n"
               "[25680.299 2026-12-17 08:00:02.000] [I|live_collect] [08:00:00] 第 1 局（编号 1）\n"
               "[25680.599 2026-12-17 08:00:05.000] [I|live_collect] [08:00:00] 提示音：总结页读完了\n")
        legacy = ("2026-12-17 08:00:05  │  [INFO] [08:00:00] 提示音：总结页读完了\n"
                  "2026-12-17 08:00:02  │  [INFO] [08:00:00] 第 1 局（编号 1）\n"
                  "2026-12-17 08:00:01  │  [INFO] 提示音：对局结束\n")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "evo.log"
            reports = []
            for text in (raw, new, legacy):
                path.write_text(text, encoding="utf-8")
                reports.append(subprocess.check_output(
                    [sys.executable, str(TOOLS / "log_speed.py"), str(path)], encoding="utf-8"))
            self.assertEqual(reports[0], reports[1])
            self.assertEqual(reports[0], reports[2])
            self.assertIn("中位 3 秒", reports[1])
            self.assertIn("中位 4 秒", reports[1])

    def test_untimed_text_is_ignored(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "evo.log"
            path.write_text("普通文本\n  保留缩进\n", encoding="utf-8")
            self.assertEqual(list(log_export.chronological_entries(path)), [])


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ExportReadTest)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    unittest.main()
