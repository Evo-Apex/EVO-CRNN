"""SummaryWatcher 同局防重写入守卫与单字段 OCR 抖动容忍去重的离线契约测试。"""

import ctypes
import sys
import types
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from _bootstrap import CODE, ensure_path

ensure_path(CODE)


def _import_modules():
    if sys.platform != "win32":
        # 非 Windows 环境仅在导入前补齐系统依赖桩 避免脱离 Windows 无法复核去重契约
        if not hasattr(ctypes, "WinDLL"):
            ctypes.WinDLL = mock.MagicMock(return_value=mock.MagicMock())
        if not hasattr(ctypes, "windll"):
            ctypes.windll = mock.MagicMock()
        if not hasattr(ctypes, "WINFUNCTYPE"):
            ctypes.WINFUNCTYPE = ctypes.CFUNCTYPE
        for name in ("winreg", "msvcrt", "winsound", "comtypes", "dxcam", "mss", "wgc_winrt"):
            sys.modules.setdefault(name, mock.MagicMock())
        if "rapidocr" not in sys.modules:
            stub = types.ModuleType("rapidocr")
            stub.__file__ = str(Path(__file__).resolve())
            stub.RapidOCR = mock.MagicMock()
            sys.modules["rapidocr"] = stub
    import numpy as np
    import live_collect
    import post_match
    import storage

    return np, live_collect, post_match, storage


np, live_collect, post_match, storage = _import_modules()


def _field(name, label, value):
    return {
        "name": name,
        "label": label,
        "value": value,
        "raw": "" if value is None else str(value),
        "score": 0.95 if value is not None else 0.0,
        "ms": 1.0,
        "status": "ok" if value is not None else "not_found",
    }


def _summary_results(
    *,
    placement=8,
    squad_kills=3,
    kda=(1, 1, 2),
    damage=208,
    survival_time="10:15",
    revives=0,
    respawns=0,
):
    return {
        "placement": _field("placement", "名次", placement),
        "squad_kills": _field("squad_kills", "小队总击杀", squad_kills),
        "kda": _field("kda", "击杀/助攻/击倒", kda),
        "damage": _field("damage", "伤害", damage),
        "survival_time": _field("survival_time", "生存时间", survival_time),
        "revives": _field("revives", "急救", revives),
        "respawns": _field("respawns", "重生", respawns),
    }


class SummarySameRoundDedupTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.run_dir = Path(self._tmp.name)
        self.conn = storage.connect(":memory:")
        self.addCleanup(self.conn.close)
        self.post = post_match.PostMatch(self.conn)
        self.watcher = live_collect.SummaryWatcher(
            None, {}, self.conn, self.post, self.run_dir, 10.0
        )
        self.frame = np.zeros((40, 40, 3), dtype=np.uint8)
        self.t0 = datetime(2026, 12, 20, 21, 0, 0)

    def test_same_round_single_field_jitter_does_not_duplicate_or_finish(self):
        """同局窗口内已完整入库后单字段 OCR 抖动（damage 208->22）不重复入库且不提前 finish。"""
        with mock.patch("live_collect._shot", return_value=True):
            self.watcher._record(_summary_results(damage=208), [], self.frame, self.t0)
            first_id = self.post.match_id
            self.watcher._record(
                _summary_results(damage=22),
                [],
                self.frame,
                self.t0 + timedelta(seconds=9),
            )

        rows = storage.all_matches(self.conn)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["match_id"], first_id)
        self.assertEqual(rows[0]["damage"], 208)
        self.assertEqual(self.post.match_id, first_id)
        self.assertEqual(self.watcher.last_saved["damage"], 208)

    def test_same_round_truncated_flash_frame_does_not_duplicate_or_finish(self):
        """同局窗口内已完整入库后残缺闪现帧（仅含 damage=22）不重复入库且不覆盖原记录。"""
        truncated = _summary_results(
            placement=None,
            squad_kills=None,
            kda=None,
            damage=22,
            survival_time=None,
            revives=None,
            respawns=None,
        )
        with mock.patch("live_collect._shot", return_value=True):
            self.watcher._record(_summary_results(damage=208), [], self.frame, self.t0)
            first_id = self.post.match_id
            self.watcher._record(
                truncated,
                ["名次：没读到", "击杀/助攻/击倒：没读到"],
                self.frame,
                self.t0 + timedelta(seconds=9),
            )

        rows = storage.all_matches(self.conn)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["match_id"], first_id)
        self.assertEqual(rows[0]["damage"], 208)
        self.assertEqual(self.post.match_id, first_id)
        self.assertEqual(self.watcher.last_saved["damage"], 208)

    def test_partial_saved_match_still_upgrades_normally(self):
        """首次未读全（last_saved_partial=True）时，后续完整帧仍走 _upgrade_if_same_page 正常补全。"""
        with mock.patch("live_collect._shot", return_value=True):
            self.watcher._record(
                _summary_results(placement=None, damage=208),
                ["名次：没读到（OCR 原文：无）"],
                self.frame,
                self.t0,
            )
            first_id = self.post.match_id
            self.assertTrue(self.watcher.last_saved_partial)
            self.watcher._record(
                _summary_results(placement=8, damage=208),
                [],
                self.frame,
                self.t0 + timedelta(seconds=4),
            )

        rows = storage.all_matches(self.conn)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["match_id"], first_id)
        self.assertEqual(rows[0]["placement"], 8)
        self.assertEqual(rows[0]["damage"], 208)
        self.assertEqual(rows[0]["needs_review"], 0)
        self.assertFalse(self.watcher.last_saved_partial)
        self.assertEqual(self.post.match_id, first_id)

    def test_new_match_after_lobby_reset_inserts_second_record(self):
        """回到大厅重置 PostMatch 后，紧接着的新对局即使间隔很短也可正常写入第 2 条记录。"""
        with mock.patch("live_collect._shot", return_value=True):
            self.watcher._record(_summary_results(damage=208), [], self.frame, self.t0)
            first_id = self.post.match_id
            self.post.finish(returned_to_lobby=True)
            self.assertIsNone(self.post.match_id)
            self.watcher._record(
                _summary_results(damage=22),
                [],
                self.frame,
                self.t0 + timedelta(seconds=9),
            )

        rows = storage.all_matches(self.conn)
        self.assertEqual(len(rows), 2)
        by_id = {r["match_id"]: r for r in rows}
        self.assertEqual(by_id[first_id]["damage"], 208)
        second_id = self.post.match_id
        self.assertNotEqual(second_id, first_id)
        self.assertEqual(by_id[second_id]["damage"], 22)

    def test_fast_new_match_with_missing_field_and_conflicting_stats_is_not_dropped(self):
        """漏检大厅/开局横幅时，同窗口内少读出字段但核心数据明显不同的极速新一局应放行入库。"""
        next_match = _summary_results(
            placement=2,
            squad_kills=7,
            kda=(4, 2, 5),
            damage=1350,
            survival_time="01:45",
            revives=None,
            respawns=0,
        )
        with mock.patch("live_collect._shot", return_value=True):
            self.watcher._record(_summary_results(damage=208), [], self.frame, self.t0)
            first_id = self.post.match_id
            self.watcher._record(
                next_match,
                ["急救：没读到（OCR 原文：无）"],
                self.frame,
                self.t0 + timedelta(seconds=60),
            )

        rows = storage.all_matches(self.conn)
        self.assertEqual(len(rows), 2)
        by_id = {r["match_id"]: r for r in rows}
        self.assertEqual(by_id[first_id]["damage"], 208)
        second_id = self.post.match_id
        self.assertNotEqual(second_id, first_id)
        self.assertEqual(by_id[second_id]["placement"], 2)
        self.assertEqual(by_id[second_id]["damage"], 1350)


def main() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SummarySameRoundDedupTests)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
