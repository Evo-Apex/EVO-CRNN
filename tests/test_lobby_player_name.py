"""大厅玩家名独立上报与来源权威分级契约测试。

验证：
1. 总结页先写入 1 字符误读（Komaeda301）后，大厅写入正确名（Komaeda307）可按更高来源权威度覆盖并回改本轮已存对局；
2. 大厅先写入正确名（Komaeda307）后，总结页与对局中相似误读（Komaeda301）均被拦截保持原名；
3. 总结页先写入正确名后经大厅同名确认，权威度提升至大厅，后续总结页相似误读仍被拦截；
4. 无段位（非排位）与段位识别失败的大厅均可在连续 2 帧一致后独立上报玩家名，单帧抖动不误报且不重复上报。
"""

from datetime import datetime, timedelta
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from _bootstrap import CODE, ensure_path

ensure_path(CODE)

import lobby
from post_match import PostMatch
import storage


class PlayerNameAuthorityTests(unittest.TestCase):
    def setUp(self):
        self.conn = storage.connect(":memory:")
        self.post = PostMatch(self.conn)
        self.t0 = datetime(2026, 12, 20, 20, 0, 0)

    def tearDown(self):
        self.conn.close()

    def _save_summary_match(self, player_name, offset_seconds=0):
        when = self.t0 + timedelta(seconds=offset_seconds)
        match_id = storage.insert_match(self.conn, {"ended_at": f"{when:%Y-%m-%d %H:%M:%S}"})
        self.post.on_summary_saved(match_id, {"placement": 5}, when, player_name)
        return match_id

    def test_lobby_overrides_similar_summary_misread_and_updates_saved_match(self):
        match_id = self._save_summary_match("Komaeda301")
        self.assertEqual(self.post.player_name, "Komaeda301")
        self.assertEqual(storage.get_match(self.conn, match_id)["player_name"], "Komaeda301")

        self.post.on_player_name("Komaeda307", self.t0 + timedelta(seconds=30), "大厅")

        self.assertEqual(self.post.player_name, "Komaeda307")
        self.assertEqual(storage.get_match(self.conn, match_id)["player_name"], "Komaeda307")

    def test_lobby_name_blocks_similar_summary_and_hud_misreads(self):
        self.post.on_player_name("Komaeda307", self.t0, "大厅")
        match_id = self._save_summary_match("Komaeda301", offset_seconds=60)
        self.post.on_player_name("Komaeda301", self.t0 + timedelta(seconds=90), "对局中")

        self.assertEqual(self.post.player_name, "Komaeda307")
        self.assertEqual(storage.get_match(self.conn, match_id)["player_name"], "Komaeda307")

    def test_summary_overrides_similar_hud_misread_and_lobby_confirms_authority(self):
        self.post.on_player_name("Komaeda301", self.t0, "对局中")
        self.post.on_player_name("Komaeda307", self.t0 + timedelta(seconds=10), "总结页")
        self.assertEqual(self.post.player_name, "Komaeda307")

        # 大厅同名确认后权威度升至大厅 后续总结页相似误读应被拦截
        self.post.on_player_name("Komaeda307", self.t0 + timedelta(seconds=20), "大厅")
        self.post.on_player_name("Komaeda301", self.t0 + timedelta(seconds=30), "总结页")
        self.assertEqual(self.post.player_name, "Komaeda307")

    def test_lobby_override_respects_manually_edited_match(self):
        match_id = self._save_summary_match("Komaeda301")
        storage.update_match(self.conn, match_id, {"player_name": "Komaeda301", "edited": "player_name"})

        self.post.on_player_name("Komaeda307", self.t0 + timedelta(seconds=30), "大厅")

        self.assertEqual(self.post.player_name, "Komaeda307")
        self.assertEqual(storage.get_match(self.conn, match_id)["player_name"], "Komaeda301")


class LobbyNameDecoupleTests(unittest.TestCase):
    def setUp(self):
        self.conn = storage.connect(":memory:")
        self.post = PostMatch(self.conn)
        self.t0 = datetime(2026, 12, 20, 21, 0, 0)

    def tearDown(self):
        self.conn.close()

    def test_non_ranked_lobby_reports_stable_name_after_two_frames(self):
        blank_with_name = {
            "tier": None, "division": None, "progress": None, "score": None,
            "name": "Komaeda307", "text_division": None, "emblem": None,
        }
        reader = SimpleNamespace(
            cfg={"give_up_blank_reads": 2, "max_reads": 6, "language": "zh-CN"},
            read=lambda _frame, **_kw: dict(blank_with_name),
        )
        watcher = lobby.LobbyWatcher(reader, self.post, self.conn)

        # 第 1 帧仅缓存 未达到 2 帧防抖不上报
        watcher.update("lobby", "frame", self.t0)
        self.assertIsNone(self.post.player_name)

        # 第 2 帧同名防抖通过 即使无段位触发 give_up 也能上报大厅玩家名
        watcher.update("lobby", "frame", self.t0 + timedelta(seconds=1))
        self.assertEqual(self.post.player_name, "Komaeda307")
        self.assertTrue(watcher.done)
        self.assertEqual(watcher.saved, 0)

    def test_non_ranked_lobby_single_frame_glitch_does_not_report(self):
        readings = iter([
            {"tier": None, "division": None, "progress": None, "score": None, "name": "Komaeda301"},
            {"tier": None, "division": None, "progress": None, "score": None, "name": "Komaeda307"},
        ])
        reader = SimpleNamespace(
            cfg={"give_up_blank_reads": 2, "max_reads": 6, "language": "zh-CN"},
            read=lambda _frame, **_kw: next(readings),
        )
        watcher = lobby.LobbyWatcher(reader, self.post, self.conn)

        watcher.update("lobby", "frame", self.t0)
        watcher.update("lobby", "frame", self.t0 + timedelta(seconds=1))
        self.assertIsNone(self.post.player_name)

    def test_rank_failure_lobby_reports_stable_name_once_and_overrides_summary(self):
        self.post.on_player_name("Komaeda301", self.t0, "总结页")
        partial = {
            "tier": "钻石", "division": None, "progress": None, "score": None,
            "name": "Komaeda307", "text_division": None, "emblem": None,
        }
        calls = []
        orig_on_name = self.post.on_player_name

        def spy(name, when, where):
            calls.append((name, where))
            return orig_on_name(name, when, where)

        self.post.on_player_name = spy
        reader = SimpleNamespace(
            cfg={"give_up_blank_reads": 2, "max_reads": 4, "language": "zh-CN"},
            read=lambda _frame, **_kw: dict(partial),
        )
        watcher = lobby.LobbyWatcher(reader, self.post, self.conn)

        for i in range(4):
            watcher.update("lobby", "frame", self.t0 + timedelta(seconds=10 + i))

        self.assertEqual(self.post.player_name, "Komaeda307")
        self.assertEqual(calls, [("Komaeda307", "大厅")])
        self.assertEqual(watcher.saved, 0)

    def test_ranked_lobby_save_does_not_duplicate_on_player_name(self):
        good = {
            "tier": "白金", "division": "IV", "progress": 142, "score": 9142,
            "name": "Komaeda307", "text_division": "IV", "emblem": "IV",
        }
        calls = []
        orig_on_name = self.post.on_player_name

        def spy(name, when, where):
            calls.append((name, where))
            return orig_on_name(name, when, where)

        self.post.on_player_name = spy
        reader = SimpleNamespace(
            cfg={"give_up_blank_reads": 2, "max_reads": 6, "language": "zh-CN"},
            read=lambda _frame, **_kw: dict(good),
        )
        watcher = lobby.LobbyWatcher(reader, self.post, self.conn)

        with patch("lobby.storage.save_lobby") as save_lobby, patch("calibration.calibrate"):
            watcher.update("lobby", "frame", self.t0)
            watcher.update("lobby", "frame", self.t0 + timedelta(seconds=1))

        self.assertEqual(calls, [("Komaeda307", "大厅")])
        self.assertEqual(watcher.saved, 1)
        self.assertEqual(save_lobby.call_args[0][1]["player_name"], "Komaeda307")

    def test_non_ranked_calibrated_rois_reports_name_when_official_empty(self):
        empty = {
            "tier": None, "division": None, "progress": None, "score": None,
            "name": None, "text_division": None, "emblem": None,
        }
        calibrated_name = {**empty, "name": "Komaeda307"}
        rois = {"lobby_name": (10, 20, 120, 30)}
        reader = SimpleNamespace(
            cfg={"give_up_blank_reads": 2, "max_reads": 6, "language": "zh-CN"},
            read=lambda _frame, field_rois=None: dict(calibrated_name if field_rois else empty),
        )
        watcher = lobby.LobbyWatcher(reader, self.post, self.conn)

        watcher.update("lobby", "frame", self.t0, field_rois=rois)
        self.assertIsNone(self.post.player_name)
        self.assertFalse(watcher.done)

        watcher.update("lobby", "frame", self.t0 + timedelta(seconds=1), field_rois=rois)
        self.assertEqual(self.post.player_name, "Komaeda307")
        self.assertTrue(watcher.done)
        self.assertEqual(watcher.saved, 0)
        self.assertFalse(watcher.calibrated)

    def test_ranked_calibrated_partial_frames_do_not_give_up_and_later_save(self):
        empty = {
            "tier": None, "division": None, "progress": None, "score": None,
            "name": None, "text_division": None, "emblem": None,
        }
        partial = {
            "tier": "白金", "division": "IV", "progress": None, "score": None,
            "name": "Komaeda307", "text_division": "IV", "emblem": "IV",
        }
        full = {
            "tier": "白金", "division": "IV", "progress": 142, "score": 9142,
            "name": "Komaeda307", "text_division": "IV", "emblem": "IV",
        }
        calibrated_seq = iter([partial, partial, full, full])
        rois = {"lobby_panel": (1, 2, 3, 4), "lobby_name": (10, 20, 120, 30)}
        reader = SimpleNamespace(
            cfg={"give_up_blank_reads": 2, "max_reads": 6, "language": "zh-CN"},
            read=lambda _frame, field_rois=None: dict(next(calibrated_seq) if field_rois else empty),
        )
        watcher = lobby.LobbyWatcher(reader, self.post, self.conn)

        with patch("lobby.storage.save_lobby") as save_lobby, patch("calibration.calibrate"):
            watcher.update("lobby", "frame", self.t0, field_rois=rois)
            watcher.update("lobby", "frame", self.t0 + timedelta(seconds=1), field_rois=rois)
            self.assertFalse(watcher.done)
            self.assertEqual(watcher.blank, 0)
            self.assertEqual(self.post.player_name, "Komaeda307")
            self.assertFalse(watcher.calibrated)

            watcher.update("lobby", "frame", self.t0 + timedelta(seconds=2), field_rois=rois)
            watcher.update("lobby", "frame", self.t0 + timedelta(seconds=3), field_rois=rois)

        self.assertTrue(watcher.done)
        self.assertEqual(watcher.saved, 1)
        self.assertTrue(watcher.calibrated)
        self.assertEqual(save_lobby.call_args[0][1]["player_name"], "Komaeda307")
        self.assertEqual(save_lobby.call_args[0][1]["score"], 9142)

    def test_complementary_official_and_calibrated_reads_merge_without_marking_calibrated(self):
        only_name = {
            "tier": None, "division": None, "progress": None, "score": None,
            "name": "Komaeda307", "text_division": None, "emblem": None,
        }
        only_tier = {
            "tier": "钻石", "division": "II", "progress": None, "score": None,
            "name": None, "text_division": "III", "emblem": "II",
        }
        rois = {"lobby_panel": (1, 2, 3, 4), "lobby_name": (10, 20, 120, 30)}

        for user_regions in (False, True):
            with self.subTest(user_regions=user_regions):
                reader = SimpleNamespace(
                    cfg={"give_up_blank_reads": 2, "max_reads": 6, "language": "zh-CN"},
                    read=lambda _frame, field_rois=None: dict(only_tier if field_rois else only_name),
                )
                watcher = lobby.LobbyWatcher(reader, self.post, self.conn)
                watcher.user_regions = user_regions

                merged = watcher._read("frame", rois)
                self.assertEqual(merged["name"], "Komaeda307")
                self.assertEqual(merged["tier"], "钻石")
                self.assertEqual(merged["division"], "II")
                self.assertEqual(merged["text_division"], "III")
                self.assertEqual(merged["emblem"], "II")
                self.assertFalse(watcher.calibrated)


def main():
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        loader.loadTestsFromTestCase(case) for case in (PlayerNameAuthorityTests, LobbyNameDecoupleTests)
    )
    return unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite).wasSuccessful()


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
