"""单昵称删除（归并改名或彻底删除）与小程序云同步契约测试"""

import sys
import tempfile
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tests"))

from fake_game import report  # noqa: E402  先设临时数据目录 不碰真实 data

import app_settings  # noqa: E402
import cloud_sync  # noqa: E402
import game_accounts  # noqa: E402
import panel_app  # noqa: E402
import paths  # noqa: E402
import storage  # noqa: E402


def _make_dir(prefix):
    return Path(tempfile.mkdtemp(prefix=prefix, dir=storage.DB_PATH.parent.parent))


def _insert_match(conn, player_name, ended_at, *, kills=2, damage=600, evidence_path=None):
    return storage.insert_match(conn, {
        "started_at": ended_at,
        "ended_at": ended_at,
        "player_name": player_name,
        "mode": "ranked",
        "map": "世界边缘",
        "legend": "恶灵",
        "placement": 4,
        "kills": kills,
        "damage": damage,
        "rp_delta": 15,
        "rank_tier": "黄金",
        "rank_division": "II",
        "rank_progress": 200,
        "needs_review": 0,
        "evidence_path": evidence_path,
    })


def _setup_two_name_account(conn, main_name="MainPlayer", typo_name="MainP1ayer"):
    m1 = _insert_match(conn, main_name, "2026-12-01 20:00:00", kills=5, damage=1200)
    m2 = _insert_match(conn, typo_name, "2026-12-01 20:30:00", kills=1, damage=300)
    m3 = _insert_match(conn, typo_name, "2026-12-01 21:00:00", kills=2, damage=500)
    accts = storage.accounts(conn)
    acct_id = accts[0]["id"]
    if len(accts) > 1:
        storage.answer_name(conn, typo_name, acct_id)
    storage.save_lobby(conn, {
        "read_at": "2026-12-01 19:55:00", "player_name": main_name, "account_id": acct_id,
        "rank_tier": "黄金", "rank_division": "II", "rank_progress": 200, "score": 6200,
    })
    storage.save_lobby(conn, {
        "read_at": "2026-12-01 20:25:00", "player_name": typo_name, "account_id": acct_id,
        "rank_tier": "黄金", "rank_division": "II", "rank_progress": 215, "score": 6215,
    })
    return acct_id, m1, m2, m3


def _snapshot_sent(conn, db_path):
    app_settings.set_value(cloud_sync._key(cloud_sync.OLD_KEY, db_path), True)
    sent = {"m": {}, "l": {}, "a": None}
    matches, lobby, _, acc = cloud_sync.pending(conn, sent, db_path=db_path)
    for key, digest, _ in matches:
        sent["m"][key] = digest
    for key, digest, _ in lobby:
        sent["l"][key] = digest
    if acc is not None:
        sent["a"] = acc[0]
    return sent


def test_absorb_player_name_and_cloud_sync():
    folder = _make_dir("evo-delname-absorb-")
    db = folder / "absorb.db"
    with closing(storage.connect(db)) as conn:
        acct_id, m1, m2, m3 = _setup_two_name_account(conn, "Alpha Main", "Alpha Typo")
        sent = _snapshot_sent(conn, db)
        stamp_key = cloud_sync._stamp_key(db)
        with cloud_sync._stamp_lock:
            cloud_sync._idle_stamps[stamp_key] = ("dummy", "stamp")

        res = game_accounts.remove_player_name(conn, acct_id, "Alpha Typo", absorb_into="Alpha Main", db_path=db)
        assert res["ok"] is True
        assert res["mode"] == "absorb"
        assert res["counts"]["matches"] == 2
        assert res["counts"]["lobby"] == 1

        pn_keys = {r[0] for r in conn.execute("SELECT name_key FROM player_names WHERE account_id = ?", (acct_id,))}
        assert "AlphaTypo" not in pn_keys
        assert "AlphaMain" in pn_keys

        rows = conn.execute("SELECT match_id, player_name FROM matches ORDER BY match_id").fetchall()
        assert [(r["match_id"], r["player_name"]) for r in rows] == [
            (m1, "Alpha Main"), (m2, "Alpha Main"), (m3, "Alpha Main"),
        ]
        lobby_names = [r[0] for r in conn.execute("SELECT player_name FROM lobby_readings ORDER BY reading_id")]
        assert lobby_names == ["Alpha Main", "Alpha Main"]

        acc_payload = cloud_sync.accounts_payload(conn)
        all_keys = {k for a in acc_payload["accounts"] for k in a["keys"]}
        assert "AlphaTypo" not in all_keys
        assert "AlphaMain" in all_keys

        pending_m, pending_l, pending_d, pending_a = cloud_sync.pending(conn, sent, db_path=db)
        assert {mid for mid, _, _ in pending_m} == {str(m2), str(m3)}
        assert len(pending_l) == 1
        assert pending_d == []
        assert pending_a is not None
        with cloud_sync._stamp_lock:
            assert stamp_key not in cloud_sync._idle_stamps


def test_delete_player_name_thorough_and_cloud_sync():
    folder = _make_dir("evo-delname-delete-")
    db = folder / "delete.db"
    with closing(storage.connect(db)) as conn:
        acct_id, m1, m2, m3 = _setup_two_name_account(conn, "MainHero", "WrongHero")
        conn.execute(
            "INSERT INTO teammates (match_id, slot, name, legend, damage, kills) VALUES (?, 1, 'MateA', '恶灵', 500, 2)",
            (m2,),
        )
        conn.execute(
            "INSERT INTO teammates (match_id, slot, name, legend, damage, kills) VALUES (?, 1, 'MateKeep', '侵蚀', 900, 4)",
            (m1,),
        )
        conn.execute("INSERT INTO weapon_holds (match_id, weapon, start_s, end_s) VALUES (?, 'r301', 0, 120)", (m2,))
        conn.execute("INSERT INTO weapon_holds (match_id, weapon, start_s, end_s) VALUES (?, 'flatline', 0, 90)", (m1,))
        conn.execute("INSERT INTO readings (match_id, field, source, value) VALUES (?, 'kills', '总结页', '1')", (m2,))
        conn.execute(
            "INSERT INTO season_stats (player_name, season, kind, season_name, games, read_at, status, account_id) "
            "VALUES ('WrongHero', 28, 'all', '测试赛季', 10, '2026-12-01 21:00:00', 'saved', ?)",
            (acct_id,),
        )
        conn.execute(
            "INSERT INTO pack_batches (recorded_at, player_name, account_id, quantity, pack_type, status, source) "
            "VALUES ('2026-12-01 21:05:00', 'WrongHero', ?, 5, 'normal', 'confirmed', 'manual')",
            (acct_id,),
        )
        conn.commit()

        sent = _snapshot_sent(conn, db)
        res = game_accounts.remove_player_name(conn, acct_id, "WrongHero", absorb_into=None, db_path=db)
        assert res["ok"] is True
        assert res["mode"] == "delete"
        assert res["counts"]["matches"] == 2
        assert res["counts"]["lobby"] == 1
        assert res["backup"] is not None and Path(res["backup"]).exists()

        remaining_ids = [r[0] for r in conn.execute("SELECT match_id FROM matches ORDER BY match_id")]
        assert remaining_ids == [m1]
        assert conn.execute("SELECT COUNT(*) FROM teammates WHERE match_id IN (?, ?)", (m2, m3)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM teammates WHERE match_id = ?", (m1,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM weapon_holds WHERE match_id IN (?, ?)", (m2, m3)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM weapon_holds WHERE match_id = ?", (m1,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM readings WHERE match_id = ?", (m2,)).fetchone()[0] == 0
        lobby_names = [r[0] for r in conn.execute("SELECT player_name FROM lobby_readings")]
        assert lobby_names == ["MainHero"]
        pn_keys = {r[0] for r in conn.execute("SELECT name_key FROM player_names WHERE account_id = ?", (acct_id,))}
        assert pn_keys == {"MainHero"}
        season_names = [r[0] for r in conn.execute("SELECT player_name FROM season_stats WHERE account_id = ?", (acct_id,))]
        assert season_names == ["MainHero"]
        pack_names = [r[0] for r in conn.execute("SELECT player_name FROM pack_batches WHERE account_id = ?", (acct_id,))]
        assert pack_names == ["MainHero"]

        acc_payload = cloud_sync.accounts_payload(conn)
        all_keys = {k for a in acc_payload["accounts"] for k in a["keys"]}
        assert "WrongHero" not in all_keys
        assert "MainHero" in all_keys

        _, _, pending_d, pending_a = cloud_sync.pending(conn, sent, db_path=db)
        assert sorted(pending_d) == sorted([m2, m3])
        assert pending_a is not None


def test_boundary_single_name_cross_account_and_panel_routes():
    folder = _make_dir("evo-delname-route-")
    db = folder / "route.db"
    shot_dir = paths.CAPTURES_DIR / "live" / "20261201_203000"
    shot_dir.mkdir(parents=True, exist_ok=True)
    shot_file = shot_dir / "typo_shot_delete_name.png"
    shot_file.write_bytes(b"fake-png")
    with closing(storage.connect(db)) as conn:
        acct_a, _, m2, _ = _setup_two_name_account(conn, "HeroOne", "HeroTypo")
        conn.execute(
            "UPDATE matches SET evidence_path = ? WHERE match_id = ?",
            (str(paths.data_relative(shot_file)), m2),
        )
        conn.commit()
        _insert_match(conn, "SoloAcct", "2026-12-02 10:00:00")
        storage.answer_name(conn, "SoloAcct")
        accts = {a["name"]: a["id"] for a in storage.accounts(conn)}
        acct_solo = accts["SoloAcct"]

        # 仅剩 1 个昵称时拒绝删除
        r_single = game_accounts.remove_player_name(conn, acct_solo, "SoloAcct", absorb_into=None, db_path=db)
        assert r_single["ok"] is False
        assert "1 个" in r_single["error"]

        # 跨账号伪造 name_key 时拒绝删除
        r_cross = game_accounts.remove_player_name(conn, acct_a, "SoloAcct", absorb_into=None, db_path=db)
        assert r_cross["ok"] is False
        assert "不属于" in r_cross["error"]

        # 跨账号伪造 absorb_into 时拒绝归并
        r_cross_absorb = game_accounts.remove_player_name(conn, acct_a, "HeroTypo", absorb_into="SoloAcct", db_path=db)
        assert r_cross_absorb["ok"] is False

    token = panel_app.app.config["TOKEN"]
    old_db = panel_app.app.config.get("DB")
    panel_app.app.config["DB"] = db
    try:
        client = panel_app.app.test_client()
        # 缺失 CSRF token 必须返回 403
        resp_no_csrf = client.post("/accounts/delete-name", data={
            "account_id": str(acct_a), "name_key": "HeroTypo", "mode": "delete",
        })
        assert resp_no_csrf.status_code == 403

        # 账户页仅为多昵称账号展示删除昵称按钮，单昵称账号不展示
        page = client.get("/account")
        assert page.status_code == 200
        html = page.get_data(as_text=True)
        assert 'data-name-key="HeroTypo"' in html
        assert 'data-name-key="SoloAcct"' not in html

        # 路由端到端彻底删除（同时清理截图文件）
        resp_del = client.post("/accounts/delete-name", data={
            "token": token, "account_id": str(acct_a), "name_key": "HeroTypo", "mode": "delete",
        }, follow_redirects=True)
        assert resp_del.status_code == 200
        body = resp_del.get_data(as_text=True)
        assert "已删除游戏昵称 HeroTypo" in body
        assert "小程序" in body
        assert ".bak-name-" in body
        assert not shot_file.exists()

        # 删除后 acct_a 仅剩 1 个昵称，再次删除应被拒绝且页面不再展示按钮
        assert 'data-name-key="HeroOne"' not in body
        resp_last = client.post("/accounts/delete-name", data={
            "token": token, "account_id": str(acct_a), "name_key": "HeroOne", "mode": "delete",
        }, follow_redirects=True)
        assert "1 个" in resp_last.get_data(as_text=True)

        # 路由端到端归并改名
        with closing(storage.connect(db)) as conn:
            _insert_match(conn, "HeroMistake", "2026-12-03 10:00:00")
            storage.answer_name(conn, "HeroMistake", acct_a)
        resp_abs = client.post("/accounts/delete-name", data={
            "token": token, "account_id": str(acct_a), "name_key": "HeroMistake",
            "mode": "absorb", "target_name": "HeroOne",
        }, follow_redirects=True)
        assert resp_abs.status_code == 200
        abs_body = resp_abs.get_data(as_text=True)
        assert "归并到 HeroOne" in abs_body
        assert "小程序" in abs_body
    finally:
        if old_db is None:
            panel_app.app.config.pop("DB", None)
        else:
            panel_app.app.config["DB"] = old_db


def main():
    print("单昵称删除（归并改名 / 彻底删除）与小程序云同步")
    checks = [
        ("同账号多昵称归并改名移除错名并触发云同步更新", test_absorb_player_name_and_cloud_sync),
        ("同账号多昵称彻底删除级联清理并生成云同步 deleted", test_delete_player_name_thorough_and_cloud_sync),
        ("单昵称/跨账号/CSRF 边界拒绝与面板路由交互闭环", test_boundary_single_name_cross_account_and_panel_routes),
    ]
    out = {}
    for label, fn in checks:
        try:
            fn()
            out[label] = True
        except AssertionError:
            out[label] = False
            raise
    return report(out)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
