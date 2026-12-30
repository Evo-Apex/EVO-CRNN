"""云备份空闲指纹短路与先哈希后压缩契约测试 覆盖零库复制跳过、元数据变动跳过 gzip、extras 与新局变更上传及强制备份

运行：python tests/test_cloud_backup.py
"""

import gzip
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tests"))

from fake_game import report  # noqa: E402  要在项目代码之前导入（设置临时数据文件夹）

import account  # noqa: E402
import account_store  # noqa: E402
import app_settings  # noqa: E402
import cloud_backup  # noqa: E402
import game_detect  # noqa: E402
import pack_storage  # noqa: E402
import storage  # noqa: E402


def _add_match(conn, ended_at, player_name="玩家甲", damage=1200):
    return storage.insert_match(conn, {
        "started_at": ended_at,
        "ended_at": ended_at,
        "player_name": player_name,
        "mode": "ranked",
        "map": "世界边缘",
        "legend": "恶灵",
        "placement": 3,
        "kills": 4,
        "damage": damage,
        "rp_delta": 30,
        "needs_review": 0,
    })


def _reset_settings():
    for key in (cloud_backup.LAST_KEY, cloud_backup.LAST_BY_ACCOUNT_KEY,
                cloud_backup.DISPLAY_NAMES_KEY, cloud_backup.DEFAULT_VIEW_KEY,
                pack_storage.PITY_BASE_KEY):
        app_settings.set_value(key, None)


def idle_fingerprint_short_circuit_checks(folder):
    """契约测试 1：完成一次真实备份后，库与 extras 未变更时直接指纹短路，不调用 backup_db、gzip 与上传接口"""
    out = {}
    _reset_settings()
    acct = {"id": "a" * 32, "email": "a@example.com", "nickname": "甲"}
    db_path = folder / "idle_short_circuit.db"
    conn = storage.connect(db_path)
    try:
        _add_match(conn, "2026-12-10 20:00:00", "玩家甲", damage=1500)
    finally:
        conn.close()
    account_store.sync_db_owner(db_path, acct["id"])
    app_settings.set_value(cloud_backup.DISPLAY_NAMES_KEY, {db_path.name: {"1": "主号"}})
    app_settings.set_value(cloud_backup.DEFAULT_VIEW_KEY, {db_path.name: "recent"})

    uploads = []

    def fake_call(method, path, data=None, headers=None, **kwargs):
        uploads.append((method, path, len(data or b""), dict(headers or {})))
        return {"ok": True, "day": "2026-12-10"}

    with mock.patch.object(account, "state", return_value=acct), \
            mock.patch.object(account, "device_id", return_value="d" * 32), \
            mock.patch.object(account, "device_label", return_value="TestPC"), \
            mock.patch.object(account, "call", side_effect=fake_call), \
            mock.patch.object(game_detect, "game_running", return_value=False):
        first = cloud_backup.backup_now(db_path=db_path)
        uploads.clear()

        with mock.patch.object(storage, "backup_db", wraps=storage.backup_db) as spy_backup_db, \
                mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            second = cloud_backup.backup_now(db_path=db_path)
            short_circuit_ok = (
                first is not None and first.get("ok") is True and not first.get("skipped")
                and second == {"ok": True, "skipped": True, "matches": 1, "size": first["size"]}
                and not uploads
                and spy_backup_db.call_count == 0
                and spy_gzip.call_count == 0
            )

        # clear_last 必须同步清除进程内指纹缓存 下次校验回退完整快照并重新上传
        cloud_backup.clear_last(acct["id"])
        uploads.clear()
        with mock.patch.object(storage, "backup_db", wraps=storage.backup_db) as spy_backup_db, \
                mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            after_clear = cloud_backup.backup_now(db_path=db_path)
            clear_ok = (
                after_clear is not None and after_clear.get("ok") is True and not after_clear.get("skipped")
                and len(uploads) == 1
                and spy_backup_db.call_count == 1
                and spy_gzip.call_count == 1
            )

        # 并发写入保护 快照期间库被写入新对局时不得写入旧指纹 下次调用必须检测到新对局并上传
        uploads.clear()
        orig_backup_db = storage.backup_db
        injected = {"done": False}

        def concurrent_writer_backup_db(source, target):
            orig_backup_db(source, target)
            if not injected["done"]:
                injected["done"] = True
                wconn = storage.connect(db_path)
                try:
                    _add_match(wconn, "2026-12-10 21:00:00", "玩家甲", damage=2200)
                finally:
                    wconn.close()

        # 修改文件时间戳触发指纹未命中从而进入快照阶段 并在快照期间并发写入一局
        st = os.stat(db_path)
        os.utime(db_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        with mock.patch.object(storage, "backup_db", side_effect=concurrent_writer_backup_db):
            during_write = cloud_backup.backup_now(db_path=db_path)
        after_write = cloud_backup.backup_now(db_path=db_path)
        concurrent_ok = (
            during_write.get("skipped") is True
            and after_write.get("ok") is True and not after_write.get("skipped")
            and after_write.get("matches") == 2
            and len(uploads) == 1
        )

    out["空闲指纹短路：无变更零 backup_db/gzip/上传，clear_last 与并发写入正确失效缓存"] = (
        short_circuit_ok and clear_ok and concurrent_ok
    )
    return out


def hash_before_compress_and_change_upload_checks(folder):
    """契约测试 2：指纹失效但内容未变时仅做快照哈希并跳过 gzip，extras/对局变更或 force=True 正常压缩上传"""
    out = {}
    _reset_settings()
    acct = {"id": "b" * 32, "email": "b@example.com", "nickname": "乙"}
    db_path = folder / "hash_first.db"
    conn = storage.connect(db_path)
    try:
        _add_match(conn, "2026-12-11 20:00:00", "玩家乙", damage=1800)
    finally:
        conn.close()
    account_store.sync_db_owner(db_path, acct["id"])
    app_settings.set_value(cloud_backup.DISPLAY_NAMES_KEY, {db_path.name: {"1": "旧展示名"}})

    uploads = []

    def fake_call(method, path, data=None, headers=None, **kwargs):
        uploads.append((method, path, data or b"", dict(headers or {})))
        return {"ok": True, "day": "2026-12-11"}

    with mock.patch.object(account, "state", return_value=acct), \
            mock.patch.object(account, "device_id", return_value="e" * 32), \
            mock.patch.object(account, "device_label", return_value="TestPC"), \
            mock.patch.object(account, "call", side_effect=fake_call), \
            mock.patch.object(game_detect, "game_running", return_value=False):
        first = cloud_backup.backup_now(db_path=db_path)
        uploads.clear()

        # 仅修改库文件 mtime 不改内容 应回退快照哈希比对并跳过 gzip 压缩
        st = os.stat(db_path)
        os.utime(db_path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
        with mock.patch.object(storage, "backup_db", wraps=storage.backup_db) as spy_backup_db, \
                mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            touched = cloud_backup.backup_now(db_path=db_path)
            hash_only_ok = (
                first is not None and first.get("ok") is True
                and touched == {"ok": True, "skipped": True, "matches": 1, "size": first["size"]}
                and not uploads
                and spy_backup_db.call_count == 1
                and spy_gzip.call_count == 0
            )

        # 指纹重建后再次无变更调用应恢复零 backup_db/gzip 短路
        with mock.patch.object(storage, "backup_db", wraps=storage.backup_db) as spy_backup_db, \
                mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            rehit = cloud_backup.backup_now(db_path=db_path)
            rehit_ok = (
                rehit.get("skipped") is True
                and spy_backup_db.call_count == 0
                and spy_gzip.call_count == 0
            )

        # 仅修改 extras（展示名）且不改库文件 空闲指纹自动失效并完成压缩上传
        app_settings.set_value(cloud_backup.DISPLAY_NAMES_KEY, {db_path.name: {"1": "新展示名"}})
        uploads.clear()
        with mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            extras_res = cloud_backup.backup_now(db_path=db_path)
            extras_ok = (
                extras_res.get("ok") is True and not extras_res.get("skipped")
                and len(uploads) == 1
                and spy_gzip.call_count == 1
                and uploads[0][2][:2] == b"\x1f\x8b"
            )

        # 写入新对局 空闲指纹失效并完成压缩上传
        wconn = storage.connect(db_path)
        try:
            _add_match(wconn, "2026-12-11 21:00:00", "玩家乙", damage=2600)
        finally:
            wconn.close()
        uploads.clear()
        with mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            match_res = cloud_backup.backup_now(db_path=db_path)
            match_ok = (
                match_res.get("ok") is True and not match_res.get("skipped")
                and match_res.get("matches") == 2
                and len(uploads) == 1
                and spy_gzip.call_count == 1
            )

        # 无变更但 force=True 必须绕过空闲指纹与哈希跳过 强制压缩上传
        uploads.clear()
        with mock.patch.object(storage, "backup_db", wraps=storage.backup_db) as spy_backup_db, \
                mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            force_res = cloud_backup.backup_now(force=True, db_path=db_path)
            force_ok = (
                force_res.get("ok") is True and not force_res.get("skipped")
                and force_res.get("matches") == 2
                and len(uploads) == 1
                and spy_backup_db.call_count == 1
                and spy_gzip.call_count == 1
            )

    out["先哈希后压缩与变更上传：仅 mtime 变动跳过 gzip，extras/新局/force=True 正常压缩上传"] = (
        hash_only_ok and rehit_ok and extras_ok and match_ok and force_ok
    )
    return out


def empty_db_guard_checks(folder):
    """契约测试 3：0 局空库自动备份静默跳过不压缩不上传不写状态，force=True 与新增对局放行，面板后端拒绝未确认空库"""
    out = {}
    _reset_settings()
    acct = {"id": "c" * 32, "email": "c@example.com", "nickname": "丙"}
    db_path = folder / "empty_guard.db"
    storage.connect(db_path).close()
    account_store.sync_db_owner(db_path, acct["id"])
    app_settings.set_value(cloud_backup.DISPLAY_NAMES_KEY, {db_path.name: {"1": "空库展示名"}})

    uploads = []

    def fake_call(method, path, data=None, headers=None, **kwargs):
        uploads.append((method, path, len(data or b""), dict(headers or {})))
        return {"ok": True, "day": "2026-12-12"}

    cache_key = (acct["id"], cloud_backup._stamp_key(db_path))
    with mock.patch.object(account, "state", return_value=acct), \
            mock.patch.object(account, "device_id", return_value="f" * 32), \
            mock.patch.object(account, "device_label", return_value="CafePC"), \
            mock.patch.object(account, "call", side_effect=fake_call), \
            mock.patch.object(game_detect, "game_running", return_value=False):
        with mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            auto_res = cloud_backup.backup_now(force=False, db_path=db_path)
            with cloud_backup._stamp_lock:
                has_stamp = cache_key in cloud_backup._idle_stamps
            auto_skip_ok = (
                auto_res == {"ok": True, "skipped": True, "reason": "empty", "matches": 0, "size": 0}
                and spy_gzip.call_count == 0
                and len(uploads) == 0
                and cloud_backup.last(acct["id"]) is None
                and not has_stamp
            )

        # force=True 保持放行能力 供手动二次确认后上传
        with mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            force_res = cloud_backup.backup_now(force=True, db_path=db_path)
            force_ok = (
                force_res is not None and force_res.get("ok") is True and not force_res.get("skipped")
                and force_res.get("matches") == 0
                and spy_gzip.call_count == 1
                and len(uploads) == 1
            )

        # 清理上次记录并新增 1 局后 自动备份立即恢复上传
        cloud_backup.clear_last(acct["id"])
        uploads.clear()
        conn = storage.connect(db_path)
        try:
            _add_match(conn, "2026-12-12 20:00:00", "玩家丙", damage=900)
        finally:
            conn.close()
        with mock.patch.object(gzip, "GzipFile", wraps=gzip.GzipFile) as spy_gzip:
            after_match = cloud_backup.backup_now(force=False, db_path=db_path)
            after_match_ok = (
                after_match is not None and after_match.get("ok") is True and not after_match.get("skipped")
                and after_match.get("matches") == 1
                and spy_gzip.call_count == 1
                and len(uploads) == 1
            )

    # 桌面面板后端兜底：0 局未携带 confirm_empty=1 时拒绝上传 携带后放行调用 backup_now(force=True)
    from flask import Flask
    import panel_account

    app = Flask(__name__)
    app.secret_key = "test-empty-backup"
    app.register_blueprint(panel_account.bp)
    with mock.patch.object(account, "state", return_value=acct), \
            mock.patch.object(panel_account, "match_total", return_value=0), \
            mock.patch.object(cloud_backup, "backup_now", return_value={"ok": True, "matches": 0, "size": 1024}) as spy_now:
        client = app.test_client()
        denied = client.post("/account/backup", data={})
        denied_body = denied.get_json() or {}
        denied_ok = (
            denied.status_code == 400
            and denied_body.get("ok") is False
            and "0" in (denied_body.get("text") or "")
            and spy_now.call_count == 0
        )
        allowed = client.post("/account/backup", data={"confirm_empty": "1"})
        allowed_body = allowed.get_json() or {}
        allowed_ok = (
            allowed.status_code == 200
            and allowed_body.get("ok") is True
            and spy_now.call_count == 1
            and spy_now.call_args.kwargs.get("force") is True
        )

    out["0 局空库防护：自动备份静默跳过不压缩不上传，force=True 与新局放行，面板后端拒收未确认空库"] = (
        auto_skip_ok and force_ok and after_match_ok and denied_ok and allowed_ok
    )
    return out


def empty_db_auto_backup_and_sync_replace_checks(folder):
    """契约测试 3b：未初始化空库自动备份跳过 0 局碎片（force=True 照常上传），sync_and_replace 先合并后上传并附带槽位替换头"""
    out = {}
    _reset_settings()
    acct = {"id": "c" * 32, "email": "c@example.com", "nickname": "丙"}
    empty_db = folder / "empty_netcafe.db"
    storage.connect(empty_db).close()
    account_store.sync_db_owner(empty_db, acct["id"])

    uploads = []

    def fake_call(method, path, data=None, headers=None, **kwargs):
        uploads.append((method, path, data or b"", dict(headers or {})))
        return {"ok": True, "day": "2026-12-12"}

    with mock.patch.object(account, "state", return_value=acct), \
            mock.patch.object(account, "device_id", return_value="1" * 32), \
            mock.patch.object(account, "device_label", return_value="NetCafePC"), \
            mock.patch.object(account, "call", side_effect=fake_call), \
            mock.patch.object(game_detect, "game_running", return_value=False):
        auto_empty = cloud_backup.backup_now(force=False, db_path=empty_db)
        auto_guard_ok = (
            auto_empty == {"ok": True, "skipped": True, "reason": "empty", "matches": 0, "size": 0}
            and not uploads
            and cloud_backup.last(acct["id"]) is None
        )
        manual_empty = cloud_backup.backup_now(force=True, db_path=empty_db)
        manual_ok = (
            manual_empty is not None and manual_empty.get("ok") is True and not manual_empty.get("skipped")
            and manual_empty.get("matches") == 0
            and len(uploads) == 1
        )

    out["未初始化空库自动备份跳过 0 局碎片，手动 force=True 照常上传"] = auto_guard_ok and manual_ok

    # 场景二：临时电脑已有新局，先合并主电脑云端备份，再上传完整库并附带 X-Evo-Replace-Device / X-Evo-Replace-Day
    _reset_settings()
    main_device = "a" * 32
    main_day = "2026-12-10"
    temp_device = "2" * 32
    main_db = folder / "main_pc.db"
    conn = storage.connect(main_db)
    try:
        _add_match(conn, "2026-12-10 19:00:00", "玩家丙", damage=1600)
        _add_match(conn, "2026-12-10 20:00:00", "玩家丙", damage=2100)
    finally:
        conn.close()
    main_archive, _ = cloud_backup.make_archive(main_db)

    temp_db = folder / "temp_pc.db"
    conn = storage.connect(temp_db)
    try:
        _add_match(conn, "2026-12-12 21:00:00", "玩家丙", damage=2800)
    finally:
        conn.close()
    account_store.sync_db_owner(temp_db, acct["id"])

    calls = []

    def fake_sync_call(method, path, data=None, headers=None, raw=False, **kwargs):
        calls.append((method, path, data, dict(headers or {})))
        if method == "GET" and path.startswith("/v1/backup?"):
            return main_archive
        if method == "PUT" and path == "/v1/backup":
            return {"ok": True, "day": "2026-12-12", "replaced": True}
        raise AssertionError(f"unexpected call: {method} {path}")

    sync_fn = getattr(cloud_backup, "sync_and_replace", None)
    sync_ok = False
    if callable(sync_fn):
        with mock.patch.object(account, "state", return_value=acct), \
                mock.patch.object(account, "device_id", return_value=temp_device), \
                mock.patch.object(account, "device_label", return_value="NetCafePC"), \
                mock.patch.object(account, "call", side_effect=fake_sync_call), \
                mock.patch.object(game_detect, "game_running", return_value=False):
            done = sync_fn(main_device, main_day, db_path=temp_db)
        put_calls = [c for c in calls if c[0] == "PUT" and c[1] == "/v1/backup"]
        get_calls = [c for c in calls if c[0] == "GET" and c[1].startswith("/v1/backup?")]
        conn = storage.connect(temp_db)
        try:
            total_after = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        finally:
            conn.close()
        sync_ok = (
            len(get_calls) == 1
            and len(put_calls) == 1
            and calls.index(get_calls[0]) < calls.index(put_calls[0])
            and done.get("ok") is True
            and done.get("matches") == 3
            and total_after == 3
            and done.get("saved") is not None and Path(done["saved"]).exists()
            and put_calls[0][3].get("X-Evo-Device") == temp_device
            and put_calls[0][3].get("X-Evo-Replace-Device") == main_device
            and put_calls[0][3].get("X-Evo-Replace-Day") == main_day
            and put_calls[0][3].get("X-Evo-Matches") == "3"
        )
    out["sync_and_replace：先合并云端旧备份并生成 .bak-merge 保护副本，再上传完整库并附带槽位替换头"] = sync_ok
    return out


def delete_and_cleanup_contract_checks(folder):
    """契约测试 4：单份删除与一键清理调用正确接口、未登录报 signed_out、删除当前设备最新备份后自动失效本地指纹缓存"""
    out = {}
    _reset_settings()
    acct = {"id": "c" * 32, "email": "c@example.com", "nickname": "丙"}
    dev_a = "1" * 32
    dev_b = "2" * 32
    db_path = folder / "delete_cache.db"
    conn = storage.connect(db_path)
    try:
        _add_match(conn, "2026-12-12 20:00:00", "玩家丙", damage=2000)
    finally:
        conn.close()
    account_store.sync_db_owner(db_path, acct["id"])

    # 未登录调用 delete_backup 与 cleanup_backups 必须统一抛出 signed_out
    signed_out_ok = True
    with mock.patch.object(account, "state", return_value=None):
        for fn in (lambda: cloud_backup.delete_backup(dev_a, "2026-12-12"), cloud_backup.cleanup_backups):
            try:
                fn()
                signed_out_ok = False
            except account.AccountError as e:
                if e.code != "signed_out":
                    signed_out_ok = False

    calls = []

    def fake_call(method, path, data=None, headers=None, **kwargs):
        calls.append((method, path, kwargs.get("account_id")))
        if method == "PUT" and path == "/v1/backup":
            return {"ok": True, "day": "2026-12-12"}
        if method == "DELETE" and path.startswith("/v1/backup?"):
            return {"ok": True, "device": dev_a, "day": "2026-12-12", "freed_bytes": 4096}
        if method == "POST" and path == "/v1/backups/cleanup":
            return {
                "ok": True, "deleted": 2, "kept": 1, "freed_bytes": 8192,
                "kept_backup": {"device": dev_b, "day": "2026-12-13"},
            }
        raise AssertionError(f"unexpected call: {method} {path}")

    with mock.patch.object(account, "state", return_value=acct), \
            mock.patch.object(account, "device_id", return_value=dev_a), \
            mock.patch.object(account, "device_label", return_value="TestPC"), \
            mock.patch.object(account, "call", side_effect=fake_call), \
            mock.patch.object(game_detect, "game_running", return_value=False):
        first = cloud_backup.backup_now(db_path=db_path)
        calls.clear()

        # 删除当前设备最新备份：请求参数正确，本地 last 与空闲指纹缓存自动失效，后续 backup_now 重新完整上传
        del_res = cloud_backup.delete_backup(dev_a, "2026-12-12")
        del_call_ok = (
            del_res.get("ok") is True and del_res.get("freed_bytes") == 4096
            and calls == [("DELETE", f"/v1/backup?device={dev_a}&day=2026-12-12", acct["id"])]
            and cloud_backup.last(acct["id"]) is None
        )
        calls.clear()
        with mock.patch.object(storage, "backup_db", wraps=storage.backup_db) as spy_backup_db:
            reupload = cloud_backup.backup_now(db_path=db_path)
            reupload_ok = (
                first is not None and reupload is not None
                and reupload.get("ok") is True and not reupload.get("skipped")
                and spy_backup_db.call_count == 1
                and len(calls) == 1 and calls[0][0] == "PUT"
            )

        # confirm_last=True 透传 confirm_last=1
        calls.clear()
        cloud_backup.delete_backup(dev_b, "2026-12-10", confirm_last=True)
        confirm_ok = calls == [("DELETE", f"/v1/backup?device={dev_b}&day=2026-12-10&confirm_last=1", acct["id"])]
        # 删除非当前设备备份不应误清当前设备的本地 last 缓存
        other_dev_kept_cache = cloud_backup.last(acct["id"]) is not None

        # 一键清理后保留项不是当前设备最近记录：自动清理本地缓存，后续 backup_now 重新上传
        calls.clear()
        clean_res = cloud_backup.cleanup_backups()
        clean_ok = (
            clean_res.get("ok") is True and clean_res.get("deleted") == 2
            and calls == [("POST", "/v1/backups/cleanup", acct["id"])]
            and cloud_backup.last(acct["id"]) is None
        )
        calls.clear()
        after_clean = cloud_backup.backup_now(db_path=db_path)
        after_clean_ok = after_clean is not None and after_clean.get("ok") is True and not after_clean.get("skipped")

    errors_ok = "last_backup" in account.ERRORS and "forbidden" in account.ERRORS
    out["单份删除与一键清理：接口契约、未登录校验、错误映射及本地空闲指纹缓存自动失效"] = (
        signed_out_ok and del_call_ok and reupload_ok and confirm_ok
        and other_dev_kept_cache and clean_ok and after_clean_ok and errors_ok
    )
    return out


def main():
    print("云备份空闲指纹短路、先哈希后压缩与空库防护契约测试")
    with tempfile.TemporaryDirectory(prefix="evo-test-cloud-backup-") as tmp:
        folder = Path(tmp)
        checks = {
            **idle_fingerprint_short_circuit_checks(folder),
            **hash_before_compress_and_change_upload_checks(folder),
            **empty_db_guard_checks(folder),
            **empty_db_auto_backup_and_sync_replace_checks(folder),
            **delete_and_cleanup_contract_checks(folder),
        }
    _reset_settings()
    return report(checks)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
