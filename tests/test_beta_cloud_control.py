"""内测云控 内存修复 签名热更 微裁片白名单与日志诊断全链路验收测试"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = REPO_ROOT / "code"
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (CODE_DIR, TOOLS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import beta_gate_config
import beta_ota
import beta_pass
import beta_telemetry
import beta_telemetry_contract as btc
import beta_trial
import crnn_diagnostics
import crnn_runtime
import evo_usage
import ocr
import process_info
import send_logs
import sign_beta_pass
from replay_vision import atlas as atlas_mod

BETA_OPS_CLI = Path(r"Q:\EVO-CRNN\work\tools\beta_ops_cli.py")
SETTINGS_HTML = REPO_ROOT / "panel" / "templates" / "settings.html"


class _FakeResponse:
    """模拟最小 HTTPS 响应上下文"""

    def __init__(self, body: bytes, status: int = 200):
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _load_beta_ops_cli():
    """动态加载外部运维脚本用于端到端验收"""
    spec = importlib.util.spec_from_file_location("beta_ops_cli_ext", BETA_OPS_CLI)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_valid_telemetry_payload(tester_id: str = "a0b1c2d3e4f50617") -> dict:
    """构造可通过契约校验的最小遥测记录"""
    now_iso = "2027-01-02T04:00:00Z"
    return beta_telemetry.build_telemetry_payload(
        tester_id=tester_id,
        pass_issued_at=now_iso,
        config_rev=1,
        phase="trial_3v3",
        arm="crnn_primary_audit",
        trial_idx=1,
        mode="primary_audit",
        backend="cv2",
        match_dur_s=620.0,
        game_mode="ranked",
        ended_at=now_iso,
        client_ts=now_iso,
        env={"res": "1920x1080", "aspect": "16:9", "bars": "none", "colorblind": "off", "minimap_rotate": False},
        mem={
            "total_avg_mb": 210.5,
            "total_peak_mb": 240.0,
            "parts_avg_mb": {"tray": 45.0, "window": 90.0, "record": 65.0, "obs": 10.5},
            "parts_peak_mb": {"tray": 50.0, "window": 100.0, "record": 78.0, "obs": 12.0},
        },
        crnn={
            "attempted": 10,
            "accepted": 9,
            "gate_skipped": 1,
            "low_conf": 0,
            "algebra_fail": 0,
            "ocr_fallback": 1,
            "ocr_calls_total": 2,
        },
        replay={"map_id": "olympus", "mate_detector": "dart160_v2", "hue_fallback": False},
    )


class TestGate1MemoryBleedFix(unittest.TestCase):
    """门禁一 内存泄压与共享单例验证"""

    def tearDown(self):
        atlas_mod.clear_atlas_pyramid_cache()
        crnn_runtime.reset_shared_crnn_inferencer(reset_count=True)
        crnn_runtime.set_preferred_crnn_backend(None)

    def test_atlas_pyramid_single_slot_and_clear(self):
        """校验地图金字塔单槽缓存 无缓存模式与主动清理"""
        atlas_mod.clear_atlas_pyramid_cache()
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "m1.png"
            p2 = Path(tmp) / "m2.png"
            p3 = Path(tmp) / "m3.png"
            img = np.full((64, 64, 3), 100, dtype=np.uint8)
            for p in (p1, p2, p3):
                ok, buf = cv2.imencode(".png", img)
                self.assertTrue(ok)
                p.write_bytes(buf.tobytes())

            atlas_mod.MapAtlasPyramid.from_image(p1, use_cache=False)
            self.assertEqual(len(atlas_mod._ATLAS_PYR_CACHE), 0)

            atlas_mod.MapAtlasPyramid.from_image(p1, use_cache=True)
            self.assertEqual(len(atlas_mod._ATLAS_PYR_CACHE), 1)

            atlas_mod.MapAtlasPyramid.from_image(p2, use_cache=True)
            self.assertEqual(len(atlas_mod._ATLAS_PYR_CACHE), 1)

            atlas_mod.MapAtlasPyramid.from_image(p3, use_cache=True)
            self.assertEqual(len(atlas_mod._ATLAS_PYR_CACHE), 1)

            cleared = atlas_mod.clear_atlas_pyramid_cache()
            self.assertEqual(cleared, 1)
            self.assertEqual(len(atlas_mod._ATLAS_PYR_CACHE), 0)

    def test_crnn_inferencer_auto_defaults_cv2_and_shared_singleton_thread_safe(self):
        """校验默认后端选中开放视觉库且并发初始化至多加载一次"""
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "fake.onnx"
            model_path.write_bytes(b"fake-onnx-bytes")
            meta_path = Path(tmp) / "fake.onnx.meta.json"
            meta_path.write_text(json.dumps({"input_width": 64, "input_height": 32}), encoding="utf-8")

            crnn_runtime.reset_shared_crnn_inferencer(reset_count=True)
            with mock.patch.object(cv2.dnn, "readNetFromONNX", return_value=SimpleNamespace()):
                inf = crnn_runtime.CrnnInferencer(model_path, backend="auto", threads=1)
                self.assertEqual(inf.backend, "cv2")
                self.assertEqual(crnn_runtime.get_crnn_load_count(), 1)

            crnn_runtime.reset_shared_crnn_inferencer(reset_count=True)
            barrier = threading.Barrier(6)
            results: list[object] = []
            res_lock = threading.Lock()

            def _slow_load(*_args, **_kwargs):
                crnn_runtime._bump_crnn_load_count()
                return SimpleNamespace(backend="cv2")

            def _worker():
                barrier.wait()
                inst = crnn_runtime.get_shared_crnn_inferencer(model_dir=tmp)
                with res_lock:
                    results.append(inst)

            with mock.patch.object(crnn_runtime, "load_hot_inferencer", side_effect=_slow_load):
                threads = [threading.Thread(target=_worker) for _ in range(6)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5)

            self.assertEqual(len(results), 6)
            self.assertEqual(crnn_runtime.get_crnn_load_count(), 1)
            self.assertTrue(all(r is results[0] for r in results))

    def test_lazy_engine_unload_and_caller_scope_tracking(self):
        """校验懒加载引擎强制卸载与分来源调用计数"""
        fake_raw = mock.MagicMock(return_value="ok")
        with mock.patch.object(ocr, "create_engine", return_value=fake_raw):
            eng = ocr.LazyEngine(idle_seconds=999)
            with ocr.caller_scope("summary"):
                eng(np.zeros((16, 16, 3), dtype=np.uint8))
                eng(np.zeros((16, 16, 3), dtype=np.uint8))
            with ocr.caller_scope("lobby_audit"):
                eng(np.zeros((16, 16, 3), dtype=np.uint8))
            self.assertTrue(eng.loaded)
            self.assertEqual(eng.calls_by_caller, {"summary": 2, "lobby_audit": 1})
            self.assertTrue(eng.unload())
            self.assertFalse(eng.loaded)
            self.assertFalse(eng.unload())

    def test_match_meter_four_role_parts_avg_and_peak(self):
        """校验对局占用计量器输出四角色平均与峰值内存"""
        t_now = [0.0]
        embedded_obs = Path(r"C:\Evo\obs\bin\64bit\obs64.exe")
        procs_step = [
            {
                100: process_info.Proc(100, 1, "evo.exe", 1.0, 1.0, 40.0),
                101: process_info.Proc(101, 100, "msedgewebview2.exe", 2.0, 1.0, 100.0),
                102: process_info.Proc(102, 100, "evo.exe", 3.0, 1.0, 60.0),
                103: process_info.Proc(103, 102, "obs64.exe", 4.0, 1.0, 200.0),
            },
            {
                100: process_info.Proc(100, 1, "evo.exe", 1.0, 2.0, 60.0),
                101: process_info.Proc(101, 100, "msedgewebview2.exe", 2.0, 2.0, 140.0),
                102: process_info.Proc(102, 100, "evo.exe", 3.0, 2.0, 80.0),
                103: process_info.Proc(103, 102, "obs64.exe", 4.0, 2.0, 240.0),
            },
        ]
        idx = [0]
        evo_usage.mark(101, "window", created=2.0)
        evo_usage.mark(102, "record", created=3.0)
        with tempfile.TemporaryDirectory() as tmp:
            meter = evo_usage.MatchMeter(
                root=100,
                path=Path(tmp) / "usage.json",
                clock=lambda: t_now[0],
                snap=lambda: procs_step[idx[0]],
                sys_times=lambda: (10.0, 100.0),
                cpus=8,
                exe_path=lambda _pid: str(embedded_obs),
                obs_exes=[embedded_obs],
            )
            meter.tick(True, 0)
            t_now[0] = 70.0
            idx[0] = 1
            meter.tick(False, 1, match_id=42)
            self.assertIsNotNone(meter.last_committed)
            avg = meter.last_committed["parts_avg_mb"]
            peak = meter.last_committed["parts_peak_mb"]
            self.assertEqual(set(avg.keys()), {"tray", "window", "record", "obs"})
            self.assertEqual(set(peak.keys()), {"tray", "window", "record", "obs"})
            self.assertEqual(avg, {"tray": 50.0, "window": 120.0, "record": 70.0, "obs": 220.0})
            self.assertEqual(peak, {"tray": 60.0, "window": 140.0, "record": 80.0, "obs": 240.0})


class TestGate2PhysicalIsolation(unittest.TestCase):
    """门禁二 开关与域名物理隔离验证"""

    def test_gate_disabled_zero_network_disk_and_tester_id(self):
        """校验正式版关闭门禁时零请求 零落盘 零测试者标识"""
        with tempfile.TemporaryDirectory() as tmp:
            queue_path = Path(tmp) / "queue.jsonl"
            ota_dir = Path(tmp) / "ota"
            opener = mock.MagicMock()
            payload = _make_valid_telemetry_payload()
            fake_dec = beta_pass.GateDecision(
                allowed=True, status="allowed", message="", download_url="https://evotracker.cn", tester_id="0123456789abcdef"
            )
            old_dec = beta_pass.get_active_decision()
            beta_pass.set_active_decision(fake_dec)
            try:
                with (
                    mock.patch.object(beta_gate_config, "BETA_GATE_ENABLED", False),
                    mock.patch.dict(os.environ, {beta_pass.ENV_BETA_TESTER_ID: "0123456789abcdef"}, clear=False),
                ):
                    ok_ci, man = beta_ota.post_checkin(
                        {
                            "version": "0.9.0b3",
                            "pass_issued_at": "2027-01-02T04:00:00Z",
                            "tester_id": "0123456789abcdef",
                            "config_rev": 0,
                            "state": "lobby_idle",
                            "trial_done": 0,
                            "active_arm": "crnn_primary_audit",
                            "backend": "cv2",
                            "crnn_model": "bundled",
                            "dart160_model": "bundled",
                        },
                        checkin_url=btc.DEFAULT_CHECKIN_URL,
                        opener=opener,
                    )
                    self.assertFalse(ok_ci)
                    self.assertIsNone(man)

                    self.assertFalse(
                        beta_telemetry.send_telemetry(payload, queue_path=queue_path, opener=opener)
                    )
                    self.assertFalse(queue_path.exists())
                    self.assertEqual(beta_telemetry.flush_telemetry_queue(queue_path=queue_path, opener=opener), 0)

                    updated = beta_ota.sync_signed_weights(
                        {
                            "crnn": {
                                "url": "https://evo-beta.akare.space/beta/0.9.0b3/weights/crnn.onnx",
                                "meta_url": "https://evo-beta.akare.space/beta/0.9.0b3/weights/crnn.onnx.meta.json",
                                "sha256": "a" * 64,
                                "meta_sha256": "b" * 64,
                                "max_bytes": 10000,
                            }
                        },
                        ota_dir=ota_dir,
                        opener=opener,
                    )
                    self.assertEqual(updated, {})
                    self.assertFalse(ota_dir.exists())
                    self.assertEqual(opener.call_count, 0)
                    self.assertEqual(beta_pass.active_tester_id(), "")
                    info = send_logs.collect_info()
                    self.assertNotIn("tester_id", info["Evo"])
            finally:
                beta_pass.set_active_decision(old_dec)

    def test_gate_enabled_rejects_bad_urls_across_all_clients(self):
        """校验非授信协议 第三方域名和路径穿越在全部入口被拒"""
        bad_urls = [
            "http://evo-beta.akare.space/beta/0.9.0b3/telemetry",
            "https://evil.example/beta/0.9.0b3/telemetry",
            "https://stats.evotracker.cn/beta/0.9.0b3/telemetry",
            "https://evo-beta.akare.space/beta/0.9.0b3/../evil",
            "https://evo-beta.akare.space/beta/0.9.0b3/%2e%2e/evil",
        ]
        payload = _make_valid_telemetry_payload()
        opener = mock.MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            qpath = Path(tmp) / "q.jsonl"
            with mock.patch.object(beta_gate_config, "BETA_GATE_ENABLED", True):
                for url in bad_urls:
                    self.assertFalse(beta_trial.is_allowed_beta_url(url), url)
                    self.assertFalse(btc.is_allowed_beta_url(url), url)
                    ok_ci, _ = beta_ota.post_checkin(
                        {
                            "version": "0.9.0b3",
                            "pass_issued_at": "2027-01-02T04:00:00Z",
                            "tester_id": "0123456789abcdef",
                            "config_rev": 0,
                            "state": "lobby_idle",
                            "trial_done": 0,
                            "active_arm": "crnn_primary_audit",
                            "backend": "cv2",
                            "crnn_model": "bundled",
                            "dart160_model": "bundled",
                        },
                        checkin_url=url,
                        opener=opener,
                    )
                    self.assertFalse(ok_ci, url)
                    self.assertFalse(
                        beta_telemetry.send_telemetry(payload, telemetry_url=url, queue_path=qpath, opener=opener),
                        url,
                    )
                    updated = beta_ota.sync_signed_weights(
                        {
                            "crnn": {
                                "url": url,
                                "meta_url": url,
                                "sha256": "a" * 64,
                                "meta_sha256": "b" * 64,
                                "max_bytes": 10000,
                            }
                        },
                        ota_dir=Path(tmp) / "ota",
                        opener=opener,
                    )
                    self.assertEqual(updated, {}, url)
                self.assertEqual(opener.call_count, 0)


class TestGate3TrialStateMachineAndAudit(unittest.TestCase):
    """门禁三 交叉试验状态机与单帧暗审验证"""

    def test_crossover_persistence_filtering_ongoing_and_priorities(self):
        """校验奇偶交叉 重启持久化 无效局过滤 自动转常驻与覆盖优先级"""
        policy = {
            "config_rev": 5,
            "defaults": {
                "trial_enabled": True,
                "crnn_matches": 3,
                "ocr_matches": 3,
                "crnn_mode": "primary_audit",
                "ocr_mode": "shadow",
                "after_trial_mode": "primary_audit",
            },
            "tester_overrides": {
                "0000000000000002": {"mode": "off"},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            state_even = Path(tmp) / "even.json"
            state_odd = Path(tmp) / "odd.json"

            even_mgr = beta_trial.BetaTrialManager("0000000000000000", state_path=state_even)
            odd_mgr = beta_trial.BetaTrialManager("0000000000000001", state_path=state_odd)
            self.assertEqual(even_mgr.crossover_order(), "crnn_first")
            self.assertEqual(odd_mgr.crossover_order(), "ocr_first")
            self.assertEqual(even_mgr.resolve_policy(policy, env={}).mode, "primary_audit")
            self.assertEqual(odd_mgr.resolve_policy(policy, env={}).mode, "shadow")

            # 靶场与不足六十秒对局不推进试验计数
            even_mgr.record_match_result(duration_s=300.0, arm="crnn_primary_audit", is_firing_range=True)
            even_mgr.record_match_result(duration_s=45.0, arm="crnn_primary_audit", is_firing_range=False)
            self.assertEqual(even_mgr.state["trial_done"], 0)

            for _ in range(3):
                p = even_mgr.resolve_policy(policy, env={})
                even_mgr.record_match_result(duration_s=300.0, arm=p.arm)
            self.assertEqual(even_mgr.state["trial_done"], 3)

            # 重启后恢复进度 并自动切换到第二臂
            reloaded = beta_trial.BetaTrialManager("0000000000000000", state_path=state_even)
            self.assertEqual(reloaded.state["trial_done"], 3)
            self.assertEqual(reloaded.resolve_policy(policy, env={}).mode, "shadow")

            for _ in range(3):
                p = reloaded.resolve_policy(policy, env={})
                reloaded.record_match_result(duration_s=300.0, arm=p.arm)
            self.assertEqual(reloaded.state["trial_done"], 6)

            seventh = reloaded.resolve_policy(policy, env={})
            self.assertEqual(seventh.phase, "ongoing")
            self.assertIsNone(seventh.trial_idx)

            # 单人覆写与环境变量优先级高于试验策略
            ov_mgr = beta_trial.BetaTrialManager("0000000000000002", state_path=Path(tmp) / "ov.json")
            self.assertEqual(ov_mgr.resolve_policy(policy, env={}).mode, "off")
            self.assertEqual(ov_mgr.resolve_policy(policy, env={}).mode_source, "override")
            self.assertEqual(
                ov_mgr.resolve_policy(policy, env={beta_trial.ENV_MAIN_CRNN: "shadow"}).mode, "shadow"
            )
            self.assertEqual(
                ov_mgr.resolve_policy(policy, env={beta_trial.ENV_MAIN_CRNN: "shadow"}).mode_source, "env"
            )

    def test_primary_audit_runner_requeue_cancel_and_idle_unload(self):
        """校验秒排取消丢帧与大厅空闲暗审后立即卸载引擎"""
        t_now = [0.0]
        runner = beta_telemetry.PrimaryAuditRunner(idle_seconds=10.0, clock=lambda: t_now[0])
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        engine = SimpleNamespace(unload=mock.MagicMock(return_value=True))

        # 入局秒排时立即取消并丢帧
        runner.stage(frame, cfg={}, crnn_results={"damage": {"value": 100}}, match_seq=1)
        self.assertTrue(runner.has_staged)
        res_cancel = runner.maybe_run(in_match_active=True, engine=engine)
        self.assertIsNone(res_cancel)
        self.assertFalse(runner.has_staged)
        engine.unload.assert_not_called()

        # 空闲未满十秒不执行 满十秒后执行一次并立即卸载
        audit_fn = mock.MagicMock(return_value={"audit_agree": 1, "audit_total": 1})
        runner.stage(frame, cfg={}, crnn_results={"damage": {"value": 100}}, match_seq=2)
        t_now[0] = 5.0
        self.assertIsNone(runner.maybe_run(in_match_active=False, engine=engine, audit_fn=audit_fn))
        self.assertTrue(runner.has_staged)

        t_now[0] = 10.5
        res_ok = runner.maybe_run(in_match_active=False, engine=engine, audit_fn=audit_fn)
        self.assertEqual(res_ok, {"audit_agree": 1, "audit_total": 1})
        self.assertFalse(runner.has_staged)
        audit_fn.assert_called_once()
        engine.unload.assert_called_once()


class TestGate4SignedOtaAndSignTool(unittest.TestCase):
    """门禁四 签名权重热更安全与签发工具验证"""

    def test_sync_signed_weights_security_rollback_install_and_skip(self):
        """校验非法地址 超限 篡改哈希 损坏干跑回滚 原子安装与同哈希跳过"""
        onnx_bytes = b"valid-onnx-dummy-payload"
        meta_bytes = json.dumps({"release_version": "v2.1.0", "input_mode": "1ch_bg_dist_zpad"}).encode("utf-8")
        onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
        meta_sha = hashlib.sha256(meta_bytes).hexdigest()
        base = "https://evo-beta.akare.space/beta/0.9.0b3/weights/"
        url = base + "crnn_v2.onnx"
        meta_url = base + "crnn_v2.onnx.meta.json"

        def _make_opener(mapping: dict[str, bytes]):
            def _open(req, timeout=0):
                del timeout
                return _FakeResponse(mapping[req.full_url])

            return _open

        with tempfile.TemporaryDirectory() as tmp:
            ota_dir = Path(tmp) / "ota"
            with mock.patch.object(beta_gate_config, "BETA_GATE_ENABLED", True):
                # 非白名单地址拒绝
                bad_pol = {"crnn": {"url": "https://evil.example/crnn.onnx", "meta_url": meta_url, "sha256": onnx_sha, "meta_sha256": meta_sha}}
                self.assertEqual(beta_ota.sync_signed_weights(bad_pol, ota_dir=ota_dir, opener=_make_opener({url: onnx_bytes, meta_url: meta_bytes})), {})

                # 超出大小上限拒绝
                big_pol = {"crnn": {"url": url, "meta_url": meta_url, "sha256": onnx_sha, "meta_sha256": meta_sha, "max_bytes": 5}}
                self.assertEqual(beta_ota.sync_signed_weights(big_pol, ota_dir=ota_dir, opener=_make_opener({url: onnx_bytes, meta_url: meta_bytes})), {})

                # 篡改权重哈希或元数据哈希拒绝且无残留临时文件
                tamper_pol = {"crnn": {"url": url, "meta_url": meta_url, "sha256": "0" * 64, "meta_sha256": meta_sha, "max_bytes": 4096}}
                self.assertEqual(beta_ota.sync_signed_weights(tamper_pol, ota_dir=ota_dir, opener=_make_opener({url: onnx_bytes, meta_url: meta_bytes})), {})
                self.assertEqual(list(ota_dir.glob("*.tmp")) if ota_dir.exists() else [], [])

                tamper_meta_pol = {"crnn": {"url": url, "meta_url": meta_url, "sha256": onnx_sha, "meta_sha256": "1" * 64, "max_bytes": 4096}}
                self.assertEqual(beta_ota.sync_signed_weights(tamper_meta_pol, ota_dir=ota_dir, opener=_make_opener({url: onnx_bytes, meta_url: meta_bytes})), {})

                # 干跑失败时回滚不安装并清理临时文件
                corrupt_bytes = b"corrupt-onnx-not-a-model"
                corrupt_pol = {
                    "crnn": {
                        "url": url,
                        "meta_url": meta_url,
                        "sha256": hashlib.sha256(corrupt_bytes).hexdigest(),
                        "meta_sha256": meta_sha,
                        "max_bytes": 4096,
                    }
                }
                self.assertEqual(
                    beta_ota.sync_signed_weights(
                        corrupt_pol, ota_dir=ota_dir, opener=_make_opener({url: corrupt_bytes, meta_url: meta_bytes})
                    ),
                    {},
                )
                self.assertIsNone(beta_ota.active_weight_path("crnn", ota_dir=ota_dir))
                self.assertEqual(list(ota_dir.glob("*.tmp")), [])

                # 合法权重原子安装后可被读取 同哈希二次同步跳过下载
                good_pol = {"crnn": {"url": url, "meta_url": meta_url, "sha256": onnx_sha, "meta_sha256": meta_sha, "max_bytes": 4096}}
                installed = beta_ota.sync_signed_weights(
                    good_pol,
                    ota_dir=ota_dir,
                    opener=_make_opener({url: onnx_bytes, meta_url: meta_bytes}),
                    dry_run_fn=lambda *_args: True,
                )
                self.assertIn("crnn", installed)
                self.assertEqual(beta_ota.active_weight_path("crnn", ota_dir=ota_dir), installed["crnn"])

                spy_opener = mock.MagicMock()
                skipped = beta_ota.sync_signed_weights(
                    good_pol,
                    ota_dir=ota_dir,
                    opener=spy_opener,
                    dry_run_fn=lambda *_args: True,
                )
                self.assertEqual(skipped, {})
                self.assertEqual(spy_opener.call_count, 0)

    def test_sign_beta_pass_cli_policy_override_weight_and_token_resolution(self):
        """校验签发脚本策略参数 覆写自动哈希 权重条目与令牌来源检查"""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            key_path = tdir / "ed25519.pem"
            info = sign_beta_pass.generate_keypair_files(key_path, allow_repo_path=True)
            emails_path = tdir / "emails.txt"
            emails_path.write_text("alice@example.com\nbob@example.com\n", encoding="utf-8")
            policy_path = tdir / "policy.json"
            policy_path.write_text(json.dumps({"defaults": {"backend": "cv2"}}), encoding="utf-8")
            weight_path = tdir / "evo_crnn_v2.onnx"
            weight_path.write_bytes(b"mock-onnx-weights")
            weight_meta_path = tdir / "evo_crnn_v2.onnx.meta.json"
            weight_meta_path.write_text(json.dumps({"release_version": "v2.0.1"}), encoding="utf-8")
            out_path = tdir / "manifest.json"

            rc = sign_beta_pass.main(
                [
                    "sign",
                    "--key",
                    str(key_path),
                    "--emails",
                    str(emails_path),
                    "--issuer",
                    "QA",
                    "--policy",
                    str(policy_path),
                    "--set-rev",
                    "9",
                    "--override",
                    "0123456789abcdef=shadow",
                    "--override",
                    "alice@example.com=off",
                    "--weight",
                    f"crnn={weight_path}",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            ok, _msg = sign_beta_pass.verify_manifest_file(out_path, info["public_key_b64"])
            self.assertTrue(ok)
            manifest = json.loads(out_path.read_text(encoding="utf-8"))
            pol = manifest["payload"]["policy"]
            self.assertEqual(pol["config_rev"], 9)
            self.assertEqual(pol["tester_overrides"]["0123456789abcdef"]["mode"], "shadow")
            alice_tid = sign_beta_pass._hash_email(sign_beta_pass.DEFAULT_SALT, "alice@example.com")[:16]
            self.assertEqual(pol["tester_overrides"][alice_tid]["mode"], "off")
            self.assertIn("crnn", pol["weights"])

            # 令牌解析 环境变量优先 会话文件校验来源与过期时间
            session_file = tdir / "session.json"
            future = (datetime.now(timezone.utc) + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
            past = (datetime.now(timezone.utc) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
            session_file.write_text(
                json.dumps(
                    {
                        "origin": "https://evo-beta.akare.space",
                        "access_token": "sess-tok-valid",
                        "expires_at": future,
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {sign_beta_pass.ENV_ADMIN_TOKEN: "env-tok"}, clear=False):
                self.assertEqual(
                    sign_beta_pass.resolve_push_token(session_file=str(session_file), target_url=sign_beta_pass.DEFAULT_PUSH_URL),
                    "env-tok",
                )
            with mock.patch.dict(os.environ, {sign_beta_pass.ENV_ADMIN_TOKEN: ""}, clear=False):
                self.assertEqual(
                    sign_beta_pass.resolve_push_token(session_file=str(session_file), target_url=sign_beta_pass.DEFAULT_PUSH_URL),
                    "sess-tok-valid",
                )
                self.assertIsNone(
                    sign_beta_pass.resolve_push_token(session_file=str(session_file), target_url="https://other.example/manifest")
                )
                session_file.write_text(
                    json.dumps(
                        {
                            "origin": "https://evo-beta.akare.space",
                            "access_token": "sess-tok-expired",
                            "expires_at": past,
                        }
                    ),
                    encoding="utf-8",
                )
                self.assertIsNone(
                    sign_beta_pass.resolve_push_token(session_file=str(session_file), target_url=sign_beta_pass.DEFAULT_PUSH_URL)
                )
                # 兼容 Unix 秒级整数与纯数字字符串过期时间戳
                now_ts = int(datetime.now(timezone.utc).timestamp())
                for exp_val, expect_tok in (
                    (now_ts + 3600, "sess-tok-unix"),
                    (str(now_ts + 3600), "sess-tok-unix"),
                    (now_ts - 60, None),
                    (str(now_ts - 60), None),
                    (0, None),
                ):
                    session_file.write_text(
                        json.dumps(
                            {
                                "origin": "https://evo-beta.akare.space",
                                "access_token": "sess-tok-unix",
                                "expires_at": exp_val,
                            }
                        ),
                        encoding="utf-8",
                    )
                    self.assertEqual(
                        sign_beta_pass.resolve_push_token(
                            session_file=str(session_file), target_url=sign_beta_pass.DEFAULT_PUSH_URL
                        ),
                        expect_tok,
                    )

            # 推送请求附带官方客户端标识并复用多地址故障转移打开器
            import beta_http

            seen_req = []

            class _PushResp:
                status = 200

                def read(self):
                    return b'{"ok":true}'

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

            def _fake_open(req, timeout=0):
                seen_req.append((req, timeout))
                return _PushResp()

            with mock.patch.object(beta_http, "urlopen", side_effect=_fake_open):
                res = sign_beta_pass.push_signed_manifest({"payload": {}, "signature": "sig"}, token="tok-123")
            self.assertEqual(res, {"ok": True})
            self.assertEqual(len(seen_req), 1)
            self.assertEqual(seen_req[0][0].get_header("User-agent"), f"Evo/{sign_beta_pass.DEFAULT_VERSION}")


class TestGate5AbCropsWhitelistAndDisclosure(unittest.TestCase):
    """门禁五 微裁片白名单 环形容量与页面披露验证"""

    def test_whitelist_refusal_fifo_limits_and_settings_disclosure(self):
        """校验非白名单字段物理拒绝 数量与字节上限及设置页披露文本"""
        forbidden_fields = ("nickname", "player_name", "player_id", "rank", "mode_banner", "full_screen")
        crop = np.full((16, 48, 3), 120, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            crops_dir = log_dir / "ab_crops"
            crops_dir.mkdir(parents=True, exist_ok=True)
            for field in forbidden_fields:
                self.assertIsNone(crnn_diagnostics.save_ab_crop(field, crop, match_seq=1, crops_dir=crops_dir))
                (crops_dir / f"{field}_m1_99.png").write_bytes(b"\x89PNG\r\n\x1a\n1234")

            self.assertEqual(send_logs.ab_crop_files(log_dir=log_dir), [])

            # 写入超过一百五十张小图 验证环形清理守住数量上限
            for i in range(160):
                fname = crnn_diagnostics.save_ab_crop("damage", crop, match_seq=1, crops_dir=crops_dir)
                self.assertIsNotNone(fname)
            kept = send_logs.ab_crop_files(log_dir=log_dir)
            self.assertLessEqual(len(kept), crnn_diagnostics.AB_CROPS_MAX_FILES)
            self.assertLessEqual(sum(p.stat().st_size for p in kept), crnn_diagnostics.AB_CROPS_MAX_BYTES)
            self.assertTrue(all(crnn_diagnostics.is_ab_crop_filename_allowed(p.name) for p in kept))

            # 写入多张大图 验证环形清理守住二百五十千字节上限
            big_dir = log_dir / "big"
            big_crops_dir = big_dir / "ab_crops"
            big_crops_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(7)
            for _ in range(12):
                noisy = rng.integers(0, 256, size=(90, 180, 3), dtype=np.uint8)
                crnn_diagnostics.save_ab_crop("kills", noisy, match_seq=2, crops_dir=big_crops_dir)
            kept_big = send_logs.ab_crop_files(log_dir=big_dir)
            self.assertGreater(len(kept_big), 0)
            self.assertLessEqual(sum(p.stat().st_size for p in kept_big), crnn_diagnostics.AB_CROPS_MAX_BYTES)

        html_text = SETTINGS_HTML.read_text(encoding="utf-8")
        self.assertIn("纯数字比分微裁片", html_text)


class TestGate6EndToEndInspectZip(unittest.TestCase):
    """门禁六 端到端日志包构建与外部诊断解析验收"""

    def test_build_zip_to_beta_ops_cli_inspect_zip(self):
        """校验真实打包日志可被外部诊断脚本完整解析且微裁片合规"""
        if not BETA_OPS_CLI.is_file():
            self.skipTest(f"beta_ops_cli.py not found at {BETA_OPS_CLI}")

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            crops_dir = log_dir / "ab_crops"
            log_dir.mkdir(parents=True, exist_ok=True)

            l1 = json.dumps({"backend": "cv2", "mode": "primary_audit", "version": "0.9.0b3"}, separators=(",", ":"))
            l2 = json.dumps({"match_seq": 1, "attempted": 20, "accepted": 19, "ocr_fallback": 1}, separators=(",", ":"))
            l3 = json.dumps({"match_seq": 1, "map_id": "olympus", "mate_detector": "dart160_v2"}, separators=(",", ":"))
            l4 = json.dumps({"match_seq": 1, "total_avg_mb": 215.0, "total_peak_mb": 248.0}, separators=(",", ":"))
            ab = json.dumps(
                {
                    "kind": "DIFF_VAL",
                    "scope": "summary",
                    "field": "damage",
                    "crnn_val": 1200,
                    "crnn_conf": 0.94,
                    "valid_prob": 0.98,
                    "ocr_val": 1210,
                    "ocr_conf": 0.91,
                    "reason": "",
                    "match_seq": 1,
                    "suppressed": 0,
                    "crop_id": "damage_m1_1.png",
                },
                separators=(",", ":"),
            )
            log_text = "\n".join(
                [
                    f"[1.000 2027-01-02 04:00:00.000] [I|crnn_init] {l1}",
                    f"[10.000 2027-01-02 04:00:09.000] [I|crnn_match] {l2}",
                    f"[11.000 2027-01-02 04:00:10.000] [I|replay_match] {l3}",
                    f"[12.000 2027-01-02 04:00:11.000] [I|mem_match] {l4}",
                    f"[13.000 2027-01-02 04:00:12.000] [I|crnn_ab] {ab}",
                ]
            ) + "\n"
            (log_dir / "evo.log").write_text(log_text, encoding="utf-8")

            crop_img = np.full((20, 60, 3), 150, dtype=np.uint8)
            saved_names = [
                crnn_diagnostics.save_ab_crop("damage", crop_img, match_seq=1, crops_dir=crops_dir),
                crnn_diagnostics.save_ab_crop("kills", crop_img, match_seq=1, crops_dir=crops_dir),
            ]
            expected_crops = [n for n in saved_names if n]
            self.assertEqual(len(expected_crops), 2)

            info = {
                "Evo": {"版本": "0.9.0b3", "运行方式": "源码", "数据文件夹": "C:\\Users\\***\\Evo", "设置": {}},
                "Windows": {"系统": "Windows-11", "版本号": "10.0", "处理器架构": "AMD64"},
                "显示器": [],
                "显卡": ["MockGPU"],
                "Apex": {"视频设置": "none", "兼容性设置": []},
                "对局中 Evo 的占用": [],
            }
            zip_bytes, _files = send_logs.build_zip(note="e2e test", log_dir=log_dir, info=info, obs_folder=log_dir / "no_obs")
            zip_path = Path(tmp) / "EVOLogs-20270102.zip"
            zip_path.write_bytes(zip_bytes)

            with zipfile.ZipFile(zip_path, "r") as zf:
                crop_members = [n for n in zf.namelist() if n.startswith("ab_crops/")]
                self.assertEqual(len(crop_members), len(expected_crops))
                for member in crop_members:
                    base = member.split("/", 1)[1]
                    self.assertTrue(crnn_diagnostics.is_ab_crop_filename_allowed(base), member)

            cli_mod = _load_beta_ops_cli()
            card = cli_mod.inspect_log_zip(zip_path)
            self.assertEqual(card["top_warnings_errors"], [])
            s14 = card["structured_l1_l4"]
            self.assertGreaterEqual(len(s14["crnn_init"]), 1)
            self.assertGreaterEqual(len(s14["crnn_match"]), 1)
            self.assertGreaterEqual(len(s14["replay_match"]), 1)
            self.assertGreaterEqual(len(s14["mem_match"]), 1)
            self.assertGreaterEqual(card["crnn_ab"]["total_lines"], 1)
            self.assertEqual(card["ab_crops"]["count"], len(expected_crops))

            proc = subprocess.run(
                [sys.executable, str(BETA_OPS_CLI), "inspect-zip", str(zip_path), "--format", "json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cli_card = json.loads(proc.stdout)
            self.assertEqual(cli_card["top_warnings_errors"], [])
            self.assertEqual(cli_card["ab_crops"]["count"], len(expected_crops))
            self.assertGreaterEqual(cli_card["crnn_ab"]["total_lines"], 1)


class TestCanaryWeightsAndFastDebug(unittest.TestCase):
    """专项联调补强单测 覆盖单人灰度权重 不打断试验 极速签到防抖与签发参数"""

    def test_canary_weight_merge_and_bundled_clear(self):
        """校验单人灰度权重合并与显式置空或内置回退"""
        tid = "0123456789abcdef"
        policy = {
            "weights": {"crnn": {"id": "v2.3"}, "dart160": {"id": "v2"}},
            "tester_overrides": {
                tid: {"weights": {"crnn": {"id": "v2.4-canary"}, "dart160": None}},
            },
        }
        merged = beta_ota.merge_effective_weights(policy, tid)
        self.assertEqual(merged["crnn"]["id"], "v2.4-canary")
        self.assertIsNone(merged["dart160"])
        other_merged = beta_ota.merge_effective_weights(policy, "fedcba9876543210")
        self.assertEqual(other_merged["crnn"]["id"], "v2.3")
        self.assertEqual(other_merged["dart160"]["id"], "v2")

        # 显式指定 bundled 或 null 清除已有热更索引并回退随包权重
        with tempfile.TemporaryDirectory() as tmp:
            ota_dir = Path(tmp) / "ota"
            ota_dir.mkdir()
            onnx_bytes = b"valid-canary-bytes"
            meta_bytes = json.dumps({"release_version": "v2.4-canary"}).encode("utf-8")
            sha = hashlib.sha256(onnx_bytes).hexdigest()
            msha = hashlib.sha256(meta_bytes).hexdigest()
            (ota_dir / "canary.onnx").write_bytes(onnx_bytes)
            (ota_dir / "canary.onnx.meta.json").write_bytes(meta_bytes)
            (ota_dir / "ota_active.json").write_text(
                json.dumps({"crnn": {"id": "v2.4-canary", "filename": "canary.onnx", "sha256": sha, "meta_sha256": msha}}),
                encoding="utf-8",
            )
            with mock.patch.object(beta_gate_config, "BETA_GATE_ENABLED", True):
                self.assertIsNotNone(beta_ota.active_weight_path("crnn", ota_dir=ota_dir))
                beta_ota.sync_signed_weights({"crnn": "bundled"}, in_match_active=False, ota_dir=ota_dir)
                self.assertIsNone(beta_ota.active_weight_path("crnn", ota_dir=ota_dir))

    def test_non_mode_override_preserves_trial_and_clamps_checkin_interval(self):
        """校验单改参数与灰度权重不打断三加三 且签到间隔钳制在安全区间"""
        tid = "0123456789abcdef"
        with tempfile.TemporaryDirectory() as tmp:
            mgr = beta_trial.BetaTrialManager(tid, state_path=Path(tmp) / "trial.json")
            pol_params_only = {
                "config_rev": 5,
                "defaults": {"trial_enabled": True, "backend": "cv2", "summary_min_conf": 0.90},
                "tester_overrides": {
                    tid: {
                        "summary_min_conf": 0.85,
                        "ab_crops_enabled": False,
                        "checkin_interval_s": 30,
                        "weights": {"crnn": {"id": "v2.4"}},
                    }
                },
            }
            eff = mgr.resolve_policy(pol_params_only, env={})
            self.assertEqual(eff.phase, "trial_3v3")
            self.assertEqual(eff.trial_idx, 1)
            self.assertEqual(eff.mode_source, "trial")
            self.assertAlmostEqual(eff.summary_min_conf, 0.85)
            self.assertFalse(eff.ab_crops_enabled)
            self.assertEqual(eff.checkin_interval_s, 120.0)

            # 超上限钳制到三千六百秒
            pol_hi = {
                "defaults": {"trial_enabled": True},
                "tester_overrides": {tid: {"checkin_interval_s": 99999}},
            }
            self.assertEqual(mgr.resolve_policy(pol_hi, env={}).checkin_interval_s, 3600.0)

            # 显式指定 mode 或 trial_enabled=False 才进入 override
            pol_mode = {
                "defaults": {"trial_enabled": True},
                "tester_overrides": {tid: {"mode": "shadow", "checkin_interval_s": 180}},
            }
            eff_m = mgr.resolve_policy(pol_mode, env={})
            self.assertEqual(eff_m.phase, "override")
            self.assertIsNone(eff_m.trial_idx)
            self.assertEqual(eff_m.mode, "shadow")
            self.assertEqual(eff_m.checkin_interval_s, 180.0)

            pol_no_trial = {
                "defaults": {"trial_enabled": True, "after_trial_mode": "primary_audit"},
                "tester_overrides": {tid: {"trial_enabled": False}},
            }
            eff_nt = mgr.resolve_policy(pol_no_trial, env={})
            self.assertEqual(eff_nt.phase, "override")
            self.assertIsNone(eff_nt.trial_idx)
            self.assertEqual(eff_nt.mode, "primary_audit")

    def test_manual_sync_debounce_and_gate_boundaries(self):
        """校验手动同步仅门禁启用且非局内放行并遵守十五秒防抖"""
        now_box = [100.0]
        in_match = [False]
        triggered = []

        sched = beta_ota.CheckinScheduler(
            lambda _st: {"ok": True},
            lambda: "https://evo-beta.akare.space/beta/0.9.0b3/checkin",
            is_in_match=lambda: in_match[0],
        )
        self.assertEqual(sched.set_interval(60.0), 120.0)
        self.assertEqual(sched.set_interval(5000.0), 3600.0)
        self.assertEqual(sched.set_interval(240.0), 240.0)

        with mock.patch.object(sched, "trigger_async", side_effect=lambda st="lobby_idle": triggered.append(st)):
            with mock.patch.object(beta_gate_config, "BETA_GATE_ENABLED", False):
                self.assertFalse(sched.trigger_manual_sync(clock=lambda: now_box[0]))
            with mock.patch.object(beta_gate_config, "BETA_GATE_ENABLED", True):
                in_match[0] = True
                self.assertFalse(sched.trigger_manual_sync(clock=lambda: now_box[0]))
                in_match[0] = False
                self.assertTrue(sched.trigger_manual_sync(clock=lambda: now_box[0]))
                now_box[0] += 10.0
                self.assertFalse(sched.trigger_manual_sync(clock=lambda: now_box[0]))
                now_box[0] += 6.0
                self.assertTrue(sched.trigger_manual_sync(clock=lambda: now_box[0]))
        self.assertEqual(triggered, ["lobby_idle", "lobby_idle"])

    def test_sign_beta_pass_override_json_and_canary_weight_cli(self):
        """校验签发脚本一行定向灰度覆写与权重参数"""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            key_path = tdir / "ed25519.pem"
            info = sign_beta_pass.generate_keypair_files(key_path, allow_repo_path=True)
            emails_path = tdir / "emails.txt"
            emails_path.write_text("alice@example.com\n", encoding="utf-8")
            ov_file = tdir / "ov.json"
            ov_file.write_text(json.dumps({"checkin_interval_s": 180, "summary_min_conf": 0.86}), encoding="utf-8")
            onnx_path = tdir / "canary_v24.onnx"
            onnx_path.write_bytes(b"canary-onnx-data")
            (tdir / "canary_v24.onnx.meta.json").write_text(json.dumps({"release_version": "v2.4-canary"}), encoding="utf-8")
            out_path = tdir / "beta_pass.json"

            rc = sign_beta_pass.main(
                [
                    "sign",
                    "--key",
                    str(key_path),
                    "--emails",
                    str(emails_path),
                    "--issuer",
                    "QA",
                    "--set-rev",
                    "12",
                    "--override-json",
                    f"alice@example.com={ov_file}",
                    "--canary-weight",
                    "alice@example.com",
                    f"crnn={onnx_path}",
                    "--canary-weight",
                    "alice@example.com",
                    "dart160=bundled",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            ok, _msg = sign_beta_pass.verify_manifest_file(out_path, info["public_key_b64"])
            self.assertTrue(ok)
            manifest = json.loads(out_path.read_text(encoding="utf-8"))
            alice_tid = sign_beta_pass._hash_email(sign_beta_pass.DEFAULT_SALT, "alice@example.com")[:16]
            ov = manifest["payload"]["policy"]["tester_overrides"][alice_tid]
            self.assertEqual(ov["checkin_interval_s"], 180)
            self.assertAlmostEqual(ov["summary_min_conf"], 0.86)
            self.assertEqual(ov["weights"]["crnn"]["id"], "v2.4-canary")
            self.assertEqual(ov["weights"]["crnn"]["sha256"], hashlib.sha256(b"canary-onnx-data").hexdigest())
            self.assertEqual(ov["weights"]["dart160"], "bundled")

    def test_p1_hardening_guards(self):
        """校验暗审异常兜底 热更元文件双检 不可变命名及并发索引保留"""
        import beta_telemetry
        import storage

        # 暗审执行抛错时返回 None 且照常卸载引擎释放缓存帧
        unloaded = []
        completed = []

        class _FakeEngine:
            def unload(self):
                unloaded.append(True)

        runner = beta_telemetry.PrimaryAuditRunner(idle_seconds=0.0, clock=lambda: 10.0)
        runner.stage(
            {"dummy": 1},
            cfg={},
            crnn_results={},
            match_seq=1,
            on_complete=lambda r: completed.append(r),
            clock=lambda: 0.0,
        )

        def _boom(_job, _eng):
            raise RuntimeError("boom")

        res = runner.maybe_run(in_match_active=False, engine=_FakeEngine(), clock=lambda: 10.0, audit_fn=_boom)
        self.assertIsNone(res)
        self.assertEqual(unloaded, [True])
        self.assertEqual(completed, [])
        self.assertFalse(runner.has_staged)

        # 热更权重使用哈希不可变文件名 并强制校验元文件存在与摘要一致
        with tempfile.TemporaryDirectory() as tmp:
            ota_dir = Path(tmp) / "ota"
            onnx_bytes = b"hardening-onnx-v1"
            meta_bytes = json.dumps({"release_version": "v2.5"}).encode("utf-8")
            sha = hashlib.sha256(onnx_bytes).hexdigest()
            msha = hashlib.sha256(meta_bytes).hexdigest()
            base_url = "https://evo-beta.akare.space/beta/0.9.0b3/weights/"
            url_map = {
                base_url + "crnn.onnx": onnx_bytes,
                base_url + "crnn.onnx.meta.json": meta_bytes,
            }

            class _Resp:
                def __init__(self, data: bytes):
                    self._data = data

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

                def read(self, n=-1):
                    return self._data if n < 0 else self._data[:n]

            def _opener(req, timeout=0):
                # 模拟下载期间另一进程先写入 dart160 索引
                idx = ota_dir / beta_ota.ACTIVE_INDEX_NAME
                if req.full_url.endswith(".meta.json"):
                    ota_dir.mkdir(parents=True, exist_ok=True)
                    idx.write_text(
                        json.dumps({"dart160": {"id": "v2", "filename": "dart_keep.onnx", "sha256": "a" * 64, "meta_sha256": "b" * 64}}),
                        encoding="utf-8",
                    )
                return _Resp(url_map[req.full_url])

            spec = {
                "crnn": {
                    "id": "v2.5",
                    "url": base_url + "crnn.onnx",
                    "meta_url": base_url + "crnn.onnx.meta.json",
                    "sha256": sha,
                    "meta_sha256": msha,
                }
            }
            with mock.patch.object(beta_gate_config, "BETA_GATE_ENABLED", True):
                updated = beta_ota.sync_signed_weights(
                    spec,
                    in_match_active=False,
                    ota_dir=ota_dir,
                    opener=_opener,
                    dry_run_fn=lambda *_a: True,
                )
                self.assertIn("crnn", updated)
                self.assertIn(sha[:12], updated["crnn"].name)
                active_doc = json.loads((ota_dir / beta_ota.ACTIVE_INDEX_NAME).read_text(encoding="utf-8"))
                self.assertIn("dart160", active_doc)
                self.assertIn("crnn", active_doc)
                self.assertEqual(beta_ota.active_weight_path("crnn", ota_dir=ota_dir), updated["crnn"])

                # 篡改或删除元文件均立即拒绝加载
                meta_file = ota_dir / f"{updated['crnn'].name}.meta.json"
                meta_file.write_bytes(b"{}")
                self.assertIsNone(beta_ota.active_weight_path("crnn", ota_dir=ota_dir))
                meta_file.unlink()
                self.assertIsNone(beta_ota.active_weight_path("crnn", ota_dir=ota_dir))

        # 十二版旧库升级到当前版本前自动留下旧版备份文件
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "evo.db"
            conn = storage.connect(db_path)
            conn.execute("PRAGMA user_version = 12")
            conn.commit()
            conn.close()
            storage.invalidate_schema_cache(db_path)
            conn2 = storage.connect(db_path)
            try:
                self.assertEqual(conn2.execute("PRAGMA user_version").fetchone()[0], storage.SCHEMA_VERSION)
            finally:
                conn2.close()
            self.assertTrue((Path(tmp) / "evo.db.bak-v12").is_file())


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
