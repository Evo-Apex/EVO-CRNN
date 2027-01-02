"""内测匿名遥测契约 校验器 离线队列与大厅暗审单测"""

import atexit
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path
from unittest import mock

from _bootstrap import CODE, ensure_path

ensure_path(CODE)

_BOOT_DIR = None
if "EVO_DATA_DIR" not in os.environ:
    _BOOT_DIR = tempfile.mkdtemp(prefix="evo-beta-telemetry-boot-")
    os.environ["EVO_DATA_DIR"] = _BOOT_DIR
    atexit.register(lambda: shutil.rmtree(_BOOT_DIR, ignore_errors=True))

import beta_gate_config
import beta_telemetry
import beta_telemetry_contract as contract
import crnn_main_bridge
import ocr
import paths
import summary_page

CONTRACT_JSON_PATH = Path(r"Q:\EVO-CRNN\work\collab_sync\beta_090b3_telemetry_contract.json")
HEAVY_IMPORTS = ("cv2", "numpy", "cryptography", "onnxruntime", "rapidocr")


def _report(checks):
    ok = True
    for name, passed in checks.items():
        mark = "✅" if passed else "❌"
        print(f"  {mark} {name}")
        if not passed:
            ok = False
    return ok


def _sample_checkin():
    return {
        "version": "0.9.0b3",
        "pass_issued_at": "2027-01-02T04:00:00Z",
        "tester_id": "0123456789abcdef",
        "config_rev": 3,
        "state": "lobby_idle",
        "trial_done": 2,
        "active_arm": "crnn_primary_audit",
        "backend": "cv2",
        "crnn_model": "bundled",
        "dart160_model": "v2.1-fp16",
        "schema_ver": 1,
        "mode": "primary_audit",
        "mode_source": "trial",
        "crnn_sha8": "abcdef12",
        "dart160_sha8": "none",
        "last_mem_mb": 215.5,
        "last_match_ok": True,
    }


def _sample_telemetry():
    return {
        "report_id": "0123456789abcdef01234567",
        "tester_id": "0123456789abcdef",
        "version": "0.9.0b3",
        "pass_issued_at": "2027-01-02T04:00:00Z",
        "config_rev": 3,
        "phase": "trial_3v3",
        "arm": "crnn_primary_audit",
        "trial_idx": 1,
        "mode": "primary_audit",
        "backend": "cv2",
        "match_dur_s": 812.5,
        "game_mode": "ranked",
        "schema_ver": 1,
        "mode_source": "trial",
        "crnn_model": "bundled",
        "dart160_model": "v2.1",
        "crnn_sha8": "1234abcd",
        "dart160_sha8": "none",
        "client_ts": "2027-01-02T04:30:00Z",
        "env": {
            "res": "1920x1080",
            "aspect": "16:9",
            "bars": "none",
            "colorblind": "off",
            "minimap_rotate": False,
            "dpi_scale": 1.0,
            "hdr": False,
            "overlays": ["discord", "nvidia_overlay"],
            "custom_roi": False,
            "aspect_memory_age_h": 12.5,
        },
        "mem": {
            "total_avg_mb": 230.0,
            "total_peak_mb": 285.5,
            "parts_avg_mb": {"tray": 45.0, "window": 80.0, "record": 105.0, "obs": 0.0},
            "parts_peak_mb": {"tray": 50.0, "window": 90.0, "record": 145.5, "obs": 0.0},
            "collect_ckpt_mb": {"start": 180.0, "in_match_p50": 220.0, "post_match": 240.0, "after_unload": 190.0},
            "crnn_load_cnt": 1,
            "ocr_unloaded": True,
        },
        "crnn": {
            "attempted": 120,
            "accepted": 100,
            "gate_skipped": 15,
            "low_conf": 3,
            "algebra_fail": 2,
            "ocr_fallback": 5,
            "ocr_calls_total": 12,
            "gate_skipped_by_reason": {"low_contrast": 5, "no_prefix": 10},
            "ocr_calls_by_caller": {"hud": 2, "summary": 4, "lobby_audit": 6},
            "infer_p50_ms": 4.2,
            "infer_p95_ms": 9.8,
            "audit_agree": 8,
            "audit_total": 9,
            "ab_diffs": {"diff_val": 1, "crnn_only": 0, "ocr_only": 0},
        },
        "replay": {
            "map_id": "worlds_edge",
            "mate_detector": "dart160_v2",
            "hue_fallback": False,
            "hue_reason": "ok",
            "seal_s": 14.2,
            "blind_map": False,
            "vo_lock_rate": 0.94,
            "dart160_cov": 0.88,
            "jump_gt80_cnt": 0,
        },
    }


def _check_frozen_contract_parity():
    print("检查冻结契约 JSON 对齐")
    if not CONTRACT_JSON_PATH.is_file():
        print("  跳过 外部契约文件不存在 仅运行本地自检")
        return _report({"本地默认地址合规": contract.is_allowed_beta_url(contract.DEFAULT_TELEMETRY_URL)})

    raw = json.loads(CONTRACT_JSON_PATH.read_text(encoding="utf-8"))
    enums = raw["enums"]
    formats = raw["formats"]
    checkin_ep = raw["endpoints"]["POST /beta/0.9.0b3/checkin"]
    tel_ep = raw["endpoints"]["POST /beta/0.9.0b3/telemetry"]

    enums_ok = all(contract.ENUM_MAP[k] == frozenset(v) for k, v in enums.items()) and set(contract.ENUM_MAP) == set(enums)
    formats_ok = (
        all(contract.FORMAT_REGEXES[k].pattern == v for k, v in formats.items() if k != "model_id_max_len")
        and contract.MODEL_ID_MAX_LEN == formats["model_id_max_len"]
    )

    def _spec_eq(py_fields, json_fields):
        if set(py_fields.keys()) != set(json_fields.keys()):
            return False
        for key, jspec in json_fields.items():
            pspec = py_fields[key]
            for attr in ("type", "required", "enum", "format", "min", "max", "max_items", "unique_items", "item_type", "item_enum"):
                if pspec.get(attr) != jspec.get(attr):
                    return False
            if bool(pspec.get("nullable", False)) != bool(jspec.get("nullable", False)):
                return False
            if jspec["type"] == "object":
                if not _spec_eq(pspec["fields"], jspec["fields"]):
                    return False
        return True

    return _report({
        "contract_id 与版本匹配": raw["contract_id"] == contract.CONTRACT_ID and raw["target_version"] == contract.TARGET_VERSION,
        "全部封闭枚举 100% 一致": enums_ok,
        "全部正则与长度上限 100% 一致": formats_ok,
        "checkin 键集合与约束 100% 一致": _spec_eq(contract.CHECKIN_FIELDS, checkin_ep["fields"]) and contract.CHECKIN_MAX_BYTES == checkin_ep["max_bytes"],
        "telemetry 顶层与嵌套约束 100% 一致": _spec_eq(contract.TELEMETRY_FIELDS, tel_ep["fields"]) and contract.TELEMETRY_MAX_BYTES == tel_ep["max_bytes"],
        "gate_skipped_by_reason 键集匹配": contract.GATE_SKIP_REASON_KEYS == frozenset(tel_ep["fields"]["crnn"]["fields"]["gate_skipped_by_reason"]["fields"]),
        "ocr_calls_by_caller 键集匹配": contract.OCR_CALLER_KEYS == frozenset(tel_ep["fields"]["crnn"]["fields"]["ocr_calls_by_caller"]["fields"]),
        "mem 角色与检查点键集匹配": (
            contract.MEM_ROLE_KEYS == frozenset(tel_ep["fields"]["mem"]["fields"]["parts_avg_mb"]["fields"])
            and contract.MEM_CKPT_KEYS == frozenset(tel_ep["fields"]["mem"]["fields"]["collect_ckpt_mb"]["fields"])
        ),
    })


def _check_validators_and_rejections():
    print("检查严格校验与非法输入拦截")
    ci = _sample_checkin()
    tl = _sample_telemetry()

    ci_extra = copy.deepcopy(ci)
    ci_extra["extra"] = 1

    tl_extra_top = copy.deepcopy(tl)
    tl_extra_top["nickname"] = "player"

    tl_extra_nested = copy.deepcopy(tl)
    tl_extra_nested["crnn"]["unknown_field"] = 1

    tl_bool_int = copy.deepcopy(tl)
    tl_bool_int["crnn"]["attempted"] = True

    tl_bool_num = copy.deepcopy(tl)
    tl_bool_num["match_dur_s"] = False

    ci_bool_int = copy.deepcopy(ci)
    ci_bool_int["config_rev"] = True

    tl_nan = copy.deepcopy(tl)
    tl_nan["mem"]["total_avg_mb"] = math.nan

    tl_inf = copy.deepcopy(tl)
    tl_inf["mem"]["total_peak_mb"] = math.inf

    tl_gs_dict = copy.deepcopy(tl)
    tl_gs_dict["crnn"]["gate_skipped"] = {"no_prefix": 2}

    tl_overlay_exe = copy.deepcopy(tl)
    tl_overlay_exe["env"]["overlays"] = ["discord.exe"]

    tl_overlay_space = copy.deepcopy(tl)
    tl_overlay_space["env"]["overlays"] = ["nvidia overlay"]

    tl_overlay_dup = copy.deepcopy(tl)
    tl_overlay_dup["env"]["overlays"] = ["discord", "discord"]

    tl_trial_null = copy.deepcopy(tl)
    tl_trial_null["phase"] = "trial_3v3"
    tl_trial_null["trial_idx"] = None

    tl_ongoing_idx = copy.deepcopy(tl)
    tl_ongoing_idx["phase"] = "ongoing"
    tl_ongoing_idx["trial_idx"] = 1

    tl_ongoing_ok = copy.deepcopy(tl)
    tl_ongoing_ok["phase"] = "ongoing"
    tl_ongoing_ok["trial_idx"] = None

    tl_bad_date = copy.deepcopy(tl)
    tl_bad_date["client_ts"] = "2027-02-30T00:00:00Z"

    tl_proto = copy.deepcopy(tl)
    tl_proto["__proto__"] = {}

    ci_big = copy.deepcopy(ci)
    with mock.patch.object(contract, "CHECKIN_MAX_BYTES", 50):
        ci_big_ok = contract.validate_checkin_payload(ci_big)[0]

    tl_big = copy.deepcopy(tl)
    with mock.patch.object(contract, "TELEMETRY_MAX_BYTES", 100):
        tl_big_ok = contract.validate_telemetry_payload(tl_big)[0]

    return _report({
        "合法 checkin 通过": contract.validate_checkin_payload(ci)[0],
        "合法 telemetry 通过": contract.validate_telemetry_payload(tl)[0],
        "ongoing 配 trial_idx=None 通过": contract.validate_telemetry_payload(tl_ongoing_ok)[0],
        "checkin 顶层未知键被拒": not contract.validate_checkin_payload(ci_extra)[0],
        "telemetry 顶层未知键被拒": not contract.validate_telemetry_payload(tl_extra_top)[0],
        "telemetry 嵌套未知键被拒": not contract.validate_telemetry_payload(tl_extra_nested)[0],
        "__proto__ 键被拒": not contract.validate_telemetry_payload(tl_proto)[0],
        "bool 冒充 int 被拒": not contract.validate_telemetry_payload(tl_bool_int)[0] and not contract.validate_checkin_payload(ci_bool_int)[0],
        "bool 冒充 number 被拒": not contract.validate_telemetry_payload(tl_bool_num)[0],
        "NaN 与 Inf 被拒": not contract.validate_telemetry_payload(tl_nan)[0] and not contract.validate_telemetry_payload(tl_inf)[0],
        "gate_skipped 为 dict 被拒": not contract.validate_telemetry_payload(tl_gs_dict)[0],
        "overlays 含 exe 被拒": not contract.validate_telemetry_payload(tl_overlay_exe)[0],
        "overlays 含空格被拒": not contract.validate_telemetry_payload(tl_overlay_space)[0],
        "overlays 重复项被拒": not contract.validate_telemetry_payload(tl_overlay_dup)[0],
        "trial_3v3 缺 trial_idx 被拒": not contract.validate_telemetry_payload(tl_trial_null)[0],
        "ongoing 带 trial_idx 被拒": not contract.validate_telemetry_payload(tl_ongoing_idx)[0],
        "非法 UTC 日历日期被拒": not contract.validate_telemetry_payload(tl_bad_date)[0],
        "超字节 checkin 与 telemetry 被拒": (not ci_big_ok) and (not tl_big_ok),
    })


def _check_urls_and_normalizers():
    print("检查域名白名单与字段归一化")
    overlays = contract.normalize_overlays([
        "Outplayed.exe",
        "OVERWOLF.EXE",
        "NVIDIA Share.exe",
        "nvcontainer.exe",
        "Discord.exe",
        "RTSS.exe",
        "MSIAfterburner.exe",
        "GameBar.exe",
        "obs64.exe",
        "MedalEncoder.exe",
        "wallpaper64.exe",
        "gameoverlayui.exe",
        "unknown_app.exe",
        "another.exe",
    ])
    return _report({
        "合法 https 域名路径通过": contract.is_allowed_beta_url(contract.DEFAULT_TELEMETRY_URL) and contract.is_allowed_beta_url(contract.DEFAULT_CHECKIN_URL),
        "subprefix 精确校验": contract.is_allowed_beta_url(contract.DEFAULT_TELEMETRY_URL, subprefix="telemetry") and not contract.is_allowed_beta_url(contract.DEFAULT_CHECKIN_URL, subprefix="telemetry"),
        "http 明文被拒": not contract.is_allowed_beta_url("http://evo-beta.akare.space/beta/0.9.0b3/telemetry"),
        "非白名单域名被拒": not contract.is_allowed_beta_url("https://stats.evotracker.cn/beta/0.9.0b3/telemetry"),
        "路径穿越与控制字符被拒": (
            not contract.is_allowed_beta_url("https://evo-beta.akare.space/beta/0.9.0b3/../other")
            and not contract.is_allowed_beta_url("https://evo-beta.akare.space/beta/0.9.0b3/telemetry\n")
            and not contract.is_allowed_beta_url("https://evo-beta.akare.space/beta/0.9.0b3/telemetry ")
        ),
        "game_mode 归一化": contract.normalize_game_mode("自定义") == "custom" and contract.normalize_game_mode("排位") == "ranked" and contract.normalize_game_mode("foo") == "other",
        "bars 元组归一化": (
            contract.normalize_bars((0, 0, 0, 0)) == "none"
            and contract.normalize_bars((0, 40, 0, 40)) == "top_bottom"
            and contract.normalize_bars((120, 0, 120, 0)) == "left_right"
            and contract.normalize_bars((10, 10, 10, 10)) == "all_sides"
        ),
        "colorblind 归一化": (
            contract.normalize_colorblind(0) == "off"
            and contract.normalize_colorblind(1) == "protanopia"
            and contract.normalize_colorblind(2) == "deuteranopia"
            and contract.normalize_colorblind(3) == "tritanopia"
            and contract.normalize_colorblind(True) == "unknown"
        ),
        "overlays 归一化去重且限十二项": len(overlays) == 12 and all(item in contract.OVERLAYS_ENUM for item in overlays) and "nvidia_overlay" in overlays,
        "map_id 归一化": (
            contract.normalize_map_id("奥林匹斯") == "olympus"
            and contract.normalize_map_id("olympus__uh_winter") == "olympus"
            and contract.normalize_map_id("mp_rr_desertlands_mu5") == "worlds_edge"
            and contract.normalize_map_id("E-District") == "e_district"
            and contract.normalize_map_id("custom_map") == "other"
        ),
        "res 与 sha8 与 model_id 归一化": (
            contract.normalize_res(1920, 1080) == "1920x1080"
            and contract.normalize_res(True, 1080) == "unknown"
            and contract.normalize_sha8("ABCDEF1234567890") == "abcdef12"
            and contract.normalize_model_id("v1.2.3-fp16") == "v1.2.3-fp16"
            and contract.normalize_model_id("bad model!") == "unknown"
        ),
        "queue 位于 DB_PATH 同级 data 目录": beta_telemetry.QUEUE_PATH == paths.DB_PATH.parent / "beta_telemetry_queue.jsonl",
    })


class _FakeResp:
    def __init__(self, status=200):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _check_gate_and_queue():
    print("检查门禁零外发与离线队列上限")
    with tempfile.TemporaryDirectory(prefix="evo-tel-q-") as tmp:
        qpath = Path(tmp) / "beta_telemetry_queue.jsonl"
        calls = []

        def fake_opener(req, timeout=None):
            calls.append((req.full_url, timeout))
            return _FakeResp(200)

        payload = beta_telemetry.build_telemetry_payload(
            tester_id="0123456789abcdef",
            pass_issued_at="2027-01-02T04:00:00Z",
            config_rev=1,
            phase="trial_3v3",
            arm="crnn_primary_audit",
            trial_idx=1,
            mode="primary_audit",
            backend="cv2",
            match_dur_s=600,
            game_mode="排位",
            env={"res": "1920x1080", "aspect": "16:9", "bars": (0, 0, 0, 0), "colorblind": 0, "overlays": ["Discord.exe"]},
            mem={"total_avg_mb": 200, "total_peak_mb": 250},
            crnn={"attempted": 10, "accepted": 9, "gate_skipped": 1, "low_conf": 0, "algebra_fail": 0, "ocr_fallback": 0, "ocr_calls_total": 1, "ocr_calls_by_caller": {"hud": 1, "mystery": 2}},
            replay={"map_id": "世界尽头", "mate_detector": "dart160_v2", "hue_fallback": False, "hue_reason": "ok"},
        )
        caller_ok = payload["crnn"]["ocr_calls_by_caller"] == {"hud": 1, "other": 2}

        with mock.patch.object(beta_gate_config, "BETA_GATE_ENABLED", False):
            off_send = beta_telemetry.send_telemetry(payload, queue_path=qpath, opener=fake_opener)
            off_enq = beta_telemetry.enqueue_payload(payload, queue_path=qpath)
            off_flush = beta_telemetry.flush_telemetry_queue(queue_path=qpath, opener=fake_opener)
            off_zero = (not off_send) and (not off_enq) and (off_flush == 0) and (not calls) and (not qpath.exists())

        with mock.patch.object(beta_gate_config, "BETA_GATE_ENABLED", True):
            bad_url_ok = not beta_telemetry.send_telemetry(
                payload,
                telemetry_url="https://evil.example/beta/0.9.0b3/telemetry",
                queue_path=qpath,
                opener=fake_opener,
            )
            bad_url_no_q = not qpath.exists()

            in_match_ok = not beta_telemetry.send_telemetry(
                payload,
                in_match_active=True,
                queue_path=qpath,
                opener=fake_opener,
            )
            in_match_no_net = not calls and qpath.is_file()

            # 连续写入 35 条 验证 FIFO 仅保留最新 30 条
            qpath.unlink(missing_ok=True)
            for i in range(35):
                item = copy.deepcopy(payload)
                item["report_id"] = f"{i:024x}"
                beta_telemetry.enqueue_payload(item, queue_path=qpath)
            lines = [json.loads(ln) for ln in qpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            fifo_ok = len(lines) == 30 and lines[0]["report_id"] == f"{5:024x}" and lines[-1]["report_id"] == f"{34:024x}"

            sent = beta_telemetry.flush_telemetry_queue(queue_path=qpath, opener=fake_opener, max_batch=10)
            after_lines = [ln for ln in qpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            flush_ok = sent == 10 and len(after_lines) == 20 and len(calls) == 10

        return _report({
            "build_telemetry_payload 未知 caller 归入 other": caller_ok,
            "BETA_GATE_ENABLED=False 零发送零落盘": off_zero,
            "非白名单 URL 拒绝且不入队": bad_url_ok and bad_url_no_q,
            "局内活跃不联网并转存队列": in_match_ok and in_match_no_net,
            "离线队列 FIFO 上限严格为 30": fifo_ok,
            "大厅补发按 batch 出队": flush_ok,
        })


class _FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


class _FakeFrame:
    pass


class _FakeEngine:
    def __init__(self):
        self.unloads = 0
        self.reads = 0

    def unload(self):
        self.unloads += 1


def _check_primary_audit_runner():
    print("检查大厅单帧暗审控制器")
    clock = _FakeClock(10.0)
    engine = _FakeEngine()
    runner = beta_telemetry.PrimaryAuditRunner(idle_seconds=10.0, clock=clock)

    # 快速重排取消暗审并释放帧引用
    frame1 = _FakeFrame()
    ref1 = weakref.ref(frame1)
    runner.stage(frame1, cfg={"fields": {}}, crnn_results={}, match_seq=1)
    del frame1
    early = runner.maybe_run(in_match_active=False, engine=engine)
    clock.now = 25.0
    cancelled = runner.maybe_run(in_match_active=True, engine=engine)
    ref_gone = ref1() is None and not runner.has_staged and engine.unloads == 0

    # 闲置满十秒触发默认暗审 记录差异并立即卸载引擎
    done_results = []
    frame2 = _FakeFrame()
    cfg = {"fields": {"kills": {"expect": "integer"}, "damage": {"expect": "integer"}, "assists": {"expect": "integer"}}}
    crnn_results = {
        "kills": {"value": 3, "score": 0.99},
        "damage": {"value": 500, "score": 0.95},
        "assists": None,
    }
    ocr_map = {
        "kills": {"value": 3, "score": 0.98},
        "damage": {"value": 510, "score": 0.92},
        "assists": {"value": 1, "score": 0.90},
    }
    clock.now = 50.0
    runner.stage(
        frame2,
        cfg=cfg,
        crnn_results=crnn_results,
        match_seq=2,
        on_complete=done_results.append,
    )
    ab_calls = []
    with (
        mock.patch.object(summary_page, "read_field", side_effect=lambda _e, _f, name, _s, _c, _sc: ocr_map[name]),
        mock.patch.object(crnn_main_bridge, "log_crnn_ab_diff", side_effect=lambda *args: ab_calls.append(args)),
    ):
        before_res = runner.maybe_run(in_match_active=False, engine=engine)
        clock.now = 60.0
        res = runner.maybe_run(in_match_active=False, engine=engine)

    return _report({
        "未满十秒不触发且局内立即取消": early is None and cancelled is None and ref_gone and before_res is None,
        "闲置满十秒执行单帧暗审": res is not None and res["audit_total"] == 3 and res["audit_agree"] == 1,
        "差异计数与日志透传正确": res["ab_diffs"] == {"diff_val": 1, "crnn_only": 0, "ocr_only": 1} and len(ab_calls) == 2 and ab_calls[0][0] == "lobby_audit",
        "暗审完成立即调用 unload 并触发回调": engine.unloads == 1 and len(done_results) == 1 and not runner.has_staged,
    })


def _check_light_imports():
    print("检查顶层轻量化导入")
    probe = (
        f"import sys; sys.path.insert(0, {str(CODE)!r}); "
        "import beta_telemetry_contract, beta_telemetry; "
        f"print(','.join(m for m in {HEAVY_IMPORTS!r} if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    loaded = [m for m in out.stdout.strip().split(",") if m]
    return _report({f"无重型库急导入 加载了 {' '.join(loaded) or '无'}": not loaded})


def _check_v11_optional_fields_and_pubkey():
    print("检查契约一点一可选字段与正式公钥指纹")
    import base64
    import hashlib
    import evo_log

    pub_bytes = base64.b64decode(beta_gate_config.BETA_PUBLIC_KEY_B64, validate=True)
    fp = hashlib.sha256(pub_bytes).hexdigest()
    pubkey_ok = (
        len(pub_bytes) == 32
        and fp == "9984cc8857fe6f113b9c1bf796a7f7da8cff459d6a576632bfdb0f24ae91e3da"
    )

    # 向下兼容旧版一零不含七个可选字段仍全部通过
    v1_ck_ok, v1_ck_err = contract.validate_checkin_payload(_sample_checkin())
    v1_tl_ok, v1_tl_err = contract.validate_telemetry_payload(_sample_telemetry())

    # 一点一七个可选字段全部带上校验通过
    ck11 = _sample_checkin()
    ck11["manifest_source"] = "remote"
    ck11_ok, ck11_err = contract.validate_checkin_payload(ck11)

    tl11 = _sample_telemetry()
    tl11["manifest_source"] = "grace"
    tl11["match_saved_ok"] = True
    tl11["error_cnt"] = 2
    tl11["env"]["capture_backend"] = "wgc"
    tl11["env"]["window_mode"] = "borderless"
    tl11["mem"]["cpu_core_avg"] = 18.5
    tl11["crnn"]["backend_fallback"] = False
    tl11_ok, tl11_err = contract.validate_telemetry_payload(tl11)

    # 非法枚举与越界值必须拦截
    bad_ck = dict(ck11, manifest_source="local_hack")
    bad_ck_ok, _ = contract.validate_checkin_payload(bad_ck)
    bad_tl_err = copy.deepcopy(tl11)
    bad_tl_err["error_cnt"] = 10001
    bad_tl_err_ok, _ = contract.validate_telemetry_payload(bad_tl_err)
    bad_tl_cpu = copy.deepcopy(tl11)
    bad_tl_cpu["mem"]["cpu_core_avg"] = 6401.0
    bad_tl_cpu_ok, _ = contract.validate_telemetry_payload(bad_tl_cpu)
    bad_tl_cap = copy.deepcopy(tl11)
    bad_tl_cap["env"]["capture_backend"] = "obs"
    bad_tl_cap_ok, _ = contract.validate_telemetry_payload(bad_tl_cap)
    bad_tl_fb = copy.deepcopy(tl11)
    bad_tl_fb["crnn"]["backend_fallback"] = 1
    bad_tl_fb_ok, _ = contract.validate_telemetry_payload(bad_tl_fb)

    # 归一化与错误日志计数零开销语义
    norm_ok = (
        contract.normalize_manifest_source("GRACE") == "grace"
        and contract.normalize_manifest_source("weird") == "unknown"
        and contract.normalize_capture_backend("dxcam") == "dxgi"
        and contract.normalize_capture_backend("wgc") == "wgc"
        and contract.normalize_capture_backend("obs") == "other"
        and contract.normalize_window_mode({"全屏": "1", "无边框": "0"}) == "fullscreen"
        and contract.normalize_window_mode({"全屏": "0", "无边框": "1"}) == "borderless"
        and contract.normalize_window_mode({"全屏": "0", "无边框": "0"}) == "windowed"
    )
    evo_log.reset_error_count()
    before_e = evo_log.get_error_count()
    evo_log.EVO_LOGI("test_v11", "info")
    after_i = evo_log.get_error_count()
    evo_log.EVO_LOGE("test_v11", "err")
    after_e = evo_log.get_error_count()
    err_cnt_ok = before_e == 0 and after_i == 0 and after_e == 1

    built, b_err = beta_telemetry.build_and_validate_telemetry(
        tester_id="0123456789abcdef",
        pass_issued_at="2027-01-02T04:00:00Z",
        config_rev=1,
        phase="ongoing",
        arm="crnn_primary_audit",
        mode="primary_audit",
        backend="cv2",
        match_dur_s=300.0,
        game_mode="ranked",
        manifest_source="cache",
        match_saved_ok=True,
        error_cnt=0,
        env={"res": "1920x1080", "aspect": "16:9", "bars": "none", "colorblind": "off", "minimap_rotate": False, "capture_backend": "dxcam", "window_mode": {"全屏": "0", "无边框": "1"}},
        mem={"total_avg_mb": 200.0, "total_peak_mb": 240.0, "cpu_core_avg": 12.4},
        crnn={"attempted": 10, "accepted": 10, "gate_skipped": 0, "low_conf": 0, "algebra_fail": 0, "ocr_fallback": 0, "ocr_calls_total": 0, "backend_fallback": False},
        replay={"map_id": "e_district", "mate_detector": "dart160_v2", "hue_fallback": False},
    )
    build_ok = (
        built is not None
        and not b_err
        and built["manifest_source"] == "cache"
        and built["match_saved_ok"] is True
        and built["error_cnt"] == 0
        and built["env"]["capture_backend"] == "dxgi"
        and built["env"]["window_mode"] == "borderless"
        and built["mem"]["cpu_core_avg"] == 12.4
        and built["crnn"]["backend_fallback"] is False
    )

    return _report({
        "正式 Ed25519 公钥长度与 SHA256 指纹核验一致": pubkey_ok,
        "v1 旧载荷向后兼容通过": v1_ck_ok and not v1_ck_err and v1_tl_ok and not v1_tl_err,
        "v11 签到与遥测七项可选字段全部放行": ck11_ok and not ck11_err and tl11_ok and not tl11_err,
        "v11 非法枚举越界与布尔伪装全部拒绝": not bad_ck_ok and not bad_tl_err_ok and not bad_tl_cpu_ok and not bad_tl_cap_ok and not bad_tl_fb_ok,
        "v11 归一化函数与错误日志自增语义正确": norm_ok and err_cnt_ok,
        "构造器透传七项可选字段并通过自检": build_ok,
    })


def _check_v12_sys_hardware_fields():
    print("检查契约一点二可选硬件环境分组")
    sys_ok_obj = {
        "os_name": "Windows 11 24H2",
        "gpu_name": "NVIDIA GeForce RTX 4070 SUPER",
        "cpu_name": "Intel(R) Core(TM) i5-13600KF",
        "cpu_cores": 20,
        "ram_gb": 32,
    }
    ck12 = _sample_checkin()
    ck12["sys"] = copy.deepcopy(sys_ok_obj)
    ck12_ok, ck12_err = contract.validate_checkin_payload(ck12)

    ck12_null = _sample_checkin()
    ck12_null["sys"] = None
    ck12_null_ok, _ = contract.validate_checkin_payload(ck12_null)

    tl12 = _sample_telemetry()
    tl12["sys"] = copy.deepcopy(sys_ok_obj)
    tl12_ok, tl12_err = contract.validate_telemetry_payload(tl12)

    tl12_null = _sample_telemetry()
    tl12_null["sys"] = None
    tl12_null_ok, _ = contract.validate_telemetry_payload(tl12_null)

    bad_sys_cases = [
        dict(sys_ok_obj, cpu_name="Intel i7 @ 3.80GHz"),
        dict(sys_ok_obj, gpu_name="NVIDIA\\RTX 4070"),
        dict(sys_ok_obj, gpu_name="显卡 RTX 4070"),
        dict(sys_ok_obj, gpu_name="A" * 65),
        dict(sys_ok_obj, cpu_cores=0),
        dict(sys_ok_obj, cpu_cores=257),
        dict(sys_ok_obj, cpu_cores=True),
        dict(sys_ok_obj, ram_gb=0),
        dict(sys_ok_obj, ram_gb=1025),
        dict(sys_ok_obj, ram_gb=False),
        {**sys_ok_obj, "serial": "ABC123"},
    ]
    bad_all_rejected = True
    for bad_sys in bad_sys_cases:
        ck_bad = dict(_sample_checkin(), sys=bad_sys)
        tl_bad = dict(_sample_telemetry(), sys=bad_sys)
        if contract.validate_checkin_payload(ck_bad)[0] or contract.validate_telemetry_payload(tl_bad)[0]:
            bad_all_rejected = False
            break

    # Intel 品牌串带主频 @ 清洗 非 ASCII 过滤 长度截断与未知字段剥离
    clean_intel = contract.normalize_hw_label("Intel(R) Core(TM) i5-13600KF CPU @ 3.80GHz", strip_at_tail=True)
    clean_short_intel = contract.normalize_hw_label("Intel i7 @ 3.80GHz", strip_at_tail=True)
    clean_cn_gpu = contract.normalize_hw_label("显卡 NVIDIA GeForce RTX 4070\\SUPER")
    clean_long = contract.normalize_hw_label("A" * 80)
    norm_sys = contract.normalize_sys({
        "os_name": "Windows 11 24H2",
        "gpu_name": "显卡 NVIDIA GeForce RTX 4070 SUPER",
        "cpu_name": "Intel(R) Core(TM) i5-13600KF CPU @ 3.80GHz",
        "cpu_cores": 20,
        "ram_gb": 32,
        "serial": "NO-UPLOAD",
        "hostname": "MY-PC",
    })
    clean_ok = (
        clean_intel == "Intel(R) Core(TM) i5-13600KF"
        and clean_short_intel == "Intel i7"
        and clean_cn_gpu == "NVIDIA GeForce RTX 4070 SUPER"
        and clean_long == "A" * 64
        and norm_sys == {
            "os_name": "Windows 11 24H2",
            "gpu_name": "NVIDIA GeForce RTX 4070 SUPER",
            "cpu_name": "Intel(R) Core(TM) i5-13600KF",
            "cpu_cores": 20,
            "ram_gb": 32,
        }
    )

    # 进程启动期单次缓存不重复采集 局内零开销
    calls = []
    def _fake_raw():
        calls.append(1)
        return {
            "os_name": "Windows 10 22H2",
            "gpu_name": "AMD Radeon RX 6750 GRE",
            "cpu_name": "Intel(R) Core(TM) i7-10700K CPU @ 3.80GHz",
            "cpu_cores": 16,
            "ram_gb": 32,
        }

    with mock.patch.object(beta_telemetry, "_read_sys_info_raw", side_effect=_fake_raw):
        s1 = beta_telemetry.collect_sys_info_once(refresh=True)
        s2 = beta_telemetry.collect_sys_info_once()
    cache_ok = len(calls) == 1 and s1 == s2 and s1 is not None and s1["cpu_name"] == "Intel(R) Core(TM) i7-10700K"
    # 恢复为空状态避免污染同进程其他测试
    beta_telemetry._SYS_INFO_LOADED = False
    beta_telemetry._SYS_INFO_CACHE = None

    built, b_err = beta_telemetry.build_and_validate_telemetry(
        tester_id="0123456789abcdef",
        pass_issued_at="2027-01-02T04:00:00Z",
        config_rev=1,
        phase="ongoing",
        arm="crnn_primary_audit",
        mode="primary_audit",
        backend="cv2",
        match_dur_s=300.0,
        game_mode="ranked",
        env={"res": "1920x1080", "aspect": "16:9", "bars": "none", "colorblind": "off", "minimap_rotate": False},
        mem={"total_avg_mb": 200.0, "total_peak_mb": 240.0},
        crnn={"attempted": 10, "accepted": 10, "gate_skipped": 0, "low_conf": 0, "algebra_fail": 0, "ocr_fallback": 0, "ocr_calls_total": 0},
        replay={"map_id": "worlds_edge", "mate_detector": "dart160_v2", "hue_fallback": False},
        sys={"os_name": "Windows 11 24H2", "gpu_name": "NVIDIA GeForce RTX 4070 SUPER", "cpu_name": "Intel(R) Core(TM) i5-13600KF CPU @ 3.80GHz", "cpu_cores": 20, "ram_gb": 32, "serial": "DROP"},
    )
    build_ok = built is not None and not b_err and built.get("sys") == sys_ok_obj

    return _report({
        "v12 签到与遥测 sys 可选分组与 null 均通过": ck12_ok and not ck12_err and ck12_null_ok and tl12_ok and not tl12_err and tl12_null_ok,
        "v12 违禁字符超长越界布尔伪装与未知键全部拒绝": bad_all_rejected,
        "v12 Intel 品牌串剥离 @ 与白名单清洗正确": clean_ok,
        "v12 启动单次缓存复用且构造器透传通过": cache_ok and build_ok,
    })


def main():
    ok = True
    ok = _check_frozen_contract_parity() and ok
    ok = _check_validators_and_rejections() and ok
    ok = _check_v11_optional_fields_and_pubkey() and ok
    ok = _check_v12_sys_hardware_fields() and ok
    ok = _check_urls_and_normalizers() and ok
    ok = _check_gate_and_queue() and ok
    ok = _check_primary_audit_runner() and ok
    ok = _check_light_imports() and ok
    if not ok:
        raise SystemExit(1)
    print("ALL_BETA_TELEMETRY_CONTRACT_CHECKS_PASSED")


if __name__ == "__main__":
    main()
