"""内测匿名遥测上报 离线队列重试与大厅单帧暗审控制器"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import beta_http
import beta_pass
from beta_telemetry_contract import (
    ARM_ENUM,
    BACKEND_ENUM,
    DEFAULT_TELEMETRY_URL,
    GATE_SKIP_REASON_KEYS,
    MATE_DETECTOR_ENUM,
    MEM_CKPT_KEYS,
    MEM_ROLE_KEYS,
    MODE_ENUM,
    MODE_SOURCE_ENUM,
    OCR_CALLER_KEYS,
    PHASE_ENUM,
    TARGET_VERSION,
    is_allowed_beta_url,
    normalize_aspect,
    normalize_bars,
    normalize_capture_backend,
    normalize_colorblind,
    normalize_game_mode,
    normalize_hue_reason,
    normalize_manifest_source,
    normalize_map_id,
    normalize_model_id,
    normalize_overlays,
    normalize_res,
    normalize_sha8,
    normalize_sys,
    normalize_window_mode,
    utc_iso_now,
    validate_telemetry_payload,
)
from evo_log import EVO_LOGW
from paths import DB_PATH

QUEUE_PATH = DB_PATH.parent / "beta_telemetry_queue.jsonl"
QUEUE_MAX_ITEMS = 30
TELEMETRY_TIMEOUT_S = 6.0
_USER_AGENT = f"Evo/{TARGET_VERSION}"
_QUEUE_LOCK = threading.Lock()
_FLUSH_NET_LOCK = threading.Lock()
_SYS_INFO_LOCK = threading.Lock()
_SYS_INFO_LOADED = False
_SYS_INFO_CACHE: dict[str, Any] | None = None


def _detect_os_name() -> str | None:
    """只读通用系统版本标签 不读机器码或用户标识"""
    import platform
    import sys as _sys

    if _sys.platform == "win32":
        try:
            ver = _sys.getwindowsversion()
            if ver.major == 10:
                family = "Windows 11" if ver.build >= 22000 else "Windows 10"
            else:
                family = f"Windows {ver.major}.{ver.minor}"
        except Exception:
            family = "Windows"
            ver = None
        disp = ""
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as key:
                for val_name in ("DisplayVersion", "ReleaseId"):
                    try:
                        val, _ = winreg.QueryValueEx(key, val_name)
                        if isinstance(val, str) and val.strip():
                            disp = val.strip()
                            break
                    except OSError:
                        continue
        except Exception:
            disp = ""
        if disp:
            return f"{family} {disp}"
        if ver is not None and getattr(ver, "build", None):
            return f"{family} Build {ver.build}"
        return family
    sys_name = platform.system().strip()
    rel = platform.release().strip()
    return f"{sys_name} {rel}".strip() or None


def _read_sys_info_raw() -> dict[str, Any]:
    """复用进程级 pc_info 硬件画像采集五项通用系统字段"""
    prof: dict[str, Any] = {}
    try:
        import pc_info

        raw_prof = pc_info.profile()
        if isinstance(raw_prof, dict):
            prof = raw_prof
    except Exception:
        prof = {}
    return {
        "os_name": _detect_os_name(),
        "gpu_name": prof.get("gpu"),
        "cpu_name": prof.get("cpu"),
        "cpu_cores": os.cpu_count(),
        "ram_gb": prof.get("ram_gb"),
    }


def collect_sys_info_once(*, refresh: bool = False) -> dict[str, Any] | None:
    """进程启动期只采集并缓存一次通用硬件信息 局内零开销复用"""
    global _SYS_INFO_LOADED, _SYS_INFO_CACHE
    if _SYS_INFO_LOADED and not refresh:
        return dict(_SYS_INFO_CACHE) if _SYS_INFO_CACHE is not None else None
    with _SYS_INFO_LOCK:
        if _SYS_INFO_LOADED and not refresh:
            return dict(_SYS_INFO_CACHE) if _SYS_INFO_CACHE is not None else None
        try:
            raw = _read_sys_info_raw()
        except Exception:
            raw = {}
        _SYS_INFO_CACHE = normalize_sys(raw)
        _SYS_INFO_LOADED = True
        return dict(_SYS_INFO_CACHE) if _SYS_INFO_CACHE is not None else None


def make_report_id(tester_id: str, match_seq: int, ended_at: str) -> str:
    """生成二十四位小写十六进制幂等上报编号"""
    seed = f"{tester_id}:{int(match_seq)}:{ended_at}".encode("utf-8")
    return hashlib.sha256(seed).hexdigest()[:24]


def _norm_enum(raw: Any, allowed: frozenset[str], default: str = "unknown") -> str:
    if raw is None:
        return default
    text = str(raw).strip().lower()
    return text if text in allowed else default


def _to_int_or_raw(value: Any, default: int = 0) -> Any:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return value


def _to_num_or_none(value: Any, *, default: float | None = None) -> Any:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 3) if math.isfinite(value) else value
    return value


def _filter_num_map(raw: Any, allowed_keys: frozenset[str]) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return raw
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if key in allowed_keys:
            out[key] = _to_num_or_none(val)
    return out


def _filter_counter_map(raw: Any, allowed_keys: frozenset[str]) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return raw
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if val is None:
            continue
        target_key = key if key in allowed_keys else "other"
        if isinstance(val, int) and not isinstance(val, bool):
            prev = out.get(target_key, 0)
            if isinstance(prev, int) and not isinstance(prev, bool):
                out[target_key] = prev + val
            else:
                out[target_key] = val
        else:
            out[target_key] = val
    return out


def _build_env(raw: dict[str, Any] | None) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    res_raw = src.get("res")
    if res_raw is None and ("width" in src or "height" in src):
        res_val = normalize_res(src.get("width"), src.get("height"))
    else:
        res_val = normalize_res(res_raw)
    out: dict[str, Any] = {
        "res": res_val,
        "aspect": normalize_aspect(src.get("aspect")),
        "bars": normalize_bars(src.get("bars")),
        "colorblind": normalize_colorblind(src.get("colorblind")),
        "minimap_rotate": bool(src.get("minimap_rotate", False)),
    }
    if "capture_backend" in src and src.get("capture_backend") is not None:
        out["capture_backend"] = normalize_capture_backend(src.get("capture_backend"))
    if "window_mode" in src and src.get("window_mode") is not None:
        out["window_mode"] = normalize_window_mode(src.get("window_mode"))
    if "dpi_scale" in src:
        out["dpi_scale"] = _to_num_or_none(src.get("dpi_scale"))
    if "hdr" in src:
        out["hdr"] = bool(src.get("hdr"))
    if "overlays" in src:
        out["overlays"] = normalize_overlays(src.get("overlays"))
    if "custom_roi" in src:
        out["custom_roi"] = bool(src.get("custom_roi"))
    if "aspect_memory_age_h" in src:
        out["aspect_memory_age_h"] = _to_num_or_none(src.get("aspect_memory_age_h"))
    return out


def _build_mem(raw: dict[str, Any] | None) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    out: dict[str, Any] = {
        "total_avg_mb": _to_num_or_none(src.get("total_avg_mb"), default=0.0),
        "total_peak_mb": _to_num_or_none(src.get("total_peak_mb"), default=0.0),
    }
    if "cpu_core_avg" in src:
        out["cpu_core_avg"] = _to_num_or_none(src.get("cpu_core_avg"))
    if "parts_avg_mb" in src:
        out["parts_avg_mb"] = _filter_num_map(src.get("parts_avg_mb"), MEM_ROLE_KEYS)
    if "parts_peak_mb" in src:
        out["parts_peak_mb"] = _filter_num_map(src.get("parts_peak_mb"), MEM_ROLE_KEYS)
    if "collect_ckpt_mb" in src:
        out["collect_ckpt_mb"] = _filter_num_map(src.get("collect_ckpt_mb"), MEM_CKPT_KEYS)
    if "crnn_load_cnt" in src and src.get("crnn_load_cnt") is not None:
        out["crnn_load_cnt"] = _to_int_or_raw(src.get("crnn_load_cnt"))
    if "ocr_unloaded" in src:
        val = src.get("ocr_unloaded")
        out["ocr_unloaded"] = None if val is None else bool(val)
    return out


def _build_crnn(raw: dict[str, Any] | None) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    out: dict[str, Any] = {
        "attempted": _to_int_or_raw(src.get("attempted"), 0),
        "accepted": _to_int_or_raw(src.get("accepted"), 0),
        "gate_skipped": _to_int_or_raw(src.get("gate_skipped"), 0),
        "low_conf": _to_int_or_raw(src.get("low_conf"), 0),
        "algebra_fail": _to_int_or_raw(src.get("algebra_fail"), 0),
        "ocr_fallback": _to_int_or_raw(src.get("ocr_fallback"), 0),
        "ocr_calls_total": _to_int_or_raw(src.get("ocr_calls_total"), 0),
    }
    if "backend_fallback" in src:
        val = src.get("backend_fallback")
        out["backend_fallback"] = None if val is None else bool(val)
    if "gate_skipped_by_reason" in src:
        out["gate_skipped_by_reason"] = _filter_counter_map(
            src.get("gate_skipped_by_reason"), GATE_SKIP_REASON_KEYS
        )
    if "ocr_calls_by_caller" in src:
        out["ocr_calls_by_caller"] = _filter_counter_map(
            src.get("ocr_calls_by_caller"), OCR_CALLER_KEYS
        )
    if "infer_p50_ms" in src:
        out["infer_p50_ms"] = _to_num_or_none(src.get("infer_p50_ms"))
    if "infer_p95_ms" in src:
        out["infer_p95_ms"] = _to_num_or_none(src.get("infer_p95_ms"))
    if "audit_agree" in src and src.get("audit_agree") is not None:
        out["audit_agree"] = _to_int_or_raw(src.get("audit_agree"))
    if "audit_total" in src and src.get("audit_total") is not None:
        out["audit_total"] = _to_int_or_raw(src.get("audit_total"))
    if "ab_diffs" in src:
        diffs = src.get("ab_diffs")
        if diffs is None:
            out["ab_diffs"] = None
        elif isinstance(diffs, dict):
            out["ab_diffs"] = {
                "diff_val": _to_int_or_raw(diffs.get("diff_val"), 0),
                "crnn_only": _to_int_or_raw(diffs.get("crnn_only"), 0),
                "ocr_only": _to_int_or_raw(diffs.get("ocr_only"), 0),
            }
        else:
            out["ab_diffs"] = diffs
    return out


def _build_replay(raw: dict[str, Any] | None) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    out: dict[str, Any] = {
        "map_id": normalize_map_id(src.get("map_id")),
        "mate_detector": _norm_enum(src.get("mate_detector"), MATE_DETECTOR_ENUM),
        "hue_fallback": bool(src.get("hue_fallback", False)),
    }
    if "hue_reason" in src and src.get("hue_reason") is not None:
        out["hue_reason"] = normalize_hue_reason(src.get("hue_reason"))
    if "seal_s" in src:
        out["seal_s"] = _to_num_or_none(src.get("seal_s"))
    if "blind_map" in src:
        val = src.get("blind_map")
        out["blind_map"] = None if val is None else bool(val)
    if "vo_lock_rate" in src:
        out["vo_lock_rate"] = _to_num_or_none(src.get("vo_lock_rate"))
    if "dart160_cov" in src:
        out["dart160_cov"] = _to_num_or_none(src.get("dart160_cov"))
    if "jump_gt80_cnt" in src and src.get("jump_gt80_cnt") is not None:
        out["jump_gt80_cnt"] = _to_int_or_raw(src.get("jump_gt80_cnt"))
    return out


def build_and_validate_telemetry(
    *,
    tester_id: str,
    pass_issued_at: str,
    config_rev: int = 0,
    phase: str = "unknown",
    arm: str = "unknown",
    trial_idx: int | None = None,
    mode: str = "unknown",
    backend: str = "unknown",
    match_dur_s: float = 0.0,
    game_mode: str = "unknown",
    report_id: str | None = None,
    match_seq: int = 0,
    ended_at: str | None = None,
    version: str = TARGET_VERSION,
    schema_ver: int = 1,
    mode_source: str = "unknown",
    manifest_source: str | None = None,
    match_saved_ok: bool | None = None,
    error_cnt: int | None = None,
    crnn_model: str = "unknown",
    dart160_model: str = "unknown",
    crnn_sha8: str = "none",
    dart160_sha8: str = "none",
    client_ts: str | None = None,
    env: dict[str, Any] | None = None,
    mem: dict[str, Any] | None = None,
    crnn: dict[str, Any] | None = None,
    replay: dict[str, Any] | None = None,
    sys: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """构造单局匿名遥测负载并返回校验结果"""
    norm_phase = _norm_enum(phase, PHASE_ENUM)
    ts_str = client_ts if isinstance(client_ts, str) and client_ts else utc_iso_now()
    end_str = ended_at if isinstance(ended_at, str) and ended_at else ts_str
    rid = report_id if report_id is not None else make_report_id(str(tester_id), match_seq, end_str)
    payload: dict[str, Any] = {
        "report_id": str(rid).strip().lower(),
        "tester_id": str(tester_id).strip().lower(),
        "version": str(version),
        "pass_issued_at": str(pass_issued_at),
        "config_rev": _to_int_or_raw(config_rev, 0),
        "phase": norm_phase,
        "arm": _norm_enum(arm, ARM_ENUM),
        "trial_idx": _to_int_or_raw(trial_idx, None) if norm_phase == "trial_3v3" else None,
        "mode": _norm_enum(mode, MODE_ENUM),
        "backend": _norm_enum(backend, BACKEND_ENUM),
        "match_dur_s": _to_num_or_none(match_dur_s, default=0.0),
        "game_mode": normalize_game_mode(game_mode),
        "schema_ver": _to_int_or_raw(schema_ver, 1),
        "mode_source": _norm_enum(mode_source, MODE_SOURCE_ENUM),
        "crnn_model": normalize_model_id(crnn_model),
        "dart160_model": normalize_model_id(dart160_model),
        "crnn_sha8": normalize_sha8(crnn_sha8),
        "dart160_sha8": normalize_sha8(dart160_sha8),
        "client_ts": ts_str,
        "env": _build_env(env),
        "mem": _build_mem(mem),
        "crnn": _build_crnn(crnn),
        "replay": _build_replay(replay),
    }
    if manifest_source is not None:
        payload["manifest_source"] = normalize_manifest_source(manifest_source)
    if match_saved_ok is not None:
        payload["match_saved_ok"] = bool(match_saved_ok)
    if error_cnt is not None:
        payload["error_cnt"] = _to_int_or_raw(error_cnt)
    if sys is not None:
        norm_sys = normalize_sys(sys)
        if norm_sys is not None:
            payload["sys"] = norm_sys
    ok, errors = validate_telemetry_payload(payload)
    if not ok:
        return None, errors
    return payload, []


def build_telemetry_payload(**kwargs: Any) -> dict[str, Any]:
    """构造并通过契约校验的单局遥测负载 失败时抛出值异常"""
    payload, errors = build_and_validate_telemetry(**kwargs)
    if payload is None:
        raise ValueError(f"invalid telemetry payload: {', '.join(errors)}")
    return payload


def _encode_compact_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _write_queue_lines_atomic(target: Path, lines: list[str]) -> None:
    if not lines:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    content = "\n".join(lines) + "\n"
    try:
        temp.write_text(content, encoding="utf-8")
        temp.replace(target)
    except Exception:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_queue_lines(target: Path) -> list[str]:
    if not target.is_file():
        return []
    try:
        text = target.read_text(encoding="utf-8")
    except OSError:
        return []
    return [line.strip() for line in text.splitlines() if line.strip()]


def enqueue_payload(payload: dict[str, Any], *, queue_path: Path | str | None = None) -> bool:
    """将合规遥测记录追加至本地环形队列 并限制最多三十条"""
    if not beta_pass.is_gate_enabled():
        return False
    ok, errors = validate_telemetry_payload(payload)
    if not ok:
        EVO_LOGW("beta_telemetry", f"拒绝入队非法遥测记录 {errors[:3]}")
        return False
    line = _encode_compact_json(payload).decode("utf-8")
    target = Path(queue_path) if queue_path is not None else QUEUE_PATH
    with _QUEUE_LOCK:
        lines = _read_queue_lines(target)
        lines.append(line)
        if len(lines) > QUEUE_MAX_ITEMS:
            lines = lines[-QUEUE_MAX_ITEMS:]
        try:
            _write_queue_lines_atomic(target, lines)
        except OSError as exc:
            EVO_LOGW("beta_telemetry", f"写入遥测离线队列失败 {exc}")
            return False
    return True


def _post_json(
    url: str,
    body: bytes,
    *,
    timeout: float = TELEMETRY_TIMEOUT_S,
    opener=None,
) -> bool:
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        },
    )
    try:
        if opener is None:
            resp_ctx = beta_http.urlopen(req, timeout=timeout, max_total_timeout=timeout)
        else:
            resp_ctx = opener(req, timeout=timeout)
        with resp_ctx as resp:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            return status is None or (200 <= int(status) < 300)
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False


def send_telemetry(
    payload: dict[str, Any],
    *,
    telemetry_url: str = DEFAULT_TELEMETRY_URL,
    in_match_active: bool = False,
    queue_path: Path | str | None = None,
    opener=None,
    timeout: float = TELEMETRY_TIMEOUT_S,
) -> bool:
    """发送单局匿名遥测 局内或网络失败时转存本地离线队列"""
    if not beta_pass.is_gate_enabled():
        return False
    if not is_allowed_beta_url(telemetry_url):
        EVO_LOGW("beta_telemetry", "拒绝向非授信地址发送遥测")
        return False
    ok, errors = validate_telemetry_payload(payload)
    if not ok:
        EVO_LOGW("beta_telemetry", f"拒绝发送非法遥测记录 {errors[:3]}")
        return False
    if in_match_active:
        enqueue_payload(payload, queue_path=queue_path)
        return False
    body = _encode_compact_json(payload)
    if _post_json(telemetry_url, body, timeout=timeout, opener=opener):
        return True
    enqueue_payload(payload, queue_path=queue_path)
    return False


def flush_telemetry_queue(
    *,
    telemetry_url: str = DEFAULT_TELEMETRY_URL,
    in_match_active: bool = False,
    is_in_match: Callable[[], bool] | None = None,
    queue_path: Path | str | None = None,
    opener=None,
    max_batch: int = 10,
    timeout: float = TELEMETRY_TIMEOUT_S,
) -> int:
    """仅在大厅空闲且门禁开启时按先进先出顺序补发队列记录"""
    if not beta_pass.is_gate_enabled() or in_match_active or (is_in_match is not None and is_in_match()):
        return 0
    if not is_allowed_beta_url(telemetry_url):
        return 0
    if max_batch <= 0:
        return 0
    target = Path(queue_path) if queue_path is not None else QUEUE_PATH
    with _FLUSH_NET_LOCK:
        if not beta_pass.is_gate_enabled() or in_match_active or (is_in_match is not None and is_in_match()):
            return 0
        with _QUEUE_LOCK:
            snapshot_lines = _read_queue_lines(target)
        if not snapshot_lines:
            return 0

        # 仅在队列锁外发送网络请求 并串行化补发流程防止重复投递
        sent = 0
        remove_counts: dict[str, int] = {}
        for line in snapshot_lines:
            try:
                item = json.loads(line)
            except ValueError:
                remove_counts[line] = remove_counts.get(line, 0) + 1
                continue
            if not isinstance(item, dict):
                remove_counts[line] = remove_counts.get(line, 0) + 1
                continue
            ok, _ = validate_telemetry_payload(item)
            if not ok:
                remove_counts[line] = remove_counts.get(line, 0) + 1
                continue
            if sent >= max_batch:
                break
            if in_match_active or (is_in_match is not None and is_in_match()):
                break
            body = _encode_compact_json(item)
            if _post_json(telemetry_url, body, timeout=timeout, opener=opener):
                sent += 1
                remove_counts[line] = remove_counts.get(line, 0) + 1
            else:
                break

        if remove_counts:
            with _QUEUE_LOCK:
                current_lines = _read_queue_lines(target)
                remaining: list[str] = []
                for line in current_lines:
                    drop_n = remove_counts.get(line, 0)
                    if drop_n > 0:
                        remove_counts[line] = drop_n - 1
                        continue
                    remaining.append(line)
                if len(remaining) > QUEUE_MAX_ITEMS:
                    remaining = remaining[-QUEUE_MAX_ITEMS:]
                try:
                    _write_queue_lines_atomic(target, remaining)
                except OSError as exc:
                    EVO_LOGW("beta_telemetry", f"更新遥测离线队列失败 {exc}")
        return sent


def _extract_val_and_conf(row: Any) -> tuple[Any, float | None]:
    if isinstance(row, dict):
        return row.get("value"), row.get("score")
    return row, None


def _default_run_audit(job: dict[str, Any], engine: Any) -> dict[str, Any]:
    import crnn_main_bridge
    import ocr
    import summary_page

    frame = job["frame"]
    field_crops = job.get("field_crops")
    cfg = job["cfg"]
    crnn_results = job["crnn_results"] or {}
    match_seq = job["match_seq"]
    scope_fn = getattr(ocr, "caller_scope", None)
    ctx = scope_fn("lobby_audit") if callable(scope_fn) else contextlib.nullcontext()
    use_precropped = (
        isinstance(field_crops, dict)
        and getattr(summary_page.read_field, "__module__", "") == "summary_page"
    )

    audit_agree = 0
    audit_total = 0
    ab_diffs = {"diff_val": 0, "crnn_only": 0, "ocr_only": 0}
    fields = cfg.get("fields", {}) if isinstance(cfg, dict) else {}

    with ctx:
        for name, spec in fields.items():
            if name not in crnn_results:
                continue
            crnn_val, crnn_conf = _extract_val_and_conf(crnn_results[name])
            if use_precropped and name in field_crops:
                ocr_row = summary_page._read_piece(engine, field_crops[name], name, spec, cfg)
            elif frame is not None:
                ocr_row = summary_page.read_field(engine, frame, name, spec, cfg, False)
            else:
                continue
            ocr_val, ocr_conf = _extract_val_and_conf(ocr_row)
            audit_total += 1
            if crnn_val == ocr_val:
                audit_agree += 1
                continue
            if crnn_val is not None and ocr_val is None:
                ab_diffs["crnn_only"] += 1
            elif crnn_val is None and ocr_val is not None:
                ab_diffs["ocr_only"] += 1
            else:
                ab_diffs["diff_val"] += 1
            crnn_main_bridge.log_crnn_ab_diff(
                "lobby_audit", name, crnn_val, crnn_conf, ocr_val, ocr_conf
            )

    return {
        "match_seq": match_seq,
        "audit_agree": audit_agree,
        "audit_total": audit_total,
        "ab_diffs": ab_diffs,
    }


class PrimaryAuditRunner:
    """主模式大厅空闲单帧暗审控制器 仅保留一帧并即时卸载旧引擎"""

    def __init__(self, *, idle_seconds: float = 10.0, clock=time.monotonic):
        self._idle_seconds = float(idle_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = None

    @property
    def has_staged(self) -> bool:
        """返回当前是否存在待暗审的缓存帧"""
        with self._lock:
            return self._job is not None

    def stage(
        self,
        frame: Any,
        *,
        cfg: dict[str, Any],
        crnn_results: dict[str, Any],
        match_seq: int = 0,
        lang: str | None = None,
        bars: Any = None,
        res: Any = None,
        on_complete=None,
        clock=None,
    ) -> None:
        """暂存唯一一帧赛后总结微裁片供大厅空闲暗审使用"""
        now = (clock or self._clock)()
        res_results = dict(crnn_results) if crnn_results is not None else {}
        field_crops: dict[str, Any] | None = None
        staged_frame = frame
        if (
            frame is not None
            and hasattr(frame, "shape")
            and hasattr(frame, "ndim")
            and isinstance(cfg, dict)
            and "base_resolution" in cfg
            and isinstance(cfg.get("fields"), dict)
        ):
            try:
                import summary_page

                # 仅在未替换读取函数时预裁剪微裁片并释放整帧引用
                if getattr(summary_page.read_field, "__module__", "") == "summary_page":
                    import ocr

                    crops: dict[str, Any] = {}
                    for name, spec in cfg["fields"].items():
                        if name not in res_results or not isinstance(spec, dict) or "roi" not in spec:
                            continue
                        piece = ocr.crop(frame, spec["roi"], cfg, spec.get("anchor"))
                        if piece is not None:
                            crops[name] = piece.copy()
                    field_crops = crops
                    staged_frame = None
            except Exception:
                field_crops = None
                staged_frame = frame
        with self._lock:
            self._job = {
                "frame": staged_frame,
                "field_crops": field_crops,
                "cfg": cfg,
                "crnn_results": res_results,
                "match_seq": int(match_seq),
                "lang": lang,
                "bars": bars,
                "res": res,
                "on_complete": on_complete,
                "staged_at": now,
            }

    def cancel(self) -> bool:
        """进入对局时立即丢弃缓存帧并取消暗审"""
        with self._lock:
            had_job = self._job is not None
            if self._job is not None:
                self._job["frame"] = None
                self._job["field_crops"] = None
            self._job = None
            return had_job

    def maybe_run(
        self,
        *,
        in_match_active: bool,
        engine: Any,
        clock=None,
        idle_seconds: float | None = None,
        audit_fn=None,
    ) -> dict[str, Any] | None:
        """大厅空闲达到阈值后执行单帧暗审 并立即卸载引擎释放内存"""
        if in_match_active:
            self.cancel()
            return None
        now = (clock or self._clock)()
        wait_s = self._idle_seconds if idle_seconds is None else float(idle_seconds)
        with self._lock:
            if self._job is None:
                return None
            if now - self._job["staged_at"] < wait_s:
                return None
            job = self._job
            self._job = None

        on_complete = job.get("on_complete")
        result: dict[str, Any] | None = None
        try:
            runner = audit_fn if audit_fn is not None else _default_run_audit
            result = runner(job, engine)
        except Exception as exc:  # noqa: BLE001
            EVO_LOGW("beta_telemetry", f"暗审执行异常已跳过 {exc}")
            result = None
        finally:
            job["frame"] = None
            job["field_crops"] = None
            unload = getattr(engine, "unload", None)
            if callable(unload):
                unload()
        if result is not None and callable(on_complete):
            try:
                on_complete(result)
            except Exception as exc:  # noqa: BLE001
                # 回调异常不影响暗审释放流程
                EVO_LOGW("beta_telemetry", f"暗审完成回调异常 {exc}")
        return result
