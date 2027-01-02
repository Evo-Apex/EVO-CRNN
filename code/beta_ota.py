"""内测大厅空闲签到与签名模型权重热更器"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path

import beta_gate_config
import beta_http
import beta_pass
import beta_trial
from evo_log import EVO_LOGW
from paths import DATA_DIR

OTA_DIR = DATA_DIR / "models" / "evo_crnn_ota"
OTA_WEIGHTS_URL_PREFIX = "https://evo-beta.akare.space/beta/0.9.0b3/weights/"
MAX_OTA_BYTES_CAP = 1_048_576
MAX_META_BYTES = 64 * 1024
MAX_CHECKIN_BODY_BYTES = 2048
MAX_CHECKIN_RESP_BYTES = 256 * 1024
CHECKIN_INTERVAL_S = 900.0
MANUAL_SYNC_DEBOUNCE_S = 15.0
CHECKIN_TIMEOUT_S = 6.0
OTA_DOWNLOAD_TIMEOUT_S = 15.0
ACTIVE_INDEX_NAME = "ota_active.json"
WEIGHT_KINDS = ("crnn", "dart160")

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.onnx$")
_MODEL_ID_RE = re.compile(r"^(none|bundled|unknown|v[0-9]{1,2}(\.[0-9]{1,2}){0,2}(-[a-z0-9]{1,12}){0,3})$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_UTC_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$")
_SHA8_RE = re.compile(r"^(none|[0-9a-f]{8})$")
_HW_LABEL_RE = re.compile(r"^[A-Za-z0-9 ._()+/:,-]{1,64}$", re.ASCII)
_SYS_ALLOWED_KEYS = frozenset({"os_name", "gpu_name", "cpu_name", "cpu_cores", "ram_gb"})

_CHECKIN_ALLOWED_KEYS = frozenset({
    "version",
    "pass_issued_at",
    "tester_id",
    "config_rev",
    "state",
    "trial_done",
    "active_arm",
    "backend",
    "crnn_model",
    "dart160_model",
    "schema_ver",
    "mode",
    "mode_source",
    "manifest_source",
    "crnn_sha8",
    "dart160_sha8",
    "last_mem_mb",
    "last_match_ok",
    "sys",
})
_CHECKIN_REQUIRED_KEYS = frozenset({
    "version",
    "pass_issued_at",
    "tester_id",
    "config_rev",
    "state",
    "trial_done",
    "active_arm",
    "backend",
    "crnn_model",
    "dart160_model",
})
_CHECKIN_ENUMS = {
    "version": frozenset({"0.9.0b3"}),
    "state": frozenset({"startup", "lobby_idle", "post_match", "in_match", "offline", "unknown"}),
    "active_arm": frozenset({
        "crnn_primary_audit",
        "ocr_shadow",
        "crnn_primary",
        "off",
        "crnn_first",
        "ocr_first",
        "ongoing",
        "override",
        "unknown",
    }),
    "backend": frozenset({"cv2", "ort", "none", "unknown"}),
    "mode": frozenset({"primary_audit", "primary", "shadow", "off", "unknown"}),
    "mode_source": frozenset({"policy", "trial", "override", "env", "default", "unknown"}),
    "manifest_source": frozenset({"remote", "cache", "bundled", "grace", "unknown"}),
}

_HASH_CACHE_LOCK = threading.Lock()
_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def _is_hex64(value: object) -> bool:
    """判断是否六十四位小写十六进制字符串"""
    return isinstance(value, str) and bool(_HEX64_RE.fullmatch(value))


def _is_safe_model_id(value: object) -> bool:
    """判断模型标识是否符合遥测契约"""
    return isinstance(value, str) and len(value) <= 32 and bool(_MODEL_ID_RE.fullmatch(value))


def _normalize_model_id(value: object, default: str = "bundled") -> str:
    """将模型版本名规整为符合契约的短标识"""
    text = str(value or "").strip().lower()
    if _is_safe_model_id(text):
        return text
    cleaned = re.sub(r"[^a-z0-9.-]+", "-", text).strip("-")
    if cleaned and not cleaned.startswith("v") and cleaned[0].isdigit():
        cleaned = f"v{cleaned}"
    cleaned = cleaned[:32].rstrip("-")
    if _is_safe_model_id(cleaned):
        return cleaned
    return default


def _fallback_validate_checkin(payload: dict) -> bool:
    """契约模块未就绪时执行等价的严格签到字段校验"""
    if not isinstance(payload, dict):
        return False
    keys = set(payload.keys())
    if not _CHECKIN_REQUIRED_KEYS.issubset(keys) or not keys.issubset(_CHECKIN_ALLOWED_KEYS):
        return False
    for field_name, allowed in _CHECKIN_ENUMS.items():
        if field_name in payload and payload[field_name] not in allowed:
            return False
    if not isinstance(payload["pass_issued_at"], str) or not _UTC_ISO_RE.fullmatch(payload["pass_issued_at"]):
        return False
    if not isinstance(payload["tester_id"], str) or not _HEX16_RE.fullmatch(payload["tester_id"]):
        return False
    for int_field in ("config_rev", "trial_done"):
        val = payload[int_field]
        if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > 100000:
            return False
    if "schema_ver" in payload:
        sv = payload["schema_ver"]
        if isinstance(sv, bool) or not isinstance(sv, int) or sv != 1:
            return False
    for mid_field in ("crnn_model", "dart160_model"):
        if not _is_safe_model_id(payload[mid_field]):
            return False
    for sha_field in ("crnn_sha8", "dart160_sha8"):
        if sha_field in payload:
            sval = payload[sha_field]
            if not isinstance(sval, str) or not _SHA8_RE.fullmatch(sval):
                return False
    if "last_mem_mb" in payload and payload["last_mem_mb"] is not None:
        mem = payload["last_mem_mb"]
        if isinstance(mem, bool) or not isinstance(mem, (int, float)) or not math.isfinite(float(mem)):
            return False
        if float(mem) < 0.0 or float(mem) > 65536.0:
            return False
    if "last_match_ok" in payload and payload["last_match_ok"] is not None:
        if not isinstance(payload["last_match_ok"], bool):
            return False
    if "sys" in payload and payload["sys"] is not None:
        sys_obj = payload["sys"]
        if not isinstance(sys_obj, dict) or not set(sys_obj.keys()).issubset(_SYS_ALLOWED_KEYS):
            return False
        for str_key in ("os_name", "gpu_name", "cpu_name"):
            val = sys_obj.get(str_key)
            if val is not None and (not isinstance(val, str) or not _HW_LABEL_RE.fullmatch(val)):
                return False
        cores = sys_obj.get("cpu_cores")
        if cores is not None and (isinstance(cores, bool) or not isinstance(cores, int) or not (1 <= cores <= 256)):
            return False
        ram = sys_obj.get("ram_gb")
        if ram is not None and (isinstance(ram, bool) or not isinstance(ram, int) or not (1 <= ram <= 1024)):
            return False
    return True


def _validate_checkin_payload(payload: dict) -> bool:
    """校验签到载荷 优先委托遥测契约模块并失败关闭"""
    if not isinstance(payload, dict):
        return False
    try:
        import beta_telemetry_contract as contract_mod
    except ImportError:
        return _fallback_validate_checkin(payload)
    validator = getattr(contract_mod, "validate_checkin_payload", None)
    if validator is None:
        return _fallback_validate_checkin(payload)
    try:
        res = validator(payload)
    except Exception:
        return False
    if isinstance(res, tuple):
        return bool(res[0])
    return bool(res)


def _replace_with_retry(src: Path, dst: Path, *, attempts: int = 4, delay_s: float = 0.02) -> None:
    """Windows 短暂占用时重试原子替换"""
    for idx in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if idx + 1 >= attempts:
                raise
            time.sleep(delay_s)


def _replace_immutable(src: Path, dst: Path, expected_sha: str) -> None:
    """安装不可变哈希权重文件 已存在同哈希文件时跳过覆盖"""
    if dst.is_file() and _file_sha256_cached(dst) == expected_sha:
        _unlink_quiet(src)
        return
    try:
        _replace_with_retry(src, dst)
    except PermissionError:
        if dst.is_file() and _file_sha256_cached(dst) == expected_sha:
            _unlink_quiet(src)
            return
        raise


def _save_json_atomic(path: Path, data: dict) -> None:
    """原子写入 JSON 文件"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        _replace_with_retry(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _read_json_dict(path: Path) -> dict | None:
    """安全读取 JSON 对象文件"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _file_sha256_cached(path: Path) -> str | None:
    """按路径修改时间与大小缓存文件 SHA256 摘要"""
    try:
        st = path.stat()
    except OSError:
        return None
    key = (os.path.normcase(str(path)), st.st_mtime_ns, st.st_size)
    with _HASH_CACHE_LOCK:
        cached = _HASH_CACHE.get(key)
        if cached is not None:
            return cached
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None
    with _HASH_CACHE_LOCK:
        if len(_HASH_CACHE) > 64:
            _HASH_CACHE.clear()
        _HASH_CACHE[key] = digest
    return digest


def _default_urlopen(req: urllib.request.Request, *, timeout: float):
    """默认 HTTPS 打开器 复用内测多地址故障转移"""
    return beta_http.urlopen(req, timeout=timeout, max_total_timeout=timeout)


def post_checkin(
    payload: dict,
    *,
    checkin_url: str,
    in_match_active: bool = False,
    cache_path: Path | None = None,
    pubkey_b64: str | None = None,
    expected_version: str | None = None,
    current_rev: int = 0,
    opener=None,
) -> tuple[bool, beta_pass.VerifiedManifest | None]:
    """大厅空闲异步签到 并在返回更高版本签名清单时原子更新缓存"""
    if not beta_pass.is_gate_enabled() or in_match_active:
        return False, None
    if not beta_trial.is_allowed_beta_url(checkin_url):
        return False, None
    if not _validate_checkin_payload(payload):
        return False, None
    try:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        return False, None
    if len(body) > MAX_CHECKIN_BODY_BYTES:
        return False, None

    version = beta_gate_config.BETA_TARGET_VERSION if expected_version is None else expected_version
    pubkey = beta_gate_config.BETA_PUBLIC_KEY_B64 if pubkey_b64 is None else pubkey_b64
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": f"Evo/{version}",
        "Cache-Control": "no-cache",
    }
    req = urllib.request.Request(checkin_url, data=body, method="POST", headers=headers)
    open_fn = opener or _default_urlopen
    try:
        with open_fn(req, timeout=CHECKIN_TIMEOUT_S) as resp:
            raw_bytes = resp.read(MAX_CHECKIN_RESP_BYTES + 1)
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False, None
    if len(raw_bytes) > MAX_CHECKIN_RESP_BYTES:
        return True, None
    if not raw_bytes:
        return True, None
    try:
        resp_data = json.loads(raw_bytes.decode("utf-8"))
    except ValueError:
        return True, None
    if not isinstance(resp_data, dict):
        return True, None

    candidate = None
    if "payload" in resp_data and "signature" in resp_data:
        candidate = resp_data
    elif isinstance(resp_data.get("manifest"), dict):
        candidate = resp_data["manifest"]
    if candidate is None:
        return True, None

    manifest, _ = beta_pass.verify_manifest(candidate, pubkey, version, source="remote")
    if manifest is None or manifest.config_rev <= int(current_rev):
        return True, None

    target_cache = Path(cache_path) if cache_path is not None else beta_pass.REMOTE_CACHE_PATH
    existing_raw = _read_json_dict(target_cache)
    if existing_raw is not None:
        existing_manifest, _ = beta_pass.verify_manifest(existing_raw, pubkey, version, source="cache")
        if existing_manifest is not None and (existing_manifest.config_rev, existing_manifest.issued_ts) > (
            manifest.config_rev,
            manifest.issued_ts,
        ):
            return True, None
    try:
        _save_json_atomic(target_cache, manifest.raw)
    except OSError as exc:
        EVO_LOGW("beta_ota", f"写入签到清单缓存失败 {exc}")
        return True, None
    return True, manifest


class CheckinScheduler:
    """后台守护线程调度启动 结算回大厅与周期空闲签到"""

    def __init__(
        self,
        payload_builder: Callable[[str], dict | None],
        url_provider: Callable[[], str],
        *,
        on_manifest: Callable[[beta_pass.VerifiedManifest], None] | None = None,
        is_in_match: Callable[[], bool] | None = None,
        current_rev_provider: Callable[[], int] | None = None,
        interval_s: float = CHECKIN_INTERVAL_S,
        checkin_fn=None,
    ) -> None:
        self._payload_builder = payload_builder
        self._url_provider = url_provider
        self._on_manifest = on_manifest
        self._is_in_match = is_in_match or (lambda: False)
        self._current_rev_provider = current_rev_provider or (lambda: 0)
        self._interval_s = max(beta_trial.MIN_CHECKIN_INTERVAL_S, min(beta_trial.MAX_CHECKIN_INTERVAL_S, float(interval_s)))
        self._checkin_fn = checkin_fn or post_checkin
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._inflight_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._last_manual_ts = -1e9
        self._thread: threading.Thread | None = None

    def set_interval(self, seconds: float) -> float:
        """动态更新空闲签到间隔并唤醒等待循环"""
        clamped = beta_trial._clamp_checkin_interval(seconds, CHECKIN_INTERVAL_S)
        with self._state_lock:
            changed = clamped != self._interval_s
            self._interval_s = clamped
        if changed:
            self._wake_event.set()
        return clamped

    def start(self) -> None:
        """启动周期空闲签到后台线程"""
        if not beta_pass.is_gate_enabled():
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._wake_event.clear()
        self._thread = threading.Thread(target=self._loop, name="evo-beta-checkin", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """通知后台签到线程停止"""
        self._stop_event.set()
        self._wake_event.set()

    def _run_once(self, state: str) -> None:
        """执行单次非阻塞门控签到"""
        if not beta_pass.is_gate_enabled() or self._is_in_match():
            return
        if not self._inflight_lock.acquire(blocking=False):
            return
        try:
            if not beta_pass.is_gate_enabled() or self._is_in_match():
                return
            url = self._url_provider()
            if not url or not beta_trial.is_allowed_beta_url(url):
                return
            payload = self._payload_builder(state)
            if not isinstance(payload, dict):
                return
            ok, manifest = self._checkin_fn(
                payload,
                checkin_url=url,
                in_match_active=bool(self._is_in_match()),
                current_rev=int(self._current_rev_provider()),
            )
            if ok and manifest is not None and self._on_manifest is not None:
                self._on_manifest(manifest)
        except Exception as exc:
            EVO_LOGW("beta_ota", f"后台签到异常 {exc}")
        finally:
            self._inflight_lock.release()

    def trigger_async(self, state: str = "lobby_idle") -> None:
        """在后台守护线程立即触发一次签到"""
        if not beta_pass.is_gate_enabled() or self._is_in_match():
            return
        t = threading.Thread(target=self._run_once, args=(state,), name="evo-beta-checkin-once", daemon=True)
        t.start()

    def trigger_manual_sync(self, *, debounce_s: float = MANUAL_SYNC_DEBOUNCE_S, clock=time.monotonic) -> bool:
        """门禁启用且非局内时按防抖间隔立即触发一次签到"""
        if not beta_pass.is_gate_enabled() or self._is_in_match():
            return False
        min_gap = max(MANUAL_SYNC_DEBOUNCE_S, float(debounce_s))
        now = float(clock())
        with self._state_lock:
            if now - self._last_manual_ts < min_gap:
                return False
            self._last_manual_ts = now
        self.trigger_async("lobby_idle")
        return True

    def _loop(self) -> None:
        """定期在空闲时执行签到"""
        self._run_once("startup")
        while not self._stop_event.is_set():
            with self._state_lock:
                wait_s = self._interval_s
            self._wake_event.clear()
            if self._wake_event.wait(wait_s):
                continue
            if not self._stop_event.is_set():
                self._run_once("lobby_idle")


def _safe_weight_filename(kind: str, url: str, sha256_hex: str) -> str:
    """从地址提取带哈希后缀的安全模型文件名"""
    sha12 = sha256_hex[:12].lower()
    suffix = f"_{sha12}.onnx"
    parsed = urllib.parse.urlsplit(url)
    name = Path(parsed.path).name
    if _SAFE_NAME_RE.fullmatch(name) and ".." not in name:
        if name.endswith(suffix) and len(name) <= 100:
            return name
        stem = name[:-5][:80].rstrip("._-")
        if stem:
            candidate = f"{stem}{suffix}"
            if _SAFE_NAME_RE.fullmatch(candidate) and ".." not in candidate:
                return candidate
    return f"{kind}_{sha12}.onnx"


def _read_url_bytes(url: str, max_bytes: int, *, timeout: float = OTA_DOWNLOAD_TIMEOUT_S, opener=None) -> bytes | None:
    """按严格字节上限读取远程文件"""
    if max_bytes <= 0:
        return None
    headers = {
        "User-Agent": f"Evo/{beta_gate_config.BETA_TARGET_VERSION}",
        "Cache-Control": "no-cache",
    }
    req = urllib.request.Request(url, method="GET", headers=headers)
    open_fn = opener or _default_urlopen
    try:
        with open_fn(req, timeout=timeout) as resp:
            data = resp.read(max_bytes + 1)
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return None
    if not data or len(data) > max_bytes:
        return None
    return data


def _dry_run_onnx(kind: str, onnx_path: Path, meta: dict) -> bool:
    """延迟导入视觉库并执行一次最小形状前向干跑"""
    try:
        import cv2
        import numpy as np

        raw = onnx_path.read_bytes()
        net = cv2.dnn.readNetFromONNX(np.frombuffer(raw, dtype=np.uint8))
        if kind == "dart160":
            dummy = np.zeros((1, 6, 160, 160), dtype=np.float32)
        else:
            mode = str(meta.get("input_mode") or "1ch_bg_dist_zpad")
            ch = 2 if mode.startswith("2ch") else 1
            raw_h = meta.get("input_height", 32)
            raw_w = meta.get("input_width", 64)
            if isinstance(raw_h, bool) or isinstance(raw_w, bool):
                return False
            h = int(raw_h)
            w = int(raw_w)
            if h < 1 or h > 512 or w < 1 or w > 512:
                return False
            dummy = np.zeros((1, ch, h, w), dtype=np.float32)
        net.setInput(dummy)
        out = net.forward()
        return out is not None and getattr(out, "size", 0) > 0
    except Exception:
        return False


def _unlink_quiet(path: Path) -> None:
    """静默删除临时文件"""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def merge_effective_weights(policy: dict | None, tester_id: str) -> dict:
    """合并全局权重与单人灰度权重 保留显式置空回退指令"""
    if not isinstance(policy, dict):
        return {}
    base = policy.get("weights")
    merged = dict(base) if isinstance(base, dict) else {}
    overrides = policy.get("tester_overrides")
    if tester_id and isinstance(overrides, dict):
        ov = overrides.get(tester_id)
        if isinstance(ov, dict) and isinstance(ov.get("weights"), dict):
            merged.update(ov["weights"])
    return merged


def _invalidate_weight_singleton(kind: str) -> None:
    """按需清理已加载的模型单例 不触发重型模块急导入"""
    if kind == "crnn":
        mod = sys.modules.get("crnn_runtime")
        reset_fn = getattr(mod, "reset_shared_crnn_inferencer", None) if mod is not None else None
        if callable(reset_fn):
            reset_fn()
    elif kind == "dart160":
        mod = sys.modules.get("replay_teammates")
        reset_fn = getattr(mod, "reset_teammate_dart160_cache", None) if mod is not None else None
        if callable(reset_fn):
            reset_fn()


def sync_signed_weights(
    weights_policy: dict,
    *,
    in_match_active: bool = False,
    is_in_match: Callable[[], bool] | None = None,
    ota_dir: Path | None = None,
    opener=None,
    dry_run_fn=None,
) -> dict[str, Path]:
    """大厅空闲按签名清单五步校验并原子热更模型权重"""
    def _match_busy() -> bool:
        return bool(in_match_active or (is_in_match is not None and is_in_match()))

    if not beta_pass.is_gate_enabled() or _match_busy() or not isinstance(weights_policy, dict):
        return {}

    target_dir = Path(ota_dir) if ota_dir is not None else OTA_DIR
    index_path = target_dir / ACTIVE_INDEX_NAME
    active = _read_json_dict(index_path) or {}
    updated: dict[str, Path] = {}
    runner = dry_run_fn or _dry_run_onnx

    for kind in WEIGHT_KINDS:
        if _match_busy():
            break
        if kind not in weights_policy:
            continue
        spec = weights_policy.get(kind)
        if spec is None or (isinstance(spec, str) and spec.strip().lower() == "bundled"):
            # 显式置空或指定内置时清除对应热更覆盖并回退随包权重
            latest = _read_json_dict(index_path) or {}
            active = latest
            if kind in latest:
                latest.pop(kind, None)
                try:
                    _save_json_atomic(index_path, latest)
                    _invalidate_weight_singleton(kind)
                except OSError as exc:
                    EVO_LOGW("beta_ota", f"清除热更权重索引失败 {kind} {exc}")
            continue
        if not isinstance(spec, dict):
            continue
        url = spec.get("url")
        meta_url = spec.get("meta_url")
        sha256 = spec.get("sha256")
        meta_sha256 = spec.get("meta_sha256")
        if not isinstance(url, str) or not url.startswith(OTA_WEIGHTS_URL_PREFIX):
            continue
        if not isinstance(meta_url, str) or not meta_url.startswith(OTA_WEIGHTS_URL_PREFIX):
            continue
        if not beta_trial.is_allowed_beta_url(url, subprefix="weights/"):
            continue
        if not beta_trial.is_allowed_beta_url(meta_url, subprefix="weights/"):
            continue
        if not _is_hex64(sha256) or not _is_hex64(meta_sha256):
            continue

        raw_max = spec.get("max_bytes", MAX_OTA_BYTES_CAP)
        if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max <= 0:
            continue
        limit = min(raw_max, MAX_OTA_BYTES_CAP)

        cur = active.get(kind)
        if isinstance(cur, dict) and cur.get("sha256") == sha256 and cur.get("meta_sha256") == meta_sha256:
            cur_name = cur.get("filename")
            if isinstance(cur_name, str) and _SAFE_NAME_RE.fullmatch(cur_name):
                cur_path = target_dir / cur_name
                if cur_path.is_file() and _file_sha256_cached(cur_path) == sha256:
                    continue

        if _match_busy():
            break
        onnx_bytes = _read_url_bytes(url, limit, opener=opener)
        if onnx_bytes is None:
            continue
        if _match_busy():
            break
        meta_limit = min(limit, MAX_META_BYTES)
        meta_bytes = _read_url_bytes(meta_url, meta_limit, opener=opener)
        if meta_bytes is None:
            continue

        if hashlib.sha256(onnx_bytes).hexdigest() != sha256:
            continue
        if hashlib.sha256(meta_bytes).hexdigest() != meta_sha256:
            continue
        try:
            meta_obj = json.loads(meta_bytes.decode("utf-8"))
        except ValueError:
            continue
        if not isinstance(meta_obj, dict):
            continue

        filename = _safe_weight_filename(kind, url, sha256)
        meta_filename = f"{filename}.meta.json"
        token = uuid.uuid4().hex[:8]
        tmp_onnx = target_dir / f".{filename}.{os.getpid()}.{token}.tmp"
        tmp_meta = target_dir / f".{meta_filename}.{os.getpid()}.{token}.tmp"
        final_onnx = target_dir / filename
        final_meta = target_dir / meta_filename
        try:
            if _match_busy():
                break
            target_dir.mkdir(parents=True, exist_ok=True)
            tmp_onnx.write_bytes(onnx_bytes)
            tmp_meta.write_bytes(meta_bytes)
            if not runner(kind, tmp_onnx, meta_obj):
                _unlink_quiet(tmp_onnx)
                _unlink_quiet(tmp_meta)
                continue
            _replace_immutable(tmp_meta, final_meta, meta_sha256)
            _replace_immutable(tmp_onnx, final_onnx, sha256)
            latest = _read_json_dict(index_path) or {}
            model_id = _normalize_model_id(spec.get("id") or meta_obj.get("release_version"), default="bundled")
            latest[kind] = {
                "id": model_id,
                "filename": filename,
                "sha256": sha256,
                "meta_sha256": meta_sha256,
            }
            active = latest
            _save_json_atomic(index_path, latest)
            updated[kind] = final_onnx
            _invalidate_weight_singleton(kind)
        except Exception as exc:
            _unlink_quiet(tmp_onnx)
            _unlink_quiet(tmp_meta)
            EVO_LOGW("beta_ota", f"热更权重校验失败 {kind} {exc}")
            continue

    return updated


def active_weight_path(kind: str, *, ota_dir: Path | None = None) -> Path | None:
    """返回已校验生效的热更权重文件路径"""
    if not beta_pass.is_gate_enabled():
        return None
    target_dir = Path(ota_dir) if ota_dir is not None else OTA_DIR
    active = _read_json_dict(target_dir / ACTIVE_INDEX_NAME)
    if not active:
        return None
    entry = active.get(kind)
    if not isinstance(entry, dict):
        return None
    filename = entry.get("filename")
    expected_sha = entry.get("sha256")
    expected_meta_sha = entry.get("meta_sha256")
    if not isinstance(filename, str) or not _SAFE_NAME_RE.fullmatch(filename):
        return None
    if not _is_hex64(expected_sha) or not _is_hex64(expected_meta_sha):
        return None
    path = target_dir / filename
    if not path.is_file():
        return None
    if _file_sha256_cached(path) != expected_sha:
        return None
    meta_path = target_dir / f"{filename}.meta.json"
    if not meta_path.is_file() or _file_sha256_cached(meta_path) != expected_meta_sha:
        return None
    return path


def active_weight_info(
    kind: str,
    *,
    ota_dir: Path | None = None,
    fallback_path: Path | None = None,
) -> tuple[str, str]:
    """返回符合契约的模型标识与八位哈希摘要"""
    if beta_pass.is_gate_enabled():
        target_dir = Path(ota_dir) if ota_dir is not None else OTA_DIR
        active = _read_json_dict(target_dir / ACTIVE_INDEX_NAME) or {}
        entry = active.get(kind)
        if isinstance(entry, dict):
            path = active_weight_path(kind, ota_dir=target_dir)
            if path is not None:
                model_id = _normalize_model_id(entry.get("id"), default="bundled")
                sha8 = str(entry.get("sha256") or "")[:8]
                return model_id, sha8 if _SHA8_RE.fullmatch(sha8) else "none"

    if fallback_path is not None:
        fb = Path(fallback_path)
        if fb.is_file():
            digest = _file_sha256_cached(fb)
            sha8 = digest[:8] if digest else "none"
            meta = _read_json_dict(fb.with_suffix(fb.suffix + ".meta.json"))
            if meta is None and fb.name.endswith("_fp16.onnx"):
                meta = _read_json_dict(fb.with_name(fb.name.replace("_fp16.onnx", ".onnx.meta.json")))
            elif meta is None and fb.name.endswith("_fp16w32.onnx"):
                meta = _read_json_dict(fb.with_name(fb.name.replace("_fp16w32.onnx", ".onnx.meta.json")))
            meta = meta or {}
            raw_id = meta.get("release_version")
            model_id = _normalize_model_id(raw_id, default="bundled") if raw_id else "bundled"
            return model_id, sha8

    return "none", "none"
