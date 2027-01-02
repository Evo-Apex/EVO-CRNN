"""识别诊断与四层结构化日志工具 顶层仅依赖标准库"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

AB_CROPS_WHITELIST: frozenset[str] = frozenset(
    {
        "squads_left",
        "kills",
        "assists",
        "participation",
        "damage",
        "rp_delta",
        "placement",
        "squad_kills",
        "kda",
        "survival_time",
        "revives",
        "respawns",
        "left_kda",
        "left_damage",
        "left_survival_time",
        "left_revives",
        "left_respawns",
        "right_kda",
        "right_damage",
        "right_survival_time",
        "right_revives",
        "right_respawns",
        "rp_shown",
        "combat_total",
        "bonus_total",
        "placement_total",
        "entry_fee",
        "xp_progress",
    }
)
AB_CROPS_MAX_FILES = 150
AB_CROPS_MAX_BYTES = 250 * 1024

GATE_SKIP_REASONS: tuple[str, ...] = (
    "low_contrast",
    "no_prefix",
    "occluded_overlay",
    "empty_teammate_slot",
    "edge_clipped",
    "sliding",
    "placement_sliding",
    "other",
)
OCR_CALLERS: tuple[str, ...] = (
    "hud",
    "summary",
    "teammates",
    "xp_rp",
    "xp_detail",
    "mode_banner",
    "lobby_audit",
    "other",
)
_AB_DIFF_KINDS: dict[str, str] = {
    "DIFF_VAL": "diff_val",
    "CRNN_ONLY": "crnn_only",
    "OCR_ONLY": "ocr_only",
    "diff_val": "diff_val",
    "crnn_only": "crnn_only",
    "ocr_only": "ocr_only",
}
OVERLAY_PROCESS_MAP: dict[str, str] = {
    "outplayed.exe": "outplayed",
    "overwolf.exe": "overwolf",
    "discord.exe": "discord",
    "rtss.exe": "rtss",
    "rtsshooksloader64.exe": "rtss",
    "msiafterburner.exe": "msiafterburner",
    "nvidia overlay.exe": "nvidia_overlay",
    "nvidia share.exe": "nvidia_overlay",
    "nvsphelper64.exe": "nvidia_overlay",
    "gamebar.exe": "gamebar",
    "obs64.exe": "obs64",
    "medal.exe": "medal",
    "medalencoder.exe": "medal",
    "wallpaper32.exe": "wallpaper_engine",
    "wallpaper64.exe": "wallpaper_engine",
    "gameoverlayui.exe": "steam_overlay",
    "gameoverlayui64.exe": "steam_overlay",
}

_AB_CROP_LOCK = threading.Lock()
_AB_DIR_STATE: dict[str, dict[str, Any]] = {}
_AB_DIR_CACHE_LIMIT = 32
_AB_CROP_NAME_RE = re.compile(r"^([a-z_]+)_m(\d+)_(\d+)\.png$")
_MAX_INFER_SAMPLES = 4096
_CALLER_LOCAL = threading.local()


def is_ab_crop_allowed(field: str) -> bool:
    """判断字段是否处于纯数字微裁片物理白名单"""
    return isinstance(field, str) and field in AB_CROPS_WHITELIST


def is_ab_crop_filename_allowed(filename: str) -> bool:
    """校验微裁片文件名格式及白名单前缀"""
    if not isinstance(filename, str):
        return False
    m = _AB_CROP_NAME_RE.fullmatch(filename)
    return bool(m and m.group(1) in AB_CROPS_WHITELIST)


def default_ab_crops_dir() -> Path:
    """返回默认微裁片目录路径"""
    from paths import LOG_DIR

    return Path(LOG_DIR) / "ab_crops"


def _load_ab_dir_state(target_dir: Path, dir_id: tuple[int, int]) -> dict[str, Any]:
    files: dict[str, tuple[int, int]] = {}
    max_counter = 0
    total_bytes = 0
    try:
        with os.scandir(target_dir) as it:
            for entry in it:
                name = entry.name
                if not name.endswith(".png"):
                    continue
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                files[name] = (st.st_mtime_ns, st.st_size)
                total_bytes += st.st_size
                m = _AB_CROP_NAME_RE.fullmatch(name)
                if m:
                    cnt = int(m.group(3))
                    if cnt > max_counter:
                        max_counter = cnt
    except OSError:
        pass
    return {
        "dir_id": dir_id,
        "max_counter": max_counter,
        "files": files,
        "total_bytes": total_bytes,
    }


def _prune_ab_crops_cached(target_dir: Path, state: dict[str, Any]) -> None:
    files: dict[str, tuple[int, int]] = state["files"]
    total_bytes: int = state["total_bytes"]
    if len(files) <= AB_CROPS_MAX_FILES and total_bytes <= AB_CROPS_MAX_BYTES:
        return
    ordered = sorted(files.items(), key=lambda kv: (kv[1][0], kv[0]))
    resync = False
    for name, (_mtime_ns, size) in ordered:
        if len(files) <= AB_CROPS_MAX_FILES and total_bytes <= AB_CROPS_MAX_BYTES:
            break
        try:
            (target_dir / name).unlink()
            del files[name]
            total_bytes -= size
        except FileNotFoundError:
            del files[name]
            total_bytes -= size
            resync = True
        except OSError:
            continue
    state["total_bytes"] = max(0, total_bytes)
    if resync:
        fresh = _load_ab_dir_state(target_dir, state["dir_id"])
        state["files"] = fresh["files"]
        state["total_bytes"] = fresh["total_bytes"]
        state["max_counter"] = max(state["max_counter"], fresh["max_counter"])


def save_ab_crop(
    field: str,
    crop_bgr: Any,
    *,
    match_seq: int = 0,
    kind: str = "DIFF_VAL",
    crops_dir: Path | None = None,
    enabled: bool = True,
) -> str | None:
    """按白名单原子保存纯数字微裁片并执行环形容量裁剪"""
    del kind
    if not enabled or not is_ab_crop_allowed(field) or crop_bgr is None:
        return None
    if getattr(crop_bgr, "size", 0) <= 0:
        return None
    try:
        import cv2

        ok, buf = cv2.imencode(".png", crop_bgr)
        if not ok:
            return None
        payload = buf.tobytes()
    except Exception:
        return None
    if not payload or len(payload) > AB_CROPS_MAX_BYTES:
        return None
    try:
        target_dir = Path(crops_dir) if crops_dir is not None else default_ab_crops_dir()
    except Exception:
        return None
    seq = max(0, int(match_seq)) if not isinstance(match_seq, bool) else 0
    dir_key = os.path.normcase(str(target_dir))
    with _AB_CROP_LOCK:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            dst = os.stat(target_dir)
            dir_id = (dst.st_dev, dst.st_ino)
            state = _AB_DIR_STATE.get(dir_key)
            if state is None or state["dir_id"] != dir_id:
                if len(_AB_DIR_STATE) >= _AB_DIR_CACHE_LIMIT:
                    _AB_DIR_STATE.clear()
                state = _load_ab_dir_state(target_dir, dir_id)
                _AB_DIR_STATE[dir_key] = state
            state["max_counter"] += 1
            filename = f"{field}_m{seq}_{state['max_counter']}.png"
            final_path = target_dir / filename
            tmp_path = target_dir / f".{filename}.tmp"
            tmp_path.write_bytes(payload)
            os.replace(tmp_path, final_path)
            try:
                st = final_path.stat()
                mtime_ns = st.st_mtime_ns
                size = st.st_size
            except OSError:
                mtime_ns = time.time_ns()
                size = len(payload)
            prev = state["files"].get(filename)
            if prev is not None:
                state["total_bytes"] -= prev[1]
            state["files"][filename] = (mtime_ns, size)
            state["total_bytes"] += size
            _prune_ab_crops_cached(target_dir, state)
            return filename
        except OSError:
            return None


def _norm_reason(reason: str | None) -> str:
    val = str(reason or "").strip().lower()
    return val if val in GATE_SKIP_REASONS else "other"


def _norm_caller(caller: str | None) -> str:
    val = str(caller or "").strip().lower()
    return val if val in OCR_CALLERS else "other"


@contextlib.contextmanager
def caller_scope(caller: str):
    """标注当前线程调用文字识别引擎的来源"""
    norm = _norm_caller(caller)
    ocr_mod = sys.modules.get("ocr")
    ocr_fn = getattr(ocr_mod, "caller_scope", None) if ocr_mod is not None else None
    stack = getattr(_CALLER_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _CALLER_LOCAL.stack = stack
    stack.append(norm)
    try:
        if callable(ocr_fn):
            with ocr_fn(norm):
                yield
        else:
            yield
    finally:
        stack.pop()


def current_caller() -> str:
    """获取当前线程最近的识别调用来源"""
    stack = getattr(_CALLER_LOCAL, "stack", None)
    if stack:
        return stack[-1]
    return "other"


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 2)
    idx = (len(sorted_vals) - 1) * pct
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(sorted_vals[lo]), 2)
    frac = idx - lo
    return round(float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac), 2)


class MatchDiagnostics:
    """线程安全的单局识别指标统计容器"""

    def __init__(self, match_seq: int = 0) -> None:
        self._lock = threading.Lock()
        self.match_seq = 0
        self._attempted = 0
        self._accepted = 0
        self._gate_skipped = 0
        self._gate_skipped_by_reason: dict[str, int] = {k: 0 for k in GATE_SKIP_REASONS}
        self._low_conf = 0
        self._algebra_fail = 0
        self._ocr_fallback = 0
        self._ocr_calls_by_caller: dict[str, int] = {k: 0 for k in OCR_CALLERS}
        self._infer_ms: list[float] = []
        self._audit_agree = 0
        self._audit_total = 0
        self._ab_diffs: dict[str, int] = {"diff_val": 0, "crnn_only": 0, "ocr_only": 0}
        self.reset_match(match_seq)

    def reset_match(self, match_seq: int = 0) -> None:
        """重置当前对局的诊断计数器"""
        with self._lock:
            self.match_seq = max(0, int(match_seq)) if not isinstance(match_seq, bool) else 0
            self._attempted = 0
            self._accepted = 0
            self._gate_skipped = 0
            self._gate_skipped_by_reason = {k: 0 for k in GATE_SKIP_REASONS}
            self._low_conf = 0
            self._algebra_fail = 0
            self._ocr_fallback = 0
            self._ocr_calls_by_caller = {k: 0 for k in OCR_CALLERS}
            self._infer_ms = []
            self._audit_agree = 0
            self._audit_total = 0
            self._ab_diffs = {"diff_val": 0, "crnn_only": 0, "ocr_only": 0}

    def note_attempt(self, n: int = 1) -> None:
        inc = max(0, int(n))
        with self._lock:
            self._attempted += inc

    def note_accepted(self, n: int = 1) -> None:
        inc = max(0, int(n))
        with self._lock:
            self._accepted += inc

    def note_gate_skipped(self, reason: str, n: int = 1) -> None:
        inc = max(0, int(n))
        norm = _norm_reason(reason)
        with self._lock:
            self._gate_skipped += inc
            self._gate_skipped_by_reason[norm] += inc

    def note_low_conf(self, n: int = 1) -> None:
        inc = max(0, int(n))
        with self._lock:
            self._low_conf += inc

    def note_algebra_fail(self, n: int = 1) -> None:
        inc = max(0, int(n))
        with self._lock:
            self._algebra_fail += inc

    def note_ocr_fallback(self, n: int = 1) -> None:
        inc = max(0, int(n))
        with self._lock:
            self._ocr_fallback += inc

    def note_ocr_call(self, caller: str | None = None, n: int = 1) -> None:
        inc = max(0, int(n))
        norm = _norm_caller(current_caller() if caller is None else caller)
        with self._lock:
            self._ocr_calls_by_caller[norm] += inc

    def note_infer_ms(self, ms: float) -> None:
        try:
            val = float(ms)
        except (TypeError, ValueError):
            return
        if not math.isfinite(val) or val < 0.0:
            return
        with self._lock:
            if len(self._infer_ms) < _MAX_INFER_SAMPLES:
                self._infer_ms.append(val)

    def note_audit(self, agree: int, total: int) -> None:
        with self._lock:
            self._audit_agree += max(0, int(agree))
            self._audit_total += max(0, int(total))

    def note_ab_diff(self, kind: str) -> None:
        key = _AB_DIFF_KINDS.get(str(kind or ""), "diff_val")
        with self._lock:
            self._ab_diffs[key] += 1

    def snapshot_crnn(
        self,
        ocr_calls_total: int | None = None,
        ocr_calls_by_caller: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """导出符合遥测契约的识别指标快照"""
        with self._lock:
            sorted_ms = sorted(self._infer_ms)
            p50 = _percentile(sorted_ms, 0.50)
            p95 = _percentile(sorted_ms, 0.95)
            caller_map = {k: 0 for k in OCR_CALLERS}
            src_callers = ocr_calls_by_caller if isinstance(ocr_calls_by_caller, dict) else self._ocr_calls_by_caller
            for raw_k, raw_v in src_callers.items():
                key = _norm_caller(raw_k)
                caller_map[key] += max(0, int(raw_v))
            caller_sum = sum(caller_map.values())
            if ocr_calls_total is None:
                total_calls = caller_sum
            else:
                total_calls = max(0, int(ocr_calls_total))
                if total_calls > caller_sum:
                    caller_map["other"] += total_calls - caller_sum
            return {
                "attempted": self._attempted,
                "accepted": self._accepted,
                "gate_skipped": self._gate_skipped,
                "gate_skipped_by_reason": dict(self._gate_skipped_by_reason),
                "low_conf": self._low_conf,
                "algebra_fail": self._algebra_fail,
                "ocr_fallback": self._ocr_fallback,
                "ocr_calls_total": total_calls,
                "ocr_calls_by_caller": caller_map,
                "infer_p50_ms": p50,
                "infer_p95_ms": p95,
                "audit_agree": self._audit_agree,
                "audit_total": self._audit_total,
                "ab_diffs": dict(self._ab_diffs),
            }


_CURRENT_DIAG = MatchDiagnostics()


def current_diagnostics() -> MatchDiagnostics:
    """获取当前进程级对局诊断对象"""
    return _CURRENT_DIAG


def _emit_json(tag: str, data: dict[str, Any]) -> bool:
    try:
        from evo_log import EVO_LOGI

        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        EVO_LOGI(tag, payload)
        return True
    except Exception:
        return False


def emit_crnn_init(data: dict[str, Any]) -> bool:
    """输出单行启动环境指纹日志"""
    return _emit_json("crnn_init", data)


def emit_crnn_match(data: dict[str, Any]) -> bool:
    """输出单行对局识别总账日志"""
    return _emit_json("crnn_match", data)


def emit_replay_match(data: dict[str, Any]) -> bool:
    """输出单行赛后复盘总账日志"""
    return _emit_json("replay_match", data)


def emit_mem_match(data: dict[str, Any]) -> bool:
    """输出单行对局内存总账日志"""
    return _emit_json("mem_match", data)


def detect_active_overlays(proc_names: list[str] | tuple[str, ...] | set[str] | None = None) -> list[str]:
    """检测运行中的常见覆盖层并归一化为契约枚举名"""
    if proc_names is None:
        try:
            import process_info

            procs = process_info.snapshot()
            proc_names = [proc.name for proc in procs.values()]
        except Exception:
            return []
    found: set[str] = set()
    for raw in proc_names:
        norm = str(raw or "").strip().lower()
        mapped = OVERLAY_PROCESS_MAP.get(norm)
        if mapped:
            found.add(mapped)
    return sorted(found)
