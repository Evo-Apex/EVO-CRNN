"""内测云控策略解析与三加三交叉试验状态机"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.parse
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from paths import DB_PATH

BETA_HOST = "evo-beta.akare.space"
BETA_ORIGIN_PREFIX = "https://evo-beta.akare.space/beta/0.9.0b3/"
TRIAL_STATE_PATH = DB_PATH.parent / "beta_trial_state.json"
MIN_VALID_MATCH_SECONDS = 60.0
DEFAULT_CRNN_MATCHES = 3
DEFAULT_OCR_MATCHES = 3
MIN_CHECKIN_INTERVAL_S = 120.0
MAX_CHECKIN_INTERVAL_S = 3600.0
DEFAULT_CHECKIN_INTERVAL_S = 900.0
ENV_MAIN_CRNN = "EVO_MAIN_CRNN"

_VALID_MODES = ("primary_audit", "primary", "shadow", "off")
_VALID_BACKENDS = ("cv2", "ort")
_VALID_MATE_DETECTORS = ("dart160_v2", "heatmap_p2", "pure_cv")
_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:(a|alpha|b|beta|rc)(\d*))?$", re.IGNORECASE)
_STAGE_RANK = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "rc": 2, "": 3}
_OFF_ENV_VALUES = frozenset({"off", "0", "false", "no", "disable", "disabled"})
_CRNN_ARMS = frozenset({"crnn_primary_audit", "crnn_primary", "primary_audit", "primary"})
_OCR_ARMS = frozenset({"ocr_shadow", "shadow"})


def _is_hex16(value: object) -> bool:
    """判断是否十六位小写十六进制字符串"""
    return isinstance(value, str) and len(value) == 16 and all(c in "0123456789abcdef" for c in value)


def _norm_hex16(value: object) -> str:
    """归一化十六位匿名标识 无效时返回空串"""
    text = str(value or "").strip().lower()
    return text if _is_hex16(text) else ""


def _non_neg_int(value: object, default: int) -> int:
    """解析非负整数 拒绝布尔值"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


def _parse_conf(value: object, default: float = 0.90) -> float:
    """解析零到一之间的置信度阈值"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    num = float(value)
    if not math.isfinite(num):
        return default
    return min(1.0, max(0.0, num))


def _norm_mode(value: object, default: str = "primary_audit") -> str:
    """归一化策略模式名称"""
    text = str(value or "").strip().lower()
    return text if text in _VALID_MODES else default


def _norm_env_mode(raw: str) -> str:
    """归一化环境变量指定的调试模式"""
    val = raw.strip().lower()
    if val in _OFF_ENV_VALUES:
        return "off"
    if val == "shadow":
        return "shadow"
    if val == "primary_audit":
        return "primary_audit"
    return "primary"


def _arm_for_mode(mode: str) -> str:
    """将运行模式映射为试验臂名称"""
    if mode == "primary_audit":
        return "crnn_primary_audit"
    if mode == "shadow":
        return "ocr_shadow"
    if mode == "primary":
        return "crnn_primary"
    return "off"


def _norm_backend(value: object, default: str = "cv2") -> str:
    """归一化推理后端名称"""
    text = str(value or "").strip().lower()
    return text if text in _VALID_BACKENDS else default


def _norm_mate_detector(value: object, default: str = "dart160_v2") -> str:
    """归一化队友检测器名称"""
    text = str(value or "").strip().lower()
    return text if text in _VALID_MATE_DETECTORS else default


def is_allowed_beta_url(url: str, *, subprefix: str = "") -> bool:
    """校验地址是否严格属于内测允许前缀"""
    if not isinstance(url, str) or not url:
        return False
    if any(ch.isspace() for ch in url) or "\\" in url or ".." in url:
        return False
    required = BETA_ORIGIN_PREFIX + subprefix
    if not url.startswith(required):
        return False
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme != "https" or parsed.netloc != BETA_HOST:
        return False
    decoded_path = urllib.parse.unquote(parsed.path or "")
    if "\\" in decoded_path or ".." in decoded_path.split("/"):
        return False
    return True


def _parse_version_key(text: str) -> tuple[int, int, int, int, int] | None:
    """解析语义化版本与测试版后缀为可比较元组"""
    raw = str(text or "").strip()
    if not raw:
        return None
    match = _VERSION_RE.fullmatch(raw)
    if not match:
        return None
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    stage = (match.group(4) or "").lower()
    stage_num = int(match.group(5)) if match.group(5) else 0
    return (major, minor, patch, _STAGE_RANK[stage], stage_num)


def is_below_min_build(current_version: str, min_build: str) -> bool:
    """判断当前版本是否低于策略要求的最低构建号"""
    if not current_version or not min_build:
        return False
    cur_key = _parse_version_key(current_version)
    min_key = _parse_version_key(min_build)
    if cur_key is None or min_key is None:
        return False
    return cur_key < min_key


def _clamp_checkin_interval(value: object, default: float = DEFAULT_CHECKIN_INTERVAL_S) -> float:
    """将大厅签到间隔钳制在两分钟到一小时安全范围内"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    num = float(value)
    if not math.isfinite(num):
        return default
    return max(MIN_CHECKIN_INTERVAL_S, min(MAX_CHECKIN_INTERVAL_S, num))


@dataclass(frozen=True)
class EffectivePolicy:
    """解析后当前对局生效的策略配置"""

    phase: str
    arm: str
    trial_idx: int | None
    mode: str
    mode_source: str
    backend: str
    mate_detector: str
    summary_min_conf: float = 0.90
    ab_crops_enabled: bool = True
    checkin_interval_s: float = DEFAULT_CHECKIN_INTERVAL_S
    config_rev: int = 0
    min_build: str = ""
    recommended_build: str = ""
    update_note: str = ""


def _empty_state(tester_id: str) -> dict:
    """构造空试验进度状态字典"""
    return {
        "tester_id": tester_id,
        "trial_done": 0,
        "crnn_done": 0,
        "ocr_done": 0,
        "seq": 0,
    }


def _save_json_atomic(path: Path, data: dict) -> None:
    """原子写入 JSON 状态文件"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        for idx in range(4):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if idx + 1 >= 4:
                    raise
                time.sleep(0.02)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class BetaTrialManager:
    """管理三加三交叉试验进度与策略裁决"""

    def __init__(self, tester_id: str = "", *, state_path: Path | None = None) -> None:
        self.state_path = Path(state_path) if state_path is not None else TRIAL_STATE_PATH
        self.tester_id = _norm_hex16(tester_id)
        self._lock = threading.Lock()
        self._state = self._load_state()

    def _load_state(self) -> dict:
        """读取持久化进度 切换测试者时重置计数"""
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _empty_state(self.tester_id)
        if not isinstance(raw, dict):
            return _empty_state(self.tester_id)
        stored_tid = _norm_hex16(raw.get("tester_id"))
        if self.tester_id and stored_tid != self.tester_id:
            return _empty_state(self.tester_id)
        effective_tid = self.tester_id or stored_tid
        if not self.tester_id and stored_tid:
            self.tester_id = stored_tid
        return {
            "tester_id": effective_tid,
            "trial_done": _non_neg_int(raw.get("trial_done"), 0),
            "crnn_done": _non_neg_int(raw.get("crnn_done"), 0),
            "ocr_done": _non_neg_int(raw.get("ocr_done"), 0),
            "seq": _non_neg_int(raw.get("seq"), 0),
        }

    def _save_unlocked(self) -> None:
        """在持锁状态下落盘当前进度"""
        _save_json_atomic(self.state_path, self._state)

    @property
    def state(self) -> dict:
        """返回当前试验进度副本"""
        with self._lock:
            return dict(self._state)

    def set_tester_id(self, tester_id: str) -> None:
        """更新当前测试者标识 变化时清空旧进度"""
        norm = _norm_hex16(tester_id)
        with self._lock:
            if norm == self.tester_id:
                return
            self.tester_id = norm
            if norm:
                self._state = _empty_state(norm)
                self._save_unlocked()

    def crossover_order(self) -> str:
        """根据匿名标识奇偶性决定交叉顺序"""
        if not self.tester_id:
            return "crnn_first"
        return "crnn_first" if int(self.tester_id, 16) % 2 == 0 else "ocr_first"

    def _trial_slot_mode(self, defaults: dict, trial_done: int) -> tuple[str, str]:
        """按交叉顺序与已完成局数计算当前试验臂"""
        crnn_target = _non_neg_int(defaults.get("crnn_matches"), DEFAULT_CRNN_MATCHES)
        ocr_target = _non_neg_int(defaults.get("ocr_matches"), DEFAULT_OCR_MATCHES)
        crnn_mode = _norm_mode(defaults.get("crnn_mode"), "primary_audit")
        ocr_mode = _norm_mode(defaults.get("ocr_mode"), "shadow")
        if self.crossover_order() == "crnn_first":
            mode = crnn_mode if trial_done < crnn_target else ocr_mode
        else:
            mode = ocr_mode if trial_done < ocr_target else crnn_mode
        return mode, _arm_for_mode(mode)

    def resolve_policy(
        self,
        policy: dict | None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> EffectivePolicy:
        """按环境变量 单人覆写 试验阶段 默认策略顺序解析生效配置"""
        environ = os.environ if env is None else env
        has_policy = isinstance(policy, dict) and bool(policy)
        pol = policy if isinstance(policy, dict) else {}
        defaults = pol.get("defaults") if isinstance(pol.get("defaults"), dict) else {}

        config_rev = _non_neg_int(pol.get("config_rev"), 0)
        min_build = str(pol.get("min_build") or "")
        recommended_build = str(pol.get("recommended_build") or "")
        update_note = str(pol.get("update_note") or "")
        backend = _norm_backend(defaults.get("backend"), "cv2")
        mate_detector = _norm_mate_detector(defaults.get("mate_detector"), "dart160_v2")
        summary_min_conf = _parse_conf(defaults.get("summary_min_conf"), 0.90)
        ab_crops_enabled = bool(defaults.get("ab_crops_enabled", True))
        checkin_interval_s = _clamp_checkin_interval(defaults.get("checkin_interval_s"), DEFAULT_CHECKIN_INTERVAL_S)
        after_mode = _norm_mode(defaults.get("after_trial_mode"), "primary_audit")

        overrides = pol.get("tester_overrides")
        ov: dict | None = None
        if self.tester_id and isinstance(overrides, dict):
            raw_ov = overrides.get(self.tester_id)
            if isinstance(raw_ov, dict):
                ov = raw_ov

        # 先叠加非模式参数 单改权重或阈值不打断三加三试验
        if ov is not None:
            backend = _norm_backend(ov.get("backend"), backend)
            mate_detector = _norm_mate_detector(ov.get("mate_detector"), mate_detector)
            summary_min_conf = _parse_conf(ov.get("summary_min_conf"), summary_min_conf)
            if "ab_crops_enabled" in ov:
                ab_crops_enabled = bool(ov.get("ab_crops_enabled"))
            if "checkin_interval_s" in ov:
                checkin_interval_s = _clamp_checkin_interval(ov.get("checkin_interval_s"), checkin_interval_s)

        env_raw = str(environ.get(ENV_MAIN_CRNN, "")).strip()
        if env_raw:
            env_mode = _norm_env_mode(env_raw)
            return EffectivePolicy(
                phase="override",
                arm=_arm_for_mode(env_mode),
                trial_idx=None,
                mode=env_mode,
                mode_source="env",
                backend=backend,
                mate_detector=mate_detector,
                summary_min_conf=summary_min_conf,
                ab_crops_enabled=ab_crops_enabled,
                checkin_interval_s=checkin_interval_s,
                config_rev=config_rev,
                min_build=min_build,
                recommended_build=recommended_build,
                update_note=update_note,
            )

        if ov is not None:
            raw_ov_mode = ov.get("mode")
            has_explicit_mode = isinstance(raw_ov_mode, str) and bool(raw_ov_mode.strip())
            explicit_no_trial = ov.get("trial_enabled") is False
            if has_explicit_mode or explicit_no_trial:
                ov_mode = _norm_mode(raw_ov_mode, after_mode)
                return EffectivePolicy(
                    phase="override",
                    arm=_arm_for_mode(ov_mode),
                    trial_idx=None,
                    mode=ov_mode,
                    mode_source="override",
                    backend=backend,
                    mate_detector=mate_detector,
                    summary_min_conf=summary_min_conf,
                    ab_crops_enabled=ab_crops_enabled,
                    checkin_interval_s=checkin_interval_s,
                    config_rev=config_rev,
                    min_build=min_build,
                    recommended_build=recommended_build,
                    update_note=update_note,
                )

        trial_enabled = bool(defaults.get("trial_enabled", True))
        crnn_target = _non_neg_int(defaults.get("crnn_matches"), DEFAULT_CRNN_MATCHES)
        ocr_target = _non_neg_int(defaults.get("ocr_matches"), DEFAULT_OCR_MATCHES)
        total_trial = crnn_target + ocr_target
        with self._lock:
            trial_done = _non_neg_int(self._state.get("trial_done"), 0)

        if trial_enabled and total_trial > 0 and trial_done < total_trial:
            mode, arm = self._trial_slot_mode(defaults, trial_done)
            return EffectivePolicy(
                phase="trial_3v3",
                arm=arm,
                trial_idx=trial_done + 1,
                mode=mode,
                mode_source="trial",
                backend=backend,
                mate_detector=mate_detector,
                summary_min_conf=summary_min_conf,
                ab_crops_enabled=ab_crops_enabled,
                checkin_interval_s=checkin_interval_s,
                config_rev=config_rev,
                min_build=min_build,
                recommended_build=recommended_build,
                update_note=update_note,
            )

        return EffectivePolicy(
            phase="ongoing",
            arm=_arm_for_mode(after_mode),
            trial_idx=None,
            mode=after_mode,
            mode_source="policy" if has_policy else "default",
            backend=backend,
            mate_detector=mate_detector,
            summary_min_conf=summary_min_conf,
            ab_crops_enabled=ab_crops_enabled,
            checkin_interval_s=checkin_interval_s,
            config_rev=config_rev,
            min_build=min_build,
            recommended_build=recommended_build,
            update_note=update_note,
        )

    def record_match_result(
        self,
        *,
        duration_s: float,
        arm: str,
        is_firing_range: bool = False,
        db_saved: bool = True,
    ) -> dict:
        """记录对局结算 仅有效非靶场已落库对局推进试验计数"""
        valid_dur = (
            not isinstance(duration_s, bool)
            and isinstance(duration_s, (int, float))
            and math.isfinite(float(duration_s))
            and float(duration_s) >= MIN_VALID_MATCH_SECONDS
        )
        counts_for_trial = (not is_firing_range) and bool(db_saved) and valid_dur
        with self._lock:
            self._state["seq"] = _non_neg_int(self._state.get("seq"), 0) + 1
            if counts_for_trial:
                self._state["trial_done"] = _non_neg_int(self._state.get("trial_done"), 0) + 1
                norm_arm = str(arm or "").strip().lower()
                if norm_arm in _CRNN_ARMS:
                    self._state["crnn_done"] = _non_neg_int(self._state.get("crnn_done"), 0) + 1
                elif norm_arm in _OCR_ARMS:
                    self._state["ocr_done"] = _non_neg_int(self._state.get("ocr_done"), 0) + 1
            self._save_unlocked()
            return dict(self._state)

    @staticmethod
    def is_below_min_build(current_version: str, min_build: str) -> bool:
        """判断当前版本是否低于策略要求的最低构建号"""
        return is_below_min_build(current_version, min_build)
