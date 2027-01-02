"""内测匿名遥测契约常量 严格校验与字段归一化"""

from __future__ import annotations

import json
import math
import re
import urllib.parse
from datetime import datetime, timezone
from typing import Any

CONTRACT_ID = "evo-beta-0.9.0b3-telemetry-v1.2"
TARGET_VERSION = "0.9.0b3"
ALLOWED_BETA_HOST = "evo-beta.akare.space"
ALLOWED_BETA_PATH_PREFIX = "/beta/0.9.0b3/"
BETA_ORIGIN_PREFIX = "https://evo-beta.akare.space/beta/0.9.0b3/"
DEFAULT_CHECKIN_URL = "https://evo-beta.akare.space/beta/0.9.0b3/checkin"
DEFAULT_TELEMETRY_URL = "https://evo-beta.akare.space/beta/0.9.0b3/telemetry"

CHECKIN_MAX_BYTES = 2048
TELEMETRY_MAX_BYTES = 8192
MODEL_ID_MAX_LEN = 32
HW_LABEL_MAX_LEN = 64
OVERLAYS_MAX_ITEMS = 12
FORBIDDEN_KEYS = frozenset({"__proto__", "constructor", "prototype"})

VERSION_ENUM = frozenset({"0.9.0b3"})
STATE_ENUM = frozenset({"startup", "lobby_idle", "post_match", "in_match", "offline", "unknown"})
PHASE_ENUM = frozenset({"trial_3v3", "ongoing", "override", "unknown"})
ARM_ENUM = frozenset({"crnn_primary_audit", "ocr_shadow", "crnn_primary", "off", "unknown"})
ACTIVE_ARM_ENUM = frozenset({
    "crnn_primary_audit",
    "ocr_shadow",
    "crnn_primary",
    "off",
    "crnn_first",
    "ocr_first",
    "ongoing",
    "override",
    "unknown",
})
MODE_ENUM = frozenset({"primary_audit", "primary", "shadow", "off", "unknown"})
MODE_SOURCE_ENUM = frozenset({"policy", "trial", "override", "env", "default", "unknown"})
MANIFEST_SOURCE_ENUM = frozenset({"remote", "cache", "bundled", "grace", "unknown"})
BACKEND_ENUM = frozenset({"cv2", "ort", "none", "unknown"})
GAME_MODE_ENUM = frozenset({"ranked", "pubs", "wildcard", "custom", "mixtape", "other", "unknown"})
ASPECT_ENUM = frozenset({"16:9", "16:10", "4:3", "5:4", "16:11", "21:9", "32:9", "other", "unknown"})
BARS_ENUM = frozenset({"none", "top_bottom", "left_right", "all_sides", "other", "unknown"})
COLORBLIND_ENUM = frozenset({"off", "protanopia", "deuteranopia", "tritanopia", "other", "unknown"})
CAPTURE_BACKEND_ENUM = frozenset({"wgc", "dxgi", "gdi", "other", "unknown"})
WINDOW_MODE_ENUM = frozenset({"fullscreen", "borderless", "windowed", "unknown"})
OVERLAYS_ENUM = frozenset({
    "outplayed",
    "overwolf",
    "discord",
    "rtss",
    "msiafterburner",
    "nvidia_overlay",
    "gamebar",
    "obs64",
    "medal",
    "wallpaper_engine",
    "steam_overlay",
    "other",
})
MAP_ID_ENUM = frozenset({
    "worlds_edge",
    "olympus",
    "storm_point",
    "broken_moon",
    "e_district",
    "kings_canyon",
    "none",
    "other",
    "unknown",
})
MATE_DETECTOR_ENUM = frozenset({"dart160_v2", "heatmap_p2", "pure_cv", "none", "unknown"})
HUE_REASON_ENUM = frozenset({
    "ok",
    "missing_hue",
    "partial_missing_hue",
    "duplicate_hue",
    "out_of_palette",
    "not_applicable",
    "unknown",
})
GATE_SKIP_REASON_KEYS = frozenset({
    "low_contrast",
    "no_prefix",
    "occluded_overlay",
    "empty_teammate_slot",
    "edge_clipped",
    "sliding",
    "placement_sliding",
    "other",
})
OCR_CALLER_KEYS = frozenset({
    "hud",
    "summary",
    "teammates",
    "xp_rp",
    "xp_detail",
    "mode_banner",
    "lobby_audit",
    "other",
})
MEM_ROLE_KEYS = frozenset({"tray", "window", "record", "obs"})
MEM_CKPT_KEYS = frozenset({"start", "in_match_p50", "post_match", "after_unload"})
AB_DIFF_KEYS = frozenset({"diff_val", "crnn_only", "ocr_only"})

HEX16_RE = re.compile(r"^[0-9a-f]{16}$", re.ASCII)
HEX24_RE = re.compile(r"^[0-9a-f]{24}$", re.ASCII)
SHA8_OR_NONE_RE = re.compile(r"^(none|[0-9a-f]{8})$", re.ASCII)
UTC_ISO8601_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z$", re.ASCII)
RES_PX_RE = re.compile(r"^(unknown|\d{3,4}x\d{3,4})$", re.ASCII)
MODEL_ID_RE = re.compile(r"^(none|bundled|unknown|v[0-9]{1,2}(\.[0-9]{1,2}){0,2}(-[a-z0-9]{1,12}){0,3})$", re.ASCII)
HW_LABEL_RE = re.compile(r"^[A-Za-z0-9 ._()+/:,-]{1,64}$", re.ASCII)
_HW_LABEL_STRIP_RE = re.compile(r"[^A-Za-z0-9 ._()+/:,-]+")
_CPU_AT_TAIL_RE = re.compile(r"\s*@.*$")
_CPU_TRAILING_WORD_RE = re.compile(r"\s+(?:CPU|Processor)\s*$", re.IGNORECASE)

ENUM_MAP: dict[str, frozenset[str]] = {
    "version": VERSION_ENUM,
    "state": STATE_ENUM,
    "phase": PHASE_ENUM,
    "arm": ARM_ENUM,
    "active_arm": ACTIVE_ARM_ENUM,
    "mode": MODE_ENUM,
    "mode_source": MODE_SOURCE_ENUM,
    "manifest_source": MANIFEST_SOURCE_ENUM,
    "backend": BACKEND_ENUM,
    "game_mode": GAME_MODE_ENUM,
    "aspect": ASPECT_ENUM,
    "bars": BARS_ENUM,
    "colorblind": COLORBLIND_ENUM,
    "capture_backend": CAPTURE_BACKEND_ENUM,
    "window_mode": WINDOW_MODE_ENUM,
    "overlays": OVERLAYS_ENUM,
    "map_id": MAP_ID_ENUM,
    "mate_detector": MATE_DETECTOR_ENUM,
    "hue_reason": HUE_REASON_ENUM,
}

FORMAT_REGEXES: dict[str, re.Pattern[str]] = {
    "hex16": HEX16_RE,
    "hex24": HEX24_RE,
    "sha8_or_none": SHA8_OR_NONE_RE,
    "utc_iso8601": UTC_ISO8601_RE,
    "res_px": RES_PX_RE,
    "model_id": MODEL_ID_RE,
    "hw_label": HW_LABEL_RE,
}

_SYS_FIELDS: dict[str, dict[str, Any]] = {
    "os_name": {"type": "string", "required": False, "nullable": True, "format": "hw_label"},
    "gpu_name": {"type": "string", "required": False, "nullable": True, "format": "hw_label"},
    "cpu_name": {"type": "string", "required": False, "nullable": True, "format": "hw_label"},
    "cpu_cores": {"type": "integer", "required": False, "nullable": True, "min": 1, "max": 256},
    "ram_gb": {"type": "integer", "required": False, "nullable": True, "min": 1, "max": 1024},
}

CHECKIN_FIELDS: dict[str, dict[str, Any]] = {
    "version": {"type": "string", "required": True, "enum": "version"},
    "pass_issued_at": {"type": "string", "required": True, "format": "utc_iso8601"},
    "tester_id": {"type": "string", "required": True, "format": "hex16"},
    "config_rev": {"type": "integer", "required": True, "min": 0, "max": 100000},
    "state": {"type": "string", "required": True, "enum": "state"},
    "trial_done": {"type": "integer", "required": True, "min": 0, "max": 100000},
    "active_arm": {"type": "string", "required": True, "enum": "active_arm"},
    "backend": {"type": "string", "required": True, "enum": "backend"},
    "crnn_model": {"type": "string", "required": True, "format": "model_id"},
    "dart160_model": {"type": "string", "required": True, "format": "model_id"},
    "schema_ver": {"type": "integer", "required": False, "min": 1, "max": 1},
    "mode": {"type": "string", "required": False, "enum": "mode"},
    "mode_source": {"type": "string", "required": False, "enum": "mode_source"},
    "manifest_source": {"type": "string", "required": False, "enum": "manifest_source"},
    "crnn_sha8": {"type": "string", "required": False, "format": "sha8_or_none"},
    "dart160_sha8": {"type": "string", "required": False, "format": "sha8_or_none"},
    "last_mem_mb": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 65536},
    "last_match_ok": {"type": "boolean", "required": False, "nullable": True},
    "sys": {"type": "object", "required": False, "nullable": True, "fields": _SYS_FIELDS},
}

_MEM_PART_FIELDS: dict[str, dict[str, Any]] = {
    "tray": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 65536},
    "window": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 65536},
    "record": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 65536},
    "obs": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 65536},
}

_MEM_CKPT_FIELDS: dict[str, dict[str, Any]] = {
    "start": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 65536},
    "in_match_p50": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 65536},
    "post_match": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 65536},
    "after_unload": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 65536},
}

_GATE_SKIP_FIELDS: dict[str, dict[str, Any]] = {
    key: {"type": "integer", "required": False, "min": 0, "max": 100000}
    for key in (
        "low_contrast",
        "no_prefix",
        "occluded_overlay",
        "empty_teammate_slot",
        "edge_clipped",
        "sliding",
        "placement_sliding",
        "other",
    )
}

_OCR_CALLER_FIELDS: dict[str, dict[str, Any]] = {
    key: {"type": "integer", "required": False, "min": 0, "max": 100000}
    for key in (
        "hud",
        "summary",
        "teammates",
        "xp_rp",
        "xp_detail",
        "mode_banner",
        "lobby_audit",
        "other",
    )
}

TELEMETRY_FIELDS: dict[str, dict[str, Any]] = {
    "report_id": {"type": "string", "required": True, "format": "hex24"},
    "tester_id": {"type": "string", "required": True, "format": "hex16"},
    "version": {"type": "string", "required": True, "enum": "version"},
    "pass_issued_at": {"type": "string", "required": True, "format": "utc_iso8601"},
    "config_rev": {"type": "integer", "required": True, "min": 0, "max": 100000},
    "phase": {"type": "string", "required": True, "enum": "phase"},
    "arm": {"type": "string", "required": True, "enum": "arm"},
    "mode": {"type": "string", "required": True, "enum": "mode"},
    "backend": {"type": "string", "required": True, "enum": "backend"},
    "match_dur_s": {"type": "number", "required": True, "min": 0, "max": 14400},
    "game_mode": {"type": "string", "required": True, "enum": "game_mode"},
    "schema_ver": {"type": "integer", "required": False, "min": 1, "max": 1},
    "trial_idx": {"type": "integer", "required": False, "nullable": True, "min": 1, "max": 6},
    "mode_source": {"type": "string", "required": False, "enum": "mode_source"},
    "manifest_source": {"type": "string", "required": False, "enum": "manifest_source"},
    "match_saved_ok": {"type": "boolean", "required": False, "nullable": True},
    "error_cnt": {"type": "integer", "required": False, "min": 0, "max": 10000},
    "crnn_model": {"type": "string", "required": False, "format": "model_id"},
    "dart160_model": {"type": "string", "required": False, "format": "model_id"},
    "crnn_sha8": {"type": "string", "required": False, "format": "sha8_or_none"},
    "dart160_sha8": {"type": "string", "required": False, "format": "sha8_or_none"},
    "client_ts": {"type": "string", "required": False, "format": "utc_iso8601"},
    "env": {
        "type": "object",
        "required": True,
        "fields": {
            "res": {"type": "string", "required": True, "format": "res_px"},
            "aspect": {"type": "string", "required": True, "enum": "aspect"},
            "bars": {"type": "string", "required": True, "enum": "bars"},
            "colorblind": {"type": "string", "required": True, "enum": "colorblind"},
            "minimap_rotate": {"type": "boolean", "required": True},
            "capture_backend": {"type": "string", "required": False, "enum": "capture_backend"},
            "window_mode": {"type": "string", "required": False, "enum": "window_mode"},
            "dpi_scale": {"type": "number", "required": False, "nullable": True, "min": 0.5, "max": 4.0},
            "hdr": {"type": "boolean", "required": False},
            "overlays": {
                "type": "array",
                "required": False,
                "max_items": OVERLAYS_MAX_ITEMS,
                "unique_items": True,
                "item_type": "string",
                "item_enum": "overlays",
            },
            "custom_roi": {"type": "boolean", "required": False},
            "aspect_memory_age_h": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 87600},
        },
    },
    "mem": {
        "type": "object",
        "required": True,
        "fields": {
            "total_avg_mb": {"type": "number", "required": True, "min": 0, "max": 65536},
            "total_peak_mb": {"type": "number", "required": True, "min": 0, "max": 65536},
            "cpu_core_avg": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 6400},
            "parts_avg_mb": {"type": "object", "required": False, "nullable": True, "fields": _MEM_PART_FIELDS},
            "parts_peak_mb": {"type": "object", "required": False, "nullable": True, "fields": _MEM_PART_FIELDS},
            "collect_ckpt_mb": {"type": "object", "required": False, "nullable": True, "fields": _MEM_CKPT_FIELDS},
            "crnn_load_cnt": {"type": "integer", "required": False, "min": 0, "max": 1000},
            "ocr_unloaded": {"type": "boolean", "required": False, "nullable": True},
        },
    },
    "crnn": {
        "type": "object",
        "required": True,
        "fields": {
            "attempted": {"type": "integer", "required": True, "min": 0, "max": 100000},
            "accepted": {"type": "integer", "required": True, "min": 0, "max": 100000},
            "gate_skipped": {"type": "integer", "required": True, "min": 0, "max": 100000},
            "low_conf": {"type": "integer", "required": True, "min": 0, "max": 100000},
            "algebra_fail": {"type": "integer", "required": True, "min": 0, "max": 100000},
            "ocr_fallback": {"type": "integer", "required": True, "min": 0, "max": 100000},
            "ocr_calls_total": {"type": "integer", "required": True, "min": 0, "max": 100000},
            "backend_fallback": {"type": "boolean", "required": False, "nullable": True},
            "gate_skipped_by_reason": {"type": "object", "required": False, "nullable": True, "fields": _GATE_SKIP_FIELDS},
            "ocr_calls_by_caller": {"type": "object", "required": False, "nullable": True, "fields": _OCR_CALLER_FIELDS},
            "infer_p50_ms": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 60000},
            "infer_p95_ms": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 60000},
            "audit_agree": {"type": "integer", "required": False, "min": 0, "max": 10000},
            "audit_total": {"type": "integer", "required": False, "min": 0, "max": 10000},
            "ab_diffs": {
                "type": "object",
                "required": False,
                "nullable": True,
                "fields": {
                    "diff_val": {"type": "integer", "required": True, "min": 0, "max": 100000},
                    "crnn_only": {"type": "integer", "required": True, "min": 0, "max": 100000},
                    "ocr_only": {"type": "integer", "required": True, "min": 0, "max": 100000},
                },
            },
        },
    },
    "replay": {
        "type": "object",
        "required": True,
        "fields": {
            "map_id": {"type": "string", "required": True, "enum": "map_id"},
            "mate_detector": {"type": "string", "required": True, "enum": "mate_detector"},
            "hue_fallback": {"type": "boolean", "required": True},
            "hue_reason": {"type": "string", "required": False, "enum": "hue_reason"},
            "seal_s": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 600},
            "blind_map": {"type": "boolean", "required": False, "nullable": True},
            "vo_lock_rate": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 1},
            "dart160_cov": {"type": "number", "required": False, "nullable": True, "min": 0, "max": 1},
            "jump_gt80_cnt": {"type": "integer", "required": False, "min": 0, "max": 10000},
        },
    },
    "sys": {"type": "object", "required": False, "nullable": True, "fields": _SYS_FIELDS},
}

_GAME_MODE_ALIASES: dict[str, str] = {
    "ranked": "ranked",
    "排位": "ranked",
    "排位赛": "ranked",
    "pubs": "pubs",
    "pub": "pubs",
    "normal": "pubs",
    "trios": "pubs",
    "duos": "pubs",
    "匹配": "pubs",
    "普通": "pubs",
    "wildcard": "wildcard",
    "外卡": "wildcard",
    "custom": "custom",
    "private": "custom",
    "自定义": "custom",
    "私房": "custom",
    "mixtape": "mixtape",
    "tdm": "mixtape",
    "gun_run": "mixtape",
    "gunrun": "mixtape",
    "control": "mixtape",
    "混合": "mixtape",
    "团队死斗": "mixtape",
    "控制": "mixtape",
    "枪战": "mixtape",
    "other": "other",
    "其他": "other",
    "unknown": "unknown",
}

_BARS_ALIASES: dict[str, str] = {
    "none": "none",
    "full": "none",
    "no_bars": "none",
    "top_bottom": "top_bottom",
    "letterbox": "top_bottom",
    "left_right": "left_right",
    "pillarbox": "left_right",
    "all_sides": "all_sides",
    "all": "all_sides",
    "both": "all_sides",
    "other": "other",
    "unknown": "unknown",
    "auto": "unknown",
}

_COLORBLIND_INT_MAP: dict[int, str] = {
    0: "off",
    1: "protanopia",
    2: "deuteranopia",
    3: "tritanopia",
}

_COLORBLIND_ALIASES: dict[str, str] = {
    "off": "off",
    "none": "off",
    "normal": "off",
    "0": "off",
    "关闭": "off",
    "无": "off",
    "protanopia": "protanopia",
    "1": "protanopia",
    "红色盲": "protanopia",
    "deuteranopia": "deuteranopia",
    "2": "deuteranopia",
    "绿色盲": "deuteranopia",
    "tritanopia": "tritanopia",
    "3": "tritanopia",
    "蓝色盲": "tritanopia",
    "other": "other",
    "unknown": "unknown",
}

_OVERLAY_ALIASES: dict[str, str] = {
    "outplayed": "outplayed",
    "overwolf": "overwolf",
    "discord": "discord",
    "rtss": "rtss",
    "rivatuner": "rtss",
    "rtsshook": "rtss",
    "rtsshooksloader": "rtss",
    "rtsshooksloader64": "rtss",
    "msiafterburner": "msiafterburner",
    "msi_afterburner": "msiafterburner",
    "nvidia_overlay": "nvidia_overlay",
    "nvidiaoverlay": "nvidia_overlay",
    "nvidia_share": "nvidia_overlay",
    "nvidiashare": "nvidia_overlay",
    "nvcontainer": "nvidia_overlay",
    "nvsphelper64": "nvidia_overlay",
    "gamebar": "gamebar",
    "xboxgamebar": "gamebar",
    "gamebarpresencewriter": "gamebar",
    "obs64": "obs64",
    "obs32": "obs64",
    "obs": "obs64",
    "medal": "medal",
    "medalencoder": "medal",
    "wallpaper_engine": "wallpaper_engine",
    "wallpaperengine": "wallpaper_engine",
    "wallpaper32": "wallpaper_engine",
    "wallpaper64": "wallpaper_engine",
    "steam_overlay": "steam_overlay",
    "steamoverlay": "steam_overlay",
    "gameoverlayui": "steam_overlay",
    "gameoverlayui64": "steam_overlay",
    "other": "other",
}

_MAP_ALIASES: dict[str, str] = {
    "worlds_edge": "worlds_edge",
    "world's_edge": "worlds_edge",
    "world's edge": "worlds_edge",
    "worlds edge": "worlds_edge",
    "世界尽头": "worlds_edge",
    "olympus": "olympus",
    "奥林匹斯": "olympus",
    "storm_point": "storm_point",
    "storm point": "storm_point",
    "风暴点": "storm_point",
    "broken_moon": "broken_moon",
    "broken moon": "broken_moon",
    "残月": "broken_moon",
    "e_district": "e_district",
    "e-district": "e_district",
    "e district": "e_district",
    "电力区域": "e_district",
    "电区": "e_district",
    "kings_canyon": "kings_canyon",
    "kings canyon": "kings_canyon",
    "诸王峡谷": "kings_canyon",
    "国王峡谷": "kings_canyon",
    "none": "none",
    "unknown": "unknown",
}

_MAP_CODE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("mp_rr_desertlands", "worlds_edge"),
    ("mp_rr_olympus", "olympus"),
    ("mp_rr_tropic_island", "storm_point"),
    ("mp_rr_divided_moon", "broken_moon"),
    ("mp_rr_district", "e_district"),
    ("mp_rr_canyonlands", "kings_canyon"),
)


def is_allowed_beta_url(url: str, *, subprefix: str = "") -> bool:
    """校验地址是否严格限定在授信内测域名及版本路径下"""
    if not isinstance(url, str) or not url:
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in url):
        return False
    if "\\" in url:
        return False
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != ALLOWED_BETA_HOST or parsed.fragment:
        return False
    sub = subprefix.lstrip("/") if isinstance(subprefix, str) else ""
    required_prefix = f"{ALLOWED_BETA_PATH_PREFIX}{sub}"
    if not parsed.path.startswith(required_prefix):
        return False
    decoded_path = urllib.parse.unquote(parsed.path)
    if "\\" in decoded_path or ".." in decoded_path.split("/"):
        return False
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch.isspace() for ch in decoded_path):
        return False
    if ".." in parsed.path or "%2e%2e" in url.lower():
        return False
    return True


def _is_valid_utc_iso(value: str) -> bool:
    if not UTC_ISO8601_RE.fullmatch(value):
        return False
    y = int(value[0:4])
    mo = int(value[5:7])
    d = int(value[8:10])
    hh = int(value[11:13])
    mm = int(value[14:16])
    ss = int(value[17:19])
    try:
        datetime(y, mo, d, hh, mm, ss, tzinfo=timezone.utc)
    except ValueError:
        return False
    return True


def _validate_format(name: str, value: str) -> bool:
    if name == "utc_iso8601":
        return _is_valid_utc_iso(value)
    if name == "model_id" and len(value) > MODEL_ID_MAX_LEN:
        return False
    pattern = FORMAT_REGEXES.get(name)
    return bool(pattern and pattern.fullmatch(value))


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _validate_field(value: Any, spec: dict[str, Any], path: str, errors: list[str]) -> None:
    if value is None:
        if not spec.get("nullable"):
            errors.append(f"invalid_{path}")
        return
    kind = spec["type"]
    if kind == "string":
        if not isinstance(value, str):
            errors.append(f"invalid_{path}")
            return
        enum_name = spec.get("enum")
        if enum_name and value not in ENUM_MAP[enum_name]:
            errors.append(f"invalid_{path}")
            return
        fmt_name = spec.get("format")
        if fmt_name and not _validate_format(fmt_name, value):
            errors.append(f"invalid_{path}")
        return
    if kind == "integer":
        if not _is_strict_int(value):
            errors.append(f"invalid_{path}")
            return
        if "min" in spec and value < spec["min"]:
            errors.append(f"invalid_{path}")
        elif "max" in spec and value > spec["max"]:
            errors.append(f"invalid_{path}")
        return
    if kind == "number":
        if not _is_strict_number(value):
            errors.append(f"invalid_{path}")
            return
        if "min" in spec and value < spec["min"]:
            errors.append(f"invalid_{path}")
        elif "max" in spec and value > spec["max"]:
            errors.append(f"invalid_{path}")
        return
    if kind == "boolean":
        if not isinstance(value, bool):
            errors.append(f"invalid_{path}")
        return
    if kind == "array":
        if not isinstance(value, list):
            errors.append(f"invalid_{path}")
            return
        max_items = spec.get("max_items")
        if max_items is not None and len(value) > max_items:
            errors.append(f"invalid_{path}")
            return
        seen: set[str] | None = set() if spec.get("unique_items") else None
        item_enum = ENUM_MAP[spec["item_enum"]] if "item_enum" in spec else None
        for item in value:
            if spec.get("item_type") == "string" and not isinstance(item, str):
                errors.append(f"invalid_{path}")
                return
            if item_enum is not None and item not in item_enum:
                errors.append(f"invalid_{path}")
                return
            if seen is not None:
                if item in seen:
                    errors.append(f"invalid_{path}")
                    return
                seen.add(item)
        return
    if kind == "object":
        _validate_object(value, spec["fields"], path, errors)
        return
    errors.append(f"invalid_{path}")


def _validate_object(obj: Any, fields: dict[str, dict[str, Any]], prefix: str, errors: list[str]) -> None:
    if not isinstance(obj, dict):
        errors.append(f"invalid_{prefix}" if prefix else "invalid_body")
        return
    for key in obj:
        if not isinstance(key, str) or key in FORBIDDEN_KEYS or key not in fields:
            label = f"{prefix}.{key}" if prefix else str(key)
            errors.append(f"unknown_key_{label}")
    for key, spec in fields.items():
        path = f"{prefix}.{key}" if prefix else key
        if key not in obj:
            if spec.get("required"):
                errors.append(f"missing_{path}")
            continue
        _validate_field(obj[key], spec, path, errors)


def _check_payload_size(payload: dict[str, Any], max_bytes: int, errors: list[str]) -> None:
    try:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        errors.append("unserializable_body")
        return
    if len(encoded) > max_bytes:
        errors.append("payload_too_large")


def validate_checkin_payload(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """按冻结契约严格校验签到请求体"""
    errors: list[str] = []
    _validate_object(payload, CHECKIN_FIELDS, "", errors)
    if isinstance(payload, dict):
        _check_payload_size(payload, CHECKIN_MAX_BYTES, errors)
    return (not errors, errors)


def validate_telemetry_payload(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """按冻结契约严格校验单局遥测请求体与跨字段规则"""
    errors: list[str] = []
    _validate_object(payload, TELEMETRY_FIELDS, "", errors)
    if isinstance(payload, dict):
        phase = payload.get("phase")
        trial_idx = payload.get("trial_idx")
        has_trial_idx = "trial_idx" in payload and trial_idx is not None
        if phase == "trial_3v3":
            if not has_trial_idx:
                errors.append("missing_trial_idx_for_trial_3v3")
        elif has_trial_idx:
            errors.append("unexpected_trial_idx_for_phase")
        _check_payload_size(payload, TELEMETRY_MAX_BYTES, errors)
    return (not errors, errors)


def normalize_game_mode(raw: Any) -> str:
    """将运行时对局模式归一化到契约封闭枚举"""
    if raw is None:
        return "unknown"
    text = str(raw).strip().lower()
    if not text:
        return "unknown"
    return _GAME_MODE_ALIASES.get(text, "other")


def normalize_aspect(raw: Any) -> str:
    """将运行时画面宽高比归一化到契约封闭枚举"""
    if raw is None:
        return "unknown"
    text = str(raw).strip().lower().replace(" ", "").replace("x", ":").replace("_", ":")
    if not text or text == "unknown":
        return "unknown"
    return text if text in ASPECT_ENUM else "other"


def normalize_bars(raw: Any) -> str:
    """将黑边四元组或字符串归一化到契约封闭枚举"""
    if raw is None:
        return "unknown"
    if isinstance(raw, (tuple, list)):
        if len(raw) != 4:
            return "unknown"
        vals: list[float] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                return "unknown"
            vals.append(float(item))
        left, top, right, bottom = vals
        has_tb = top > 0 or bottom > 0
        has_lr = left > 0 or right > 0
        if not has_tb and not has_lr:
            return "none"
        if has_tb and has_lr:
            return "all_sides"
        return "top_bottom" if has_tb else "left_right"
    text = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return "unknown"
    return _BARS_ALIASES.get(text, "other")


def normalize_colorblind(raw: Any) -> str:
    """将色盲数字码或名称归一化到契约封闭枚举"""
    if raw is None or isinstance(raw, bool):
        return "unknown"
    if isinstance(raw, int):
        return _COLORBLIND_INT_MAP.get(raw, "other")
    text = str(raw).strip().lower()
    if not text:
        return "unknown"
    return _COLORBLIND_ALIASES.get(text, "other")


def normalize_overlays(raw_list: Any) -> list[str]:
    """将覆盖层进程名列表去重归一化并限制最多十二项"""
    if raw_list is None:
        return []
    if isinstance(raw_list, (str, bytes)):
        items = [raw_list]
    elif isinstance(raw_list, (list, tuple, set, frozenset)):
        items = list(raw_list)
    else:
        return []
    seen: set[str] = set()
    for item in items:
        if item is None:
            continue
        text = item.decode("utf-8", "ignore") if isinstance(item, bytes) else str(item)
        name = text.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
        if not name:
            continue
        if name.endswith(".exe"):
            name = name[:-4].strip()
        if not name:
            continue
        key = name.replace("-", "_").replace(" ", "_")
        seen.add(_OVERLAY_ALIASES.get(key, "other"))
    return sorted(seen)[:OVERLAYS_MAX_ITEMS]


def normalize_map_id(raw: Any) -> str:
    """将地图中文名代码或子变体归一化到六图基础标识"""
    if raw is None:
        return "unknown"
    text = str(raw).strip().lower()
    if not text:
        return "unknown"
    if text in _MAP_ALIASES:
        return _MAP_ALIASES[text]
    base = text.split("__", 1)[0]
    if base in _MAP_ALIASES:
        return _MAP_ALIASES[base]
    for prefix, slug in _MAP_CODE_PREFIXES:
        if base.startswith(prefix):
            return slug
    return "other"


def normalize_hue_reason(raw: Any) -> str:
    """将队友色相回退原因归一化到契约封闭枚举"""
    if raw is None:
        return "unknown"
    text = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return "unknown"
    return text if text in HUE_REASON_ENUM else "unknown"


def normalize_model_id(raw: Any) -> str:
    """将模型标识归一化为符合长度与正则的受限文本"""
    if raw is None:
        return "unknown"
    text = str(raw).strip().lower()
    if not text:
        return "unknown"
    if len(text) <= MODEL_ID_MAX_LEN and MODEL_ID_RE.fullmatch(text):
        return text
    if text.startswith("bundled"):
        return "bundled"
    if text == "none":
        return "none"
    return "unknown"


def normalize_sha8(raw: Any) -> str:
    """将模型摘要归一化为八位小写十六进制或 none"""
    if raw is None:
        return "none"
    text = str(raw).strip().lower()
    if not text or text == "none":
        return "none"
    if len(text) >= 8 and all(ch in "0123456789abcdef" for ch in text):
        candidate = text[:8]
        if SHA8_OR_NONE_RE.fullmatch(candidate):
            return candidate
    return "none"


def normalize_res(width: Any, height: Any = None) -> str:
    """将分辨率宽高或文本归一化为宽乘高格式或 unknown"""
    w: Any = width
    h: Any = height
    if h is None:
        if isinstance(w, (tuple, list)) and len(w) == 2:
            w, h = w[0], w[1]
        elif isinstance(w, str):
            text = w.strip().lower().replace("×", "x").replace("*", "x").replace(" ", "")
            if RES_PX_RE.fullmatch(text):
                return text
            return "unknown"
        else:
            return "unknown"
    if isinstance(w, bool) or isinstance(h, bool):
        return "unknown"
    try:
        wi = int(w)
        hi = int(h)
    except (TypeError, ValueError):
        return "unknown"
    if wi != w and not isinstance(w, str):
        return "unknown"
    if hi != h and not isinstance(h, str):
        return "unknown"
    candidate = f"{wi}x{hi}"
    return candidate if RES_PX_RE.fullmatch(candidate) else "unknown"


def normalize_manifest_source(raw: Any) -> str:
    """将通行证来源归一化到契约封闭枚举"""
    if raw is None:
        return "unknown"
    text = str(raw).strip().lower()
    return text if text in MANIFEST_SOURCE_ENUM else "unknown"


def normalize_capture_backend(raw: Any) -> str:
    """将截屏后端名称归一化到契约封闭枚举"""
    if raw is None:
        return "unknown"
    text = str(raw).strip().lower()
    if not text or text == "unknown":
        return "unknown"
    if "wgc" in text:
        return "wgc"
    if "dxgi" in text or "dxcam" in text or "desktop_duplication" in text:
        return "dxgi"
    if "gdi" in text or "bitblt" in text or "mss" in text:
        return "gdi"
    return "other"


def normalize_window_mode(raw: Any) -> str:
    """将游戏窗口模式配置字典或文本归一化到契约封闭枚举"""
    if raw is None:
        return "unknown"
    if isinstance(raw, dict):
        fs = str(raw.get("全屏", raw.get("fullscreen", ""))).strip()
        bl = str(raw.get("无边框", raw.get("nowindowborder", raw.get("borderless", "")))).strip()
        if fs == "1":
            return "fullscreen"
        if bl == "1":
            return "borderless"
        if fs == "0" and bl == "0":
            return "windowed"
        return "unknown"
    text = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if not text or text == "unknown":
        return "unknown"
    if text in WINDOW_MODE_ENUM:
        return text
    if "borderless" in text or "无边框" in text:
        return "borderless"
    if "fullscreen" in text or "全屏" in text:
        return "fullscreen"
    if "window" in text or "窗口" in text:
        return "windowed"
    return "unknown"


def normalize_hw_label(raw: Any, *, strip_at_tail: bool = False) -> str | None:
    """将硬件或系统标签清洗为纯 ASCII 且最长六十四字符的合规文本"""
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text:
        return None
    # 剥离 Intel 品牌串尾部主频段或替换违禁字符 保证绝对通过 hw_label 校验
    if strip_at_tail:
        text = _CPU_AT_TAIL_RE.sub("", text)
        text = _CPU_TRAILING_WORD_RE.sub("", text)
    text = _HW_LABEL_STRIP_RE.sub(" ", text)
    text = " ".join(text.split())
    if len(text) > HW_LABEL_MAX_LEN:
        text = text[:HW_LABEL_MAX_LEN].rstrip()
    if not text or not HW_LABEL_RE.fullmatch(text):
        return None
    return text


def normalize_sys(raw: Any) -> dict[str, Any] | None:
    """将硬件环境字典清洗为仅含五项白名单字段的合规对象"""
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    os_name = normalize_hw_label(raw.get("os_name"))
    if os_name is not None:
        out["os_name"] = os_name
    gpu_name = normalize_hw_label(raw.get("gpu_name"))
    if gpu_name is not None:
        out["gpu_name"] = gpu_name
    cpu_name = normalize_hw_label(raw.get("cpu_name"), strip_at_tail=True)
    if cpu_name is not None:
        out["cpu_name"] = cpu_name
    raw_cores = raw.get("cpu_cores")
    if _is_strict_int(raw_cores) and 1 <= raw_cores <= 256:
        out["cpu_cores"] = raw_cores
    raw_ram = raw.get("ram_gb")
    if _is_strict_int(raw_ram) and 1 <= raw_ram <= 1024:
        out["ram_gb"] = raw_ram
    return out or None


def utc_iso_now(dt: datetime | float | int | None = None) -> str:
    """生成严格符合契约的 UTC 秒级 ISO 时间串"""
    if dt is None:
        cur = datetime.now(timezone.utc)
    elif isinstance(dt, datetime):
        cur = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    else:
        cur = datetime.fromtimestamp(float(dt), tz=timezone.utc)
    return cur.strftime("%Y-%m-%dT%H:%M:%SZ")
