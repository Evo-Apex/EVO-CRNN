"""热插拔 ConvCTCv2 本地推理运行时与纯 NumPy 流式交火引擎（零 PyTorch 依赖）。

负责在实验分支内按优先级发现并加载 EVO-CRNN v2.x 权重（.onnx + .onnx.meta.json），
支持纯 OpenCV cv2.dnn 与可选 onnxruntime 双后端，自动依据 meta.json 选择色盲抗噪前端
（1ch_bg_dist_zpad / 1ch_pca_fast），并内置：
- 38 格统一字段语法 DFA（含前导零 ring_clock 与 0-359 compass_heading）
- InkMaskDiff 抗半透明背景像素变化门控
- DamageStreamTracker 双水位单调棘轮与小队/玩家递减滤波
- FightSegmenter 3s/5s 滑动峰值 DPS 与交火波次分段
- 只读 Apex profile.cfg 先验（colorblind_mode / hud_setting_minimapRotate，不写盘不碰进程）
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # 有意为允许纯 cv2.dnn 零额外依赖部署

import game_aspect
from apex_config_files import ConfigError, ConfigFile
from paths import CONFIG_DIR, DATA_DIR, EXE_DIR

CHARSET_V1 = "0123456789+-?"
CHARSET_V2 = "0123456789+-?:/"
BLANK_INDEX = 0
BG_DIST_MIN_SPAN = 40.0
PCA_RMS_SCALE = 1.0 / float(np.sqrt(3.0))

ENV_MODEL_DIR = "EVO_CRNN_MODEL_DIR"
ENV_VARIANT = "EVO_CRNN_VARIANT"

VARIANT_BG_DIST = "bg_dist_zpad"
VARIANT_PCA_FAST = "pca_fast"
VARIANT_AUTO = "auto"

DEFAULT_SLIM_NAMES = (
    "conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx",
)
DEFAULT_BG_DIST_NAMES = (
    "conv_ctc_v2_slim_15ch_bg_dist_zpad.onnx",
    "conv_ctc_v2_15ch_bg_dist_zpad.onnx",
    "conv_ctc_v2_bg_dist_zpad.onnx",
)
DEFAULT_PCA_FAST_NAMES = (
    "conv_ctc_v2_15ch_pca_fast.onnx",
    "conv_ctc_v2_pca_fast.onnx",
)
DEFAULT_WIDTH_BUCKETS: tuple[int, ...] = (48, 64, 96, 128)
ENV_MAIN_CRNN = "EVO_MAIN_CRNN"

FIELD_ALLOWED_CHARS: dict[str, str] = {
    "integer": "0123456789",
    "players": "0123456789?",
    "rp_delta": "0123456789+-",
    "xp_signed": "0123456789+-",
    "kda": "0123456789/",
    "duration": "0123456789:",
    "ring_clock": "0123456789:",
    "compass_heading": "0123456789",
    "any": CHARSET_V2,
}

FIELD_GRAMMAR_RE: dict[str, re.Pattern[str]] = {
    "integer": re.compile(r"^(?:0|[1-9]\d{0,4})$"),
    "players": re.compile(r"^(?:0|[1-9]\d?|\?)$"),
    "rp_delta": re.compile(r"^(?:0|[+-][1-9]\d{0,3})$"),
    "xp_signed": re.compile(r"^(?:0|[+-]?[1-9]\d{0,3})$"),
    "kda": re.compile(r"^(?:0|[1-9]\d?)/(?:0|[1-9]\d?)/(?:0|[1-9]\d?)$"),
    "duration": re.compile(r"^(?:0|[1-9]\d?):[0-5]\d$"),
    "ring_clock": re.compile(r"^(?:[0-5]\d|\d):[0-5]\d$"),
    "compass_heading": re.compile(r"^\d{1,3}$"),
}

_CFG_LINE = re.compile(
    r'^[ \t]*([A-Za-z_][\w.]*)[ \t]+("(?:\\[^\r\n]|[^"\\\r\n])*")[ \t]*(?://[^\r\n]*)?\r?$',
    re.M,
)


def field_kind_for_name(field: str | None) -> str:
    if not field:
        return "any"
    f = str(field)
    if f in ("players", "players_left"):
        return "players"
    if f in ("rp_delta", "xp_rp_shown", "rp_shown"):
        return "rp_delta"
    if f in (
        "xp_combat_total",
        "xp_bonus_total",
        "xp_placement_total",
        "xp_entry_fee",
        "combat_total",
        "bonus_total",
        "placement_total",
        "entry_fee",
    ):
        return "xp_signed"
    if f.endswith("_kda") or f == "kda":
        return "kda"
    if f.endswith("_survival_time") or f == "survival_time":
        return "duration"
    if f in ("ring_clock", "clock"):
        return "ring_clock"
    if f in ("compass_heading", "heading", "heading_deg"):
        return "compass_heading"
    return "integer"


def resolve_charset(spec: str | None) -> str:
    if not spec or spec == "v2":
        return CHARSET_V2
    if spec == "v1":
        return CHARSET_V1
    return str(spec)


def charset_maps(charset: str) -> tuple[dict[str, int], dict[int, str]]:
    c2i = {ch: idx + 1 for idx, ch in enumerate(charset)}
    i2c = {idx: ch for ch, idx in c2i.items()}
    return c2i, i2c


def parse_clock_seconds(text: str | None) -> int | None:
    if not text or ":" not in text:
        return None
    parts = text.split(":")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    mm, ss = int(parts[0]), int(parts[1])
    if ss >= 60 or mm > 59:
        return None
    return mm * 60 + ss


_PRIORS_CACHE_LOCK = threading.Lock()
_PRIORS_CACHE_KEY: tuple[str, int, int] | None = None
_PRIORS_CACHE_VAL: dict[str, Any] = {}


def read_game_priors(profile_path: Path | None = None) -> dict[str, Any]:
    """安全只读 Apex profile.cfg 提取小地图旋转与色盲模式先验 不写盘不碰进程。"""
    global _PRIORS_CACHE_KEY, _PRIORS_CACHE_VAL
    target = profile_path
    if target is None:
        try:
            target = game_aspect.VIDEO_CONFIG.parent.parent / "profile" / "profile.cfg"
        except Exception:
            return {}
    if not target or not target.is_file():
        return {}
    cache_key: tuple[str, int, int] | None = None
    try:
        st = target.stat()
        cache_key = (os.path.normcase(str(target)), int(st.st_mtime_ns), int(st.st_size))
        with _PRIORS_CACHE_LOCK:
            if _PRIORS_CACHE_KEY == cache_key:
                return dict(_PRIORS_CACHE_VAL)
    except OSError:
        return {}
    try:
        cfg = ConfigFile.read(target, limit=1024 * 1024)
    except (OSError, ConfigError, UnicodeError):
        return {}
    values: dict[str, str] = {}
    for match in _CFG_LINE.finditer(cfg.text):
        key = match.group(1).casefold()
        if key not in values:
            values[key] = match.group(2)[1:-1]
    out: dict[str, Any] = {}
    cb = values.get("colorblind_mode")
    if cb is not None and cb.isdigit():
        out["colorblind_mode"] = cb
    rot = values.get("hud_setting_minimaprotate")
    if rot in ("0", "1"):
        out["minimap_rotate"] = rot == "1"
    if cache_key is not None:
        with _PRIORS_CACHE_LOCK:
            _PRIORS_CACHE_KEY = cache_key
            _PRIORS_CACHE_VAL = dict(out)
    return out


def _ota_active_crnn_path() -> Path | None:
    """检查内测通道下已验证的热更新识别权重路径"""
    try:
        import beta_gate_config

        if not getattr(beta_gate_config, "BETA_GATE_ENABLED", False):
            return None
        import beta_ota

        active = beta_ota.active_weight_path("crnn")
        if active is None:
            return None
        cand = Path(active)
        if cand.is_file():
            return cand
    except Exception:
        return None
    return None


def candidate_model_dirs(extra_dir: str | Path | None = None) -> list[Path]:
    dirs: list[Path] = []
    if extra_dir:
        dirs.append(Path(extra_dir).expanduser())
    env_dir = os.environ.get(ENV_MODEL_DIR, "").strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    if _ota_active_crnn_path() is not None:
        dirs.append(DATA_DIR / "models" / "evo_crnn_ota")
    dirs.append(DATA_DIR / "models" / "evo_crnn")
    dirs.append(EXE_DIR / "models" / "evo_crnn")
    seen: set[str] = set()
    unique: list[Path] = []
    for d in dirs:
        key = os.path.normcase(str(d))
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _meta_path_for(model_path: Path) -> Path:
    return model_path.with_suffix(model_path.suffix + ".meta.json")


def _pick_variant_in_dir(
    folder: Path,
    variant: str,
    colorblind_mode: str | None,
) -> Path | None:
    if not folder.is_dir():
        return None
    if variant not in (VARIANT_AUTO, VARIANT_BG_DIST, VARIANT_PCA_FAST):
        explicit = folder / variant
        if explicit.is_file():
            return explicit
        return None

    if variant in (VARIANT_AUTO, VARIANT_BG_DIST):
        for name in DEFAULT_SLIM_NAMES:
            cand = folder / name
            if cand.is_file():
                return cand

    prefer_pca = variant == VARIANT_PCA_FAST or (
        variant == VARIANT_AUTO and colorblind_mode not in (None, "", "0")
    )
    order = (
        (*DEFAULT_PCA_FAST_NAMES, *DEFAULT_BG_DIST_NAMES)
        if prefer_pca
        else (*DEFAULT_BG_DIST_NAMES, *DEFAULT_PCA_FAST_NAMES)
    )
    for name in order:
        cand = folder / name
        if cand.is_file():
            return cand

    onnx_files = sorted(folder.glob("*.onnx"))
    if not onnx_files:
        return None
    if variant in (VARIANT_BG_DIST, VARIANT_PCA_FAST):
        tag = "pca" if variant == VARIANT_PCA_FAST else "bg_dist"
        for cand in onnx_files:
            if tag in cand.name.lower():
                return cand
    with_meta = [p for p in onnx_files if _meta_path_for(p).is_file()]
    return with_meta[0] if with_meta else onnx_files[0]


def resolve_model_path(
    model_dir: str | Path | None = None,
    *,
    variant: str | None = None,
    colorblind_mode: str | None = None,
) -> Path | None:
    """按热插拔目录优先级与变体偏好定位模型权重 找不到时返回空值"""
    if model_dir is not None:
        direct = Path(model_dir).expanduser()
        if direct.is_file() and direct.suffix.lower() == ".onnx":
            return direct
    chosen_variant = (
        str(variant).strip()
        if variant is not None and str(variant).strip()
        else os.environ.get(ENV_VARIANT, VARIANT_AUTO).strip() or VARIANT_AUTO
    )
    if model_dir is None and not os.environ.get(ENV_MODEL_DIR, "").strip():
        ota_path = _ota_active_crnn_path()
        if ota_path is not None and chosen_variant == VARIANT_AUTO:
            return ota_path
    for folder in candidate_model_dirs(model_dir):
        found = _pick_variant_in_dir(folder, chosen_variant, colorblind_mode)
        if found is not None:
            return found
    return None


def _border_pixels_bgr(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    bh = min(2, max(1, h // 6))
    parts = [bgr[:bh, :, :].reshape(-1, 3), bgr[h - bh :, :, :].reshape(-1, 3)]
    if w >= 4:
        parts.append(bgr[:, :1, :].reshape(-1, 3))
    return np.concatenate(parts, axis=0)


def _bg_color_dist_plane(bgr: np.ndarray) -> np.ndarray:
    border = _border_pixels_bgr(bgr)
    bg = np.median(border, axis=0).astype(np.float32)
    diff = bgr.astype(np.float32) - bg
    dist = np.sqrt(np.mean(diff * diff, axis=2))
    return np.clip(dist, 0.0, 255.0).astype(np.float32, copy=False)


def _pca_1d_plane(bgr: np.ndarray, fast: bool = True) -> np.ndarray:
    h, w = bgr.shape[:2]
    sample = (bgr[::2, ::2, :] if fast else bgr).reshape(-1, 3).astype(np.float32)
    mean = sample.mean(axis=0, keepdims=True)
    centered = sample - mean
    cov = (centered.T @ centered) / max(float(sample.shape[0]), 1.0)
    _, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, -1]
    proj = ((bgr.reshape(-1, 3).astype(np.float32) - mean) @ axis).reshape(h, w)

    bh = min(2, max(1, h // 6))
    border_proj = np.concatenate([proj[:bh, :].ravel(), proj[h - bh :, :].ravel()])
    bg_val = float(np.median(border_proj))
    y1, y2 = h // 5, max(h // 5 + 1, h - h // 5)
    center = proj[y1:y2, :]
    hi_dev = float(np.percentile(center, 95)) - bg_val
    lo_dev = bg_val - float(np.percentile(center, 5))
    if lo_dev > hi_dev:
        proj = -proj
    p_min = float(proj.min())
    p_max = float(proj.max())
    if p_max - p_min < 1e-6:
        return np.zeros((h, w), dtype=np.float32)
    if fast:
        return np.clip((proj - p_min) * PCA_RMS_SCALE, 0.0, 255.0).astype(np.float32, copy=False)
    return ((proj - p_min) / (p_max - p_min) * 255.0).astype(np.float32, copy=False)


def _fast_u8_quantile_norm(plane: np.ndarray, min_span: float = BG_DIST_MIN_SPAN) -> np.ndarray:
    u8 = np.clip(plane, 0.0, 255.0).astype(np.uint8)
    hist = np.bincount(u8.ravel(), minlength=256)
    cdf = hist.cumsum()
    n = int(cdf[-1])
    lo = int(np.searchsorted(cdf, max(1, int(n * 0.02))))
    hi = int(np.searchsorted(cdf, max(1, int(n * 0.98))))
    denom = max(float(hi - lo), float(min_span))
    return np.clip((u8.astype(np.float32) - float(lo)) * (1.0 / denom), 0.0, 1.0).astype(np.float32, copy=False)


def crop_bgr_to_tensor(
    bgr: np.ndarray,
    *,
    height: int = 32,
    width: int = 96,
    input_mode: str = "1ch_bg_dist_zpad",
    min_span: float = BG_DIST_MIN_SPAN,
) -> np.ndarray:
    """将单格 BGR 裁片转换为与 EVO-CRNN v2.1 字节级一致的 [C, H, W] float32 张量。"""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0 or bgr.shape[0] == 0 or bgr.shape[1] == 0:
        raise ValueError("Empty crop passed to crop_bgr_to_tensor")
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    elif bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

    h, w = bgr.shape[:2]
    new_w = max(1, min(width, round(w * height / h)))
    interp = cv2.INTER_AREA if h > height else cv2.INTER_LINEAR

    if input_mode in ("1ch_bg_dist_zpad", "1ch_bg_dist"):
        planes = [_bg_color_dist_plane(bgr)]
    elif input_mode == "1ch_pca_fast":
        planes = [_pca_1d_plane(bgr, fast=True)]
    elif input_mode == "1ch_pca":
        planes = [_pca_1d_plane(bgr, fast=False)]
    elif input_mode == "1ch_gray":
        planes = [cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)]
    elif input_mode == "1ch_max_rgb":
        planes = [bgr.max(axis=2).astype(np.float32)]
    elif input_mode in ("2ch_orig", "2ch_aligned"):
        planes = [
            cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32),
            bgr.max(axis=2).astype(np.float32),
        ]
    else:
        raise ValueError(f"Unsupported input_mode={input_mode!r}")

    use_fast_zpad = input_mode in ("1ch_bg_dist_zpad", "1ch_pca_fast")
    prepared: list[np.ndarray] = []
    for plane in planes:
        small = cv2.resize(plane, (new_w, height), interpolation=interp)
        if use_fast_zpad:
            norm_valid = _fast_u8_quantile_norm(small, min_span=min_span)
            if new_w < width:
                normalized = np.zeros((height, width), dtype=np.float32)
                normalized[:, :new_w] = norm_valid
            else:
                normalized = norm_valid
        else:
            if new_w < width:
                small = cv2.copyMakeBorder(small, 0, 0, 0, width - new_w, cv2.BORDER_REPLICATE)
            x = small.astype(np.float32) / 255.0
            lo, hi = np.percentile(x, 2), np.percentile(x, 98)
            normalized = np.clip((x - lo) / max(float(hi - lo), 0.1), 0.0, 1.0).astype(np.float32, copy=False)
        prepared.append(normalized)
    return np.stack(prepared, axis=0).astype(np.float32, copy=False)


@dataclass(frozen=True)
class DecodedField:
    text: str
    confidence: float
    valid_prob: float
    grammar_ok: bool
    grammar_delta: float
    rejected: bool


def normalize_logits_to_tbc(logits: np.ndarray) -> np.ndarray:
    if logits.ndim == 4:
        if logits.shape[2] != 1:
            raise ValueError(f"Expected 4D logits height==1, got {logits.shape}")
        return np.transpose(logits[:, :, 0, :], (2, 0, 1))
    if logits.ndim == 3:
        return logits
    raise ValueError(f"Unsupported logits shape: {logits.shape}")


_FIELD_MASK_CACHE: dict[tuple[str, str], np.ndarray] = {}


def _get_field_mask(kind: str, charset: str) -> np.ndarray:
    """获取或缓存指定字段类型的字符对数掩码"""
    key = (kind, charset)
    cached = _FIELD_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    c2i, _ = charset_maps(charset)
    mask = np.full((len(charset) + 1,), -1e9, dtype=np.float32)
    mask[BLANK_INDEX] = 0.0
    allowed = FIELD_ALLOWED_CHARS.get(kind, charset)
    for ch in allowed:
        idx = c2i.get(ch)
        if idx is not None:
            mask[idx] = 0.0
    _FIELD_MASK_CACHE[key] = mask
    return mask


def _build_mask(kind: str, charset: str) -> np.ndarray:
    return _get_field_mask(kind, charset).copy()


def _greedy_span_decode_fast(
    indices: list[int],
    top_probs: list[float],
    blank_probs: list[float],
    i2c: dict[int, str],
) -> tuple[str, float]:
    """单趟游程扫描解码时间序列 返回文本与最弱跨度置信度"""
    chars: list[str] = []
    min_conf = 2.0
    prev = -1
    run_peak = 0.0
    run_blank_prod = 1.0
    for idx, p, pb in zip(indices, top_probs, blank_probs):
        if idx != prev:
            if prev > 0:
                sc = run_peak * (1.0 - run_blank_prod)
                if sc < min_conf:
                    min_conf = sc
            if idx != 0:
                chars.append(i2c[idx])
                run_peak = p
                run_blank_prod = pb
            else:
                run_peak = 0.0
                run_blank_prod = 1.0
            prev = idx
        elif idx != 0:
            if p > run_peak:
                run_peak = p
            run_blank_prod *= pb
    if prev > 0:
        sc = run_peak * (1.0 - run_blank_prod)
        if sc < min_conf:
            min_conf = sc
    if not chars:
        return "", 0.0
    return "".join(chars), float(min_conf)


def _greedy_span_decode(
    log_probs: np.ndarray,
    probs: np.ndarray,
    i2c: dict[int, str],
) -> tuple[str, float]:
    indices = log_probs.argmax(axis=1)
    t_idx = np.arange(len(indices))
    return _greedy_span_decode_fast(
        indices.tolist(),
        probs[t_idx, indices].tolist(),
        probs[:, BLANK_INDEX].tolist(),
        i2c,
    )


def _grammar_valid(kind: str, text: str) -> bool:
    if not text:
        return False
    pat = FIELD_GRAMMAR_RE.get(kind)
    if pat is not None and not pat.fullmatch(text):
        return False
    if kind == "compass_heading":
        return 0 <= int(text) <= 359
    return True


def decode_batch_v2(
    logits: np.ndarray,
    *,
    fields: list[str | None] | None = None,
    valid_logits: np.ndarray | None = None,
    charset: str = CHARSET_V2,
    min_conf: float = 0.65,
    min_valid_prob: float = 0.45,
    max_grammar_penalty: float = 4.5,
    enforce_grammar: bool = True,
) -> list[DecodedField]:
    """批量字段掩码解码 采用对数和指数代数消元与单趟向量化提速"""
    tbc = normalize_logits_to_tbc(logits).astype(np.float32, copy=False)
    _, batch_size, _ = tbc.shape
    if batch_size == 0:
        return []
    charset = resolve_charset(charset)
    _, i2c = charset_maps(charset)
    field_list = fields if fields is not None else [None] * batch_size

    if valid_logits is not None:
        v_flat = np.asarray(valid_logits, dtype=np.float32).reshape(-1)
        v_probs = (1.0 / (1.0 + np.exp(-np.clip(v_flat, -40.0, 40.0)))).tolist()
    else:
        v_probs = [1.0] * batch_size

    kinds = [field_kind_for_name(field_list[b]) for b in range(batch_size)]
    masks_bc = np.stack([_get_field_mask(k, charset) for k in kinds], axis=0)
    masked_tbc = tbc + masks_bc[None, :, :]

    # 空白类恒允许故掩码最大值即选中类原始对数几率 直接求出语法偏移与最大类概率
    raw_max_tb = tbc.max(axis=2)
    chosen_tb = masked_tbc.argmax(axis=2)
    m_max_tb = masked_tbc.max(axis=2)
    grammar_deltas = (m_max_tb - raw_max_tb).sum(axis=0).tolist()

    m_exp = np.exp(masked_tbc - m_max_tb[:, :, None])
    top_probs_tb = 1.0 / np.maximum(m_exp.sum(axis=2), 1e-12)
    blank_probs_tb = m_exp[:, :, BLANK_INDEX] * top_probs_tb

    chosen_bt = chosen_tb.T.tolist()
    top_bt = top_probs_tb.T.tolist()
    blank_bt = blank_probs_tb.T.tolist()

    outputs: list[DecodedField] = []
    for b in range(batch_size):
        text, conf = _greedy_span_decode_fast(chosen_bt[b], top_bt[b], blank_bt[b], i2c)
        grammar_delta = float(grammar_deltas[b])
        grammar_ok = _grammar_valid(kinds[b], text)
        v_prob = float(v_probs[b])
        rejected = (
            (not text)
            or (v_prob < min_valid_prob)
            or (conf < min_conf)
            or (enforce_grammar and not grammar_ok)
            or (grammar_delta < -max_grammar_penalty)
        )
        outputs.append(
            DecodedField(
                text=text,
                confidence=round(conf, 4),
                valid_prob=round(v_prob, 4),
                grammar_ok=grammar_ok,
                grammar_delta=round(grammar_delta, 4),
                rejected=rejected,
            )
        )
    return outputs


class CrnnInferencer:
    """热插拔 ConvCTCv2 推理器 优先按 meta.json 自动对齐前处理与阈值。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        backend: str = "auto",
        threads: int = 1,
    ) -> None:
        resolved = Path(model_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        meta_path = _meta_path_for(resolved)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        self.model_path = resolved
        self.meta = meta
        self.has_valid_head = bool(meta.get("has_valid_head", False))
        self.charset = resolve_charset(meta.get("charset"))
        self.dynamic_width = bool(meta.get("dynamic_width", True))
        self.input_height = int(meta.get("input_height", 32))
        self.input_width = int(meta.get("input_width", 128))
        self.input_mode = str(meta.get("input_mode") or "1ch_bg_dist_zpad")
        self.norm_min_span = float(meta.get("norm_min_span", BG_DIST_MIN_SPAN))
        cal = meta.get("calibrated_thresholds") or {}
        self.default_min_conf = float(cal.get("min_conf", 0.72))
        self.default_min_valid_prob = float(cal.get("min_valid_prob", 0.45))

        chosen = str(backend).lower()
        if chosen not in ("auto", "cv2", "ort"):
            raise ValueError(f"Unsupported backend={backend!r}")
        if chosen == "ort" and ort is None:
            raise ImportError("onnxruntime is not installed")
        self.requested_backend = "cv2" if chosen == "auto" else chosen
        self.backend = self.requested_backend
        self.backend_fallback = False
        self._lock = threading.Lock()
        self.session = None
        self.input_name = "input"
        self.output_names = ["logits", "valid_logit"] if self.has_valid_head else ["logits"]
        self._cv2_nets: dict[int, cv2.dnn.Net] = {}
        self._raw_bytes: bytes | None = None

        raw = resolved.read_bytes()
        if self.backend == "cv2":
            try:
                cv2.setNumThreads(int(threads))
                self._raw_bytes = raw
                self._get_cv2_net(self.input_width)
            except Exception:
                # 默认自动模式优先走 cv2 失败且存在 ort 时回退
                if chosen != "auto" or ort is None:
                    raise
                self.backend = "ort"
                self.backend_fallback = True
                self._cv2_nets.clear()
                self._raw_bytes = None
        if self.backend == "ort":
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(threads)
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            # 此处有意为之 读入内存字节规避 Windows 中文路径 ORT 初始化失败
            self.session = ort.InferenceSession(raw, sess_options=opts, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
        _bump_crnn_load_count()

    def _get_cv2_net(self, width: int) -> cv2.dnn.Net:
        net = self._cv2_nets.get(width)
        if net is None:
            raw = self._raw_bytes if self._raw_bytes is not None else self.model_path.read_bytes()
            raw_u8 = np.frombuffer(raw, dtype=np.uint8)
            try:
                net = cv2.dnn.readNetFromONNX(raw_u8)
            except Exception:
                net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self._cv2_nets[width] = net
        return net

    def model_summary(self) -> dict[str, Any]:
        return {
            "release_version": self.meta.get("release_version") or "unknown",
            "arch": self.meta.get("arch") or "conv_ctc_v2",
            "input_mode": self.input_mode,
            "preprocess_version": self.meta.get("preprocess_version", 2),
            "norm_min_span": self.norm_min_span,
            "backend": self.backend,
            "filename": self.model_path.name,
        }

    def infer_crops(
        self,
        crops_bgr: list[np.ndarray],
        *,
        fields: list[str | None] | None = None,
        width: int | str | None = None,
        min_conf: float | None = None,
        min_valid_prob: float | None = None,
        enforce_grammar: bool = True,
    ) -> list[DecodedField]:
        if not crops_bgr:
            return []
        eff_conf = self.default_min_conf if min_conf is None else float(min_conf)
        eff_valid = self.default_min_valid_prob if min_valid_prob is None else float(min_valid_prob)
        if width == "auto" and self.dynamic_width:
            target_w = select_width_bucket(crops_bgr, height=self.input_height)
        elif width is not None and width != "auto" and self.dynamic_width:
            target_w = int(width)
        else:
            target_w = self.input_width
        tensors = [
            crop_bgr_to_tensor(
                crop,
                height=self.input_height,
                width=target_w,
                input_mode=self.input_mode,
                min_span=self.norm_min_span,
            )
            for crop in crops_bgr
        ]
        batch = np.stack(tensors, axis=0).astype(np.float32, copy=False)
        with self._lock:
            if self.backend == "ort":
                assert self.session is not None
                outs = self.session.run(None, {self.input_name: batch})
                logits = outs[0]
                valid_logits = outs[1] if len(outs) > 1 else None
            else:
                net = self._get_cv2_net(int(batch.shape[3]))
                net.setInput(batch)
                if self.has_valid_head:
                    outs = net.forward(self.output_names)
                    logits, valid_logits = outs[0], outs[1]
                else:
                    logits, valid_logits = net.forward(), None
        return decode_batch_v2(
            logits,
            fields=fields,
            valid_logits=valid_logits,
            charset=self.charset,
            min_conf=eff_conf,
            min_valid_prob=eff_valid,
            enforce_grammar=enforce_grammar,
        )


def select_width_bucket(
    crops_bgr: list[np.ndarray],
    *,
    height: int = 32,
    buckets: tuple[int, ...] = DEFAULT_WIDTH_BUCKETS,
    min_right_pad: int = 8,
    max_width: int = 128,
) -> int:
    """按批次最大等比宽度选择最小分桶宽度"""
    max_nw = 1
    for crop in crops_bgr:
        if crop is None or crop.size == 0 or crop.ndim < 2:
            continue
        ch, cw = int(crop.shape[0]), int(crop.shape[1])
        if ch <= 0 or cw <= 0:
            continue
        nw = max(1, round(cw * int(height) / ch))
        if nw > max_nw:
            max_nw = nw
    need_w = max_nw + max(0, int(min_right_pad))
    valid = sorted(int(b) for b in buckets if int(b) <= int(max_width))
    for b in valid:
        if b >= need_w:
            return b
    return int(max_width)


_CRNN_LOAD_LOCK = threading.Lock()
_CRNN_LOAD_COUNT = 0
_PREFERRED_BACKEND: str | None = None
_POLICY_MAIN_CRNN_MODE: str | None = None


def _bump_crnn_load_count() -> None:
    """线程安全递增识别器加载计数"""
    global _CRNN_LOAD_COUNT
    with _CRNN_LOAD_LOCK:
        _CRNN_LOAD_COUNT += 1


def get_crnn_load_count() -> int:
    """返回当前进程成功加载识别器的累计次数"""
    with _CRNN_LOAD_LOCK:
        return _CRNN_LOAD_COUNT


def set_preferred_crnn_backend(backend: str | None) -> None:
    """设置共享识别器默认推理后端"""
    global _PREFERRED_BACKEND
    if backend is None:
        new_norm = None
    else:
        new_norm = str(backend).strip().lower()
        if new_norm not in ("auto", "cv2", "ort"):
            raise ValueError(f"Unsupported backend={backend!r}")
    with _SHARED_INF_LOCK:
        prev = _PREFERRED_BACKEND
        _PREFERRED_BACKEND = new_norm
        # 切换首选后端时释放不匹配的缓存会话 避免双后端同时常驻
        if prev != new_norm:
            target = "cv2" if new_norm == "auto" else new_norm
            if target is not None:
                stale_keys = [
                    k for k, inst in _SHARED_INF_CACHE.items()
                    if inst is not None and str(getattr(inst, "backend", "") or "").strip().lower() != target
                ]
                for k in stale_keys:
                    del _SHARED_INF_CACHE[k]
                    _SHARED_INF_CB.pop(k, None)


def set_policy_crnn_mode(mode: str | None) -> None:
    """设置策略下发的主链路识别模式"""
    global _POLICY_MAIN_CRNN_MODE
    _POLICY_MAIN_CRNN_MODE = str(mode).strip().lower() if mode is not None else None


def _normalize_crnn_mode(raw: str) -> str:
    val = raw.strip().lower()
    if val == "shadow":
        return "shadow"
    if val in ("off", "0", "false", "no", "disable", "disabled"):
        return "off"
    if val == "primary_audit":
        return "primary_audit"
    return "primary"


def main_crnn_mode() -> str:
    """读取主链路识别模式 环境变量优先于策略模式"""
    env_val = os.environ.get(ENV_MAIN_CRNN, "").strip()
    if env_val:
        return _normalize_crnn_mode(env_val)
    if _POLICY_MAIN_CRNN_MODE:
        return _normalize_crnn_mode(_POLICY_MAIN_CRNN_MODE)
    return "primary"


_SHARED_INF_LOCK = threading.Lock()
_SHARED_INF_CACHE: dict[Any, CrnnInferencer | None] = {}
_SHARED_INF_CB: dict[Any, str | None] = {}


def get_shared_crnn_inferencer(
    model_dir: str | Path | None = None,
    *,
    backend: str | None = None,
) -> CrnnInferencer | None:
    """按解析后的模型目录与推理后端缓存进程级识别器单例"""
    norm_dir: str | None = None
    if model_dir is not None:
        norm_dir = os.path.normcase(str(Path(model_dir).expanduser().resolve()))
    eff_backend = str(backend or _PREFERRED_BACKEND or "auto").strip().lower()
    key = (norm_dir, eff_backend)
    # 锁内完成路径核验 查表与初始化 杜绝多线程重复创建或复用旧权重
    with _SHARED_INF_LOCK:
        cur_cb = read_game_priors().get("colorblind_mode")
        if key in _SHARED_INF_CACHE:
            cached = _SHARED_INF_CACHE[key]
            target_path = resolve_model_path(model_dir, colorblind_mode=cur_cb)
            if cached is None:
                if target_path is None:
                    return None
            else:
                cached_path = getattr(cached, "model_path", None)
                if cached_path is None:
                    return cached
                if (
                    target_path is not None
                    and os.path.normcase(str(cached_path)) == os.path.normcase(str(target_path.expanduser().resolve()))
                ):
                    return cached
            del _SHARED_INF_CACHE[key]
            _SHARED_INF_CB.pop(key, None)
        inst = load_hot_inferencer(
            model_dir=model_dir,
            colorblind_mode=cur_cb,
            backend=eff_backend,
            threads=1,
        )
        _SHARED_INF_CACHE[key] = inst
        _SHARED_INF_CB[key] = cur_cb
        return inst


def get_shared_backend_fallback(*, requested_backend: str | None = None) -> bool | None:
    """只读缓存实例判断实际推理后端是否相对请求后端发生回退"""
    req = str(requested_backend or _PREFERRED_BACKEND or "cv2").strip().lower()
    if req == "auto":
        req = "cv2"
    with _SHARED_INF_LOCK:
        loaded = [inst for inst in _SHARED_INF_CACHE.values() if inst is not None]
    if not loaded:
        return None
    for inst in loaded:
        if getattr(inst, "backend_fallback", False):
            return True
        actual = str(getattr(inst, "backend", "") or "").strip().lower()
        if actual and req in ("cv2", "ort") and actual != req:
            return True
    return False


def reset_shared_crnn_inferencer(*, reset_count: bool = False) -> None:
    """清空共享识别器缓存 供单测隔离使用"""
    global _CRNN_LOAD_COUNT
    with _SHARED_INF_LOCK:
        _SHARED_INF_CACHE.clear()
        _SHARED_INF_CB.clear()
    if reset_count:
        with _CRNN_LOAD_LOCK:
            _CRNN_LOAD_COUNT = 0


def load_hot_inferencer(
    model_dir: str | Path | None = None,
    *,
    variant: str | None = None,
    colorblind_mode: str | None = None,
    backend: str = "auto",
    threads: int = 1,
) -> CrnnInferencer | None:
    """尝试热加载模型权重 缺权重或读取失败时返回 None 绝不阻断宿主流程。"""
    if colorblind_mode is None:
        colorblind_mode = read_game_priors().get("colorblind_mode")
    path = resolve_model_path(model_dir, variant=variant, colorblind_mode=colorblind_mode)
    if path is None:
        return None
    try:
        return CrnnInferencer(path, backend=backend, threads=threads)
    except Exception:
        return None


@dataclass(frozen=True)
class FightWindow:
    fight_id: int
    segment_id: int
    t_start: float
    t_last: float
    total_damage: int
    hits_count: int
    kills_gained: int
    assists_gained: int
    peak_dps_3s: float
    effective_dps: float
    primary_weapon: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InkMaskDiff:
    """抗半透明背景像素变化门控 单帧约 0.05 ms。"""

    def __init__(
        self,
        deadzone: float = 22.0,
        trigger_thresh: float = 14.0,
        downsample: int = 2,
    ) -> None:
        self.deadzone = float(deadzone)
        self.trigger_thresh = float(trigger_thresh)
        self.downsample = max(1, int(downsample))
        self._prev_masks: dict[str, np.ndarray] = {}

    def ink_mask(self, bgr: np.ndarray) -> np.ndarray:
        if bgr is None or bgr.size == 0 or bgr.shape[0] == 0 or bgr.shape[1] == 0:
            return np.zeros((0, 0), dtype=np.float32)
        if bgr.ndim == 3:
            c = bgr.shape[2]
            if c == 1:
                gray = bgr[:, :, 0]
            elif c == 4:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGRA2GRAY)
            else:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = bgr
        h, w = gray.shape[:2]
        if self.downsample > 1 and h >= 12 and w >= 12:
            gray = cv2.resize(
                gray,
                (max(4, w // self.downsample), max(4, h // self.downsample)),
                interpolation=cv2.INTER_AREA,
            )
        gf = gray.astype(np.float32)
        blur = cv2.boxFilter(gf, ddepth=-1, ksize=(5, 5), borderType=cv2.BORDER_REPLICATE)
        return np.maximum(0.0, np.abs(gf - blur) - self.deadzone)

    def block_max_diff(self, mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        if mask_a.size == 0 or mask_b.size == 0:
            return 0.0
        if mask_a.shape != mask_b.shape:
            return 255.0
        diff = np.abs(mask_a - mask_b)
        h, w = diff.shape[:2]
        pooled = cv2.blur(diff, (2, 2)) if (h >= 2 and w >= 2) else diff
        return float(pooled.max()) if pooled.size else 0.0

    def dirty_fields(
        self,
        crops: dict[str, np.ndarray],
        *,
        force_all: bool = False,
        force_fields: set[str] | None = None,
    ) -> tuple[list[str], dict[str, float]]:
        dirty: list[str] = []
        scores: dict[str, float] = {}
        forced = force_fields or set()
        for name, bgr in crops.items():
            mask = self.ink_mask(bgr)
            prev = self._prev_masks.get(name)
            score = 255.0 if prev is None else self.block_max_diff(mask, prev)
            scores[name] = round(score, 2)
            if force_all or (name in forced) or prev is None or score > self.trigger_thresh:
                dirty.append(name)
                self._prev_masks[name] = mask
        return dirty, scores

    def reset(self) -> None:
        self._prev_masks.clear()


class DamageStreamTracker:
    """双水位单调棘轮 防向下遮挡毛刺与单帧向上误读锁死下界。"""

    def __init__(
        self,
        instant_cap: int = 220,
        hold_cap: int = 650,
        agree_tol: int = 150,
    ) -> None:
        self.instant_cap = int(instant_cap)
        self.hold_cap = int(hold_cap)
        self.agree_tol = int(agree_tol)
        self.reset()

    def reset(self) -> None:
        self.damage_committed: int = 0
        self.kills_committed: int = 0
        self.assists_committed: int = 0
        self.participation_committed: int = 0
        self._pending_dmg: tuple[float, int] | None = None
        self._big_jump_hist: list[tuple[float, int]] = []
        self._pending_counters: dict[str, tuple[float, int]] = {}

    def _update_small(self, name: str, raw_val: int | None, t_sec: float, committed: int) -> tuple[int, int]:
        if raw_val is None or raw_val < committed:
            return committed, 0
        delta = raw_val - committed
        if delta == 0:
            self._pending_counters.pop(name, None)
            return committed, 0
        prev = self._pending_counters.get(name)
        if delta <= 3:
            if prev is not None and raw_val >= prev[1]:
                confirmed = prev[1]
                if raw_val == confirmed:
                    self._pending_counters.pop(name, None)
                else:
                    self._pending_counters[name] = (t_sec, raw_val)
                return confirmed, confirmed - committed
            self._pending_counters[name] = (t_sec, raw_val)
            return committed, 0
        if prev is not None and abs(raw_val - prev[1]) <= 2:
            confirmed = min(raw_val, prev[1])
            self._pending_counters.pop(name, None)
            return confirmed, confirmed - committed
        self._pending_counters[name] = (t_sec, raw_val)
        return committed, 0

    def update(
        self,
        t_sec: float,
        *,
        damage: int | None = None,
        kills: int | None = None,
        assists: int | None = None,
        participation: int | None = None,
    ) -> dict[str, int]:
        k_new, dk = self._update_small("kills", kills, t_sec, self.kills_committed)
        a_new, da = self._update_small("assists", assists, t_sec, self.assists_committed)
        p_new, dp = self._update_small("participation", participation, t_sec, self.participation_committed)
        self.kills_committed, self.assists_committed, self.participation_committed = k_new, a_new, p_new

        dd = 0
        if damage is not None:
            d_raw = int(damage)
            if self._pending_dmg is not None:
                _, p_val = self._pending_dmg
                if d_raw >= p_val:
                    dd += p_val - self.damage_committed
                    self.damage_committed = p_val
                    self._pending_dmg = None
                    self._big_jump_hist.clear()
                elif d_raw == self.damage_committed:
                    self._pending_dmg = None
                    return {"delta_damage": dd, "delta_kills": dk, "delta_assists": da, "delta_participation": dp}
                elif d_raw < self.damage_committed:
                    return {"delta_damage": dd, "delta_kills": dk, "delta_assists": da, "delta_participation": dp}
                else:
                    dd += d_raw - self.damage_committed
                    self.damage_committed = d_raw
                    self._pending_dmg = None
                    return {"delta_damage": dd, "delta_kills": dk, "delta_assists": da, "delta_participation": dp}

            delta = d_raw - self.damage_committed
            if delta <= 0:
                self._big_jump_hist.clear()
            elif delta <= self.hold_cap:
                self._pending_dmg = (t_sec, d_raw)
                self._big_jump_hist.clear()
            else:
                self._big_jump_hist.append((t_sec, d_raw))
                if len(self._big_jump_hist) >= 2:
                    _, prev_v = self._big_jump_hist[-2]
                    if abs(d_raw - prev_v) <= self.agree_tol and d_raw >= prev_v:
                        dd += d_raw - self.damage_committed
                        self.damage_committed = d_raw
                        self._big_jump_hist.clear()
                    else:
                        self._big_jump_hist = [(t_sec, d_raw)]

        return {"delta_damage": dd, "delta_kills": dk, "delta_assists": da, "delta_participation": dp}

    def flush(self) -> dict[str, int]:
        """终局冲刷：若末尾停留的待确认增幅落在合理单次交火上限内则一并结算。"""
        dd = 0
        if self._pending_dmg is not None:
            _, p_val = self._pending_dmg
            if 0 < p_val - self.damage_committed <= self.instant_cap:
                dd = p_val - self.damage_committed
                self.damage_committed = p_val
            self._pending_dmg = None
        return {"delta_damage": dd, "delta_kills": 0, "delta_assists": 0, "delta_participation": 0}


class FightSegmenter:
    """滑动窗口 DPS 3s/5s 与离散交火波次分段器。"""

    def __init__(self, gap_timeout: float = 12.0, tick_dt: float = 0.30) -> None:
        self.gap_timeout = float(gap_timeout)
        self.tick_dt = float(tick_dt)
        self.reset()

    def reset(self) -> None:
        self._ring: deque[tuple[float, int]] = deque()
        self._fight_id = 0
        self._active: dict[str, Any] | None = None
        self.completed_fights: list[FightWindow] = []

    def _prune(self, now: float) -> None:
        cutoff = now - 15.0
        while self._ring and self._ring[0][0] < cutoff:
            self._ring.popleft()

    def rolling_dps(self, now: float, window_sec: float = 3.0) -> float:
        self._prune(now)
        lo = now - window_sec
        dmg = sum(d for t, d in self._ring if t > lo)
        return round(dmg / max(window_sec, 0.5), 2)

    def _close_active(self) -> FightWindow | None:
        if self._active is None:
            return None
        a = self._active
        dur = max((a["t_last"] - a["t_start"]) + self.tick_dt, 1.0)
        fw = FightWindow(
            fight_id=a["fight_id"],
            segment_id=a["segment_id"],
            t_start=round(a["t_start"], 3),
            t_last=round(a["t_last"], 3),
            total_damage=a["total_damage"],
            hits_count=a["hits_count"],
            kills_gained=a["kills_gained"],
            assists_gained=a["assists_gained"],
            peak_dps_3s=round(a["peak_dps_3s"], 2),
            effective_dps=round(a["total_damage"] / dur, 2),
        )
        self.completed_fights.append(fw)
        self._active = None
        return fw

    def ingest(
        self,
        t_sec: float,
        *,
        segment_id: int = 0,
        delta_damage: int = 0,
        delta_kills: int = 0,
        delta_assists: int = 0,
    ) -> None:
        if self._active is not None:
            same_seg = self._active["segment_id"] == segment_id
            if not same_seg or (t_sec - self._active["t_last"]) >= self.gap_timeout:
                self._close_active()

        # 此处有意为之 仅真实伤害增量才新开交火波次 避免延迟补刀或助攻单独产生 0 伤害伪波次
        if delta_damage > 0:
            self._ring.append((t_sec, int(delta_damage)))
            dps3 = self.rolling_dps(t_sec, 3.0)
            if self._active is None:
                self._fight_id += 1
                self._active = {
                    "fight_id": self._fight_id,
                    "segment_id": int(segment_id),
                    "t_start": t_sec,
                    "t_last": t_sec,
                    "total_damage": int(delta_damage),
                    "hits_count": 1,
                    "kills_gained": int(delta_kills),
                    "assists_gained": int(delta_assists),
                    "peak_dps_3s": dps3,
                }
            else:
                self._active["t_last"] = t_sec
                self._active["total_damage"] += int(delta_damage)
                self._active["hits_count"] += 1
                self._active["kills_gained"] += int(delta_kills)
                self._active["assists_gained"] += int(delta_assists)
                self._active["peak_dps_3s"] = max(self._active["peak_dps_3s"], dps3)
        elif self._active is not None and (delta_kills > 0 or delta_assists > 0):
            self._active["t_last"] = t_sec
            self._active["kills_gained"] += int(delta_kills)
            self._active["assists_gained"] += int(delta_assists)

    def flush(self) -> list[FightWindow]:
        self._close_active()
        return list(self.completed_fights)


_CANONICAL_FIELD_MAP = {
    "remaining_squads": "squads_left",
    "players": "players_left",
    "kills": "kills",
    "assists": "assists",
    "participation": "participation",
    "damage": "damage",
    "rp_delta": "rp_delta",
}
_MIN_PATCH_STD = 0.5
_KP_MIN_SPACING = 24
_KP_ORDER = ("skull", "handshake", "participation")
_RP_COLOR_FALLBACK_THRESHOLD = 0.70


def _match_template_guarded(
    search: np.ndarray,
    template: np.ndarray,
    min_std: float = _MIN_PATCH_STD,
    *,
    precomputed_integral: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, tuple[int, int]]:
    """带积分图局部方差门控的模板匹配 拦截纯黑或纯色区域虚假高分"""
    th, tw = template.shape[:2]
    if th > search.shape[0] or tw > search.shape[1]:
        return -1.0, (0, 0)
    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    if precomputed_integral is not None:
        ii, ii2 = precomputed_integral
    else:
        s64 = search.astype(np.float64)
        ii = cv2.integral(s64)
        ii2 = cv2.integral(s64 * s64)
    h_out, w_out = result.shape
    area = float(th * tw)
    win_sum = (
        ii[th : th + h_out, tw : tw + w_out]
        - ii[:h_out, tw : tw + w_out]
        - ii[th : th + h_out, :w_out]
        + ii[:h_out, :w_out]
    )
    win_sq = (
        ii2[th : th + h_out, tw : tw + w_out]
        - ii2[:h_out, tw : tw + w_out]
        - ii2[th : th + h_out, :w_out]
        + ii2[:h_out, :w_out]
    )
    var = np.maximum(0.0, win_sq / area - (win_sum / area) ** 2)
    valid = var >= (min_std * min_std)
    if not np.any(valid):
        return -1.0, (0, 0)
    masked = np.where(valid, result, -1.0)
    _, max_score, _, max_loc = cv2.minMaxLoc(masked)
    return float(max_score), (int(max_loc[0]), int(max_loc[1]))


class CanonicalHudCropper:
    """585x120 规范画布与六图标梯度锚点裁剪器 兼容排位 匹配 外卡与自定义模式"""

    def __init__(
        self,
        assets_dir: Path | None = None,
        *,
        dynamic_remaining_squads: bool = True,
        dynamic_damage_bbox: bool = True,
    ) -> None:
        root = Path(assets_dir) if assets_dir is not None else (CONFIG_DIR / "crnn_hud")
        cfg_path = root / "hud_layout.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(cfg_path)
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        canvas = self.cfg["canvas"]
        self.width = int(canvas["width"])
        self.height = int(canvas["height"])
        self.min_aspect = float(canvas.get("min_aspect_ratio", 4.0))
        self.max_aspect = float(canvas.get("max_aspect_ratio", 9.5))
        self.dynamic_remaining_squads = bool(dynamic_remaining_squads)
        self.dynamic_damage_bbox = bool(dynamic_damage_bbox)
        matcher = self.cfg["matcher"]
        self.blur_ksize = int(matcher.get("blur_ksize", 7))
        self.sobel_ksize = int(matcher.get("sobel_ksize", 3))
        self._templates: dict[str, list[np.ndarray]] = {}
        self._anchor_map: dict[str, dict[str, Any]] = {}
        for anchor in self.cfg["anchors"]:
            self._anchor_map[anchor["name"]] = anchor
            imgs: list[np.ndarray] = []
            for rel in anchor["templates"]:
                tp = root / rel
                raw = np.fromfile(str(tp), dtype=np.uint8)
                tpl = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
                if tpl is not None:
                    imgs.append(tpl.astype(np.float32))
            self._templates[anchor["name"]] = imgs

    def _color_feature_roi(self, bgr_roi: np.ndarray) -> np.ndarray:
        """计算小区域三通道最大梯度幅值 捕获等亮度红蓝色彩边界"""
        mags = []
        for ch in range(3):
            plane = cv2.GaussianBlur(bgr_roi[:, :, ch], (self.blur_ksize, self.blur_ksize), 0)
            dx = cv2.Sobel(plane, cv2.CV_32F, 1, 0, ksize=self.sobel_ksize)
            dy = cv2.Sobel(plane, cv2.CV_32F, 0, 1, ksize=self.sobel_ksize)
            mags.append(cv2.magnitude(dx, dy))
        return np.maximum(np.maximum(mags[0], mags[1]), mags[2])

    def _match_roi_templates(
        self,
        name: str,
        roi: np.ndarray,
        sx1: int,
        sy1: int,
        *,
        precomputed_integral: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[float, tuple[int, int]]:
        best_score = -1.0
        best_xy = (sx1, sy1)
        templates = [
            tpl for tpl in self._templates.get(name, ())
            if roi.shape[0] >= tpl.shape[0] and roi.shape[1] >= tpl.shape[1] and float(tpl.std()) >= 1e-6
        ]
        if not templates:
            return best_score, best_xy
        integral_pair = precomputed_integral
        if integral_pair is None and len(templates) >= 2:
            r64 = roi.astype(np.float64)
            integral_pair = (cv2.integral(r64), cv2.integral(r64 * r64))
        for tpl in templates:
            max_val, max_loc = _match_template_guarded(roi, tpl, precomputed_integral=integral_pair)
            if max_val > best_score:
                best_score = float(max_val)
                best_xy = (sx1 + int(max_loc[0]), sy1 + int(max_loc[1]))
        return best_score, best_xy

    def _detect_anchors(
        self,
        feat: np.ndarray,
        canonical_bgr: np.ndarray | None = None,
    ) -> dict[str, tuple[int, int, float]]:
        canvas_h, canvas_w = feat.shape[:2]
        # 整张规范画布预计算一次积分图 供各锚点搜索框切片复用
        f64 = feat.astype(np.float64)
        feat_ii = cv2.integral(f64)
        feat_ii2 = cv2.integral(f64 * f64)
        standard_hud = canvas_w >= 400 and "player" in self._anchor_map
        priority_names = ("player", "rp", "damage")
        ordered: list[dict[str, Any]] = [
            self._anchor_map[name] for name in priority_names if name in self._anchor_map
        ]
        ordered.extend(a for a in self.cfg["anchors"] if a["name"] not in priority_names)

        # 保存全部候选最优位姿与接受标记 供后续辅助阈值与击杀行左到右排布校验
        raw_det: dict[str, list[Any]] = {}
        for anchor in ordered:
            name = anchor["name"]
            sx1, sy1, sx2, sy2 = (int(v) for v in anchor["search_box"])
            if standard_hud:
                p_info = raw_det.get("player")
                px = int(p_info[0]) if (p_info is not None and p_info[3]) else None
                d_info = raw_det.get("damage")
                dx = int(d_info[0]) if (d_info is not None and d_info[3]) else None
                if name == "damage" and px is not None:
                    sx1 = max(sx1, px - 135)
                    sx2 = min(sx2, px + 45)
                elif name in _KP_ORDER:
                    if dx is not None:
                        sx2 = min(sx2, dx - 6)
                    elif px is not None:
                        sx2 = min(sx2, px - 45)

            sx1 = max(0, min(sx1, canvas_w - 1))
            sy1 = max(0, min(sy1, canvas_h - 1))
            sx2 = max(sx1 + 1, min(sx2, canvas_w))
            sy2 = max(sy1 + 1, min(sy2, canvas_h))
            roi = feat[sy1:sy2, sx1:sx2]
            roi_integral = (
                feat_ii[sy1 : sy2 + 1, sx1 : sx2 + 1],
                feat_ii2[sy1 : sy2 + 1, sx1 : sx2 + 1],
            )
            best_score, best_xy = self._match_roi_templates(
                name, roi, sx1, sy1, precomputed_integral=roi_integral
            )
            # 排位分灰度匹配偏弱时对小框启用三通道色差梯度兜底 防止红粉字压蓝底消隐
            if (
                name == "rp"
                and canonical_bgr is not None
                and canonical_bgr.ndim == 3
                and canonical_bgr.shape[2] >= 3
                and best_score < _RP_COLOR_FALLBACK_THRESHOLD
            ):
                color_roi = self._color_feature_roi(canonical_bgr[sy1:sy2, sx1:sx2])
                c_score, c_xy = self._match_roi_templates(name, color_roi, sx1, sy1)
                if c_score > best_score:
                    best_score, best_xy = c_score, c_xy
            accepted = best_score >= float(anchor["min_score"])
            raw_det[name] = [best_xy[0], best_xy[1], best_score, accepted]

        # 仅当全部辅助锚点命中且满足左到右最小间距时放宽参与分图标阈值
        for anchor in self.cfg["anchors"]:
            name = anchor["name"]
            det = raw_det.get(name)
            if det is None or det[3]:
                continue
            assist_min = anchor.get("assisted_min_score")
            assist_by = anchor.get("assisted_by") or ()
            if assist_min is None or not assist_by:
                continue
            if float(det[2]) < float(assist_min):
                continue
            if all(raw_det.get(a) is not None and raw_det[a][3] for a in assist_by):
                if name == "participation" and standard_hud:
                    if any(int(raw_det[a][0]) + _KP_MIN_SPACING > int(det[0]) for a in assist_by):
                        continue
                det[3] = True

        # 击杀行三图标严格自左向右排列 重叠或逆序时保留高置信度锚点
        if standard_hud:
            for i in range(len(_KP_ORDER)):
                da = raw_det.get(_KP_ORDER[i])
                if da is None or not da[3]:
                    continue
                for j in range(i + 1, len(_KP_ORDER)):
                    db = raw_det.get(_KP_ORDER[j])
                    if db is None or not db[3]:
                        continue
                    if int(da[0]) + _KP_MIN_SPACING > int(db[0]):
                        if float(da[2]) >= float(db[2]):
                            db[3] = False
                        else:
                            da[3] = False
                            break

        return {
            anchor["name"]: (int(raw_det[anchor["name"]][0]), int(raw_det[anchor["name"]][1]), float(raw_det[anchor["name"]][2]))
            for anchor in self.cfg["anchors"]
            if anchor["name"] in raw_det and raw_det[anchor["name"]][3]
        }

    def crop_strip_with_anchors(
        self,
        strip_bgr: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, tuple[int, int, float]]]:
        """在规范画布上检测锚点并返回裁片字典与命中锚点"""
        if strip_bgr is None or strip_bgr.size == 0:
            return {}, {}
        h, w = strip_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return {}, {}
        aspect = w / float(h)
        if not (self.min_aspect <= aspect <= self.max_aspect):
            return {}, {}
        interp = cv2.INTER_AREA if (w >= self.width and h >= self.height) else cv2.INTER_LINEAR
        canonical = cv2.resize(strip_bgr, (self.width, self.height), interpolation=interp) if (w, h) != (self.width, self.height) else strip_bgr
        gray = cv2.cvtColor(canonical, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=self.sobel_ksize)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=self.sobel_ksize)
        feat = cv2.magnitude(dx, dy)

        anchors_hit = self._detect_anchors(feat, canonical_bgr=canonical)

        crops: dict[str, np.ndarray] = {}
        locate_squads = None
        if self.dynamic_remaining_squads:
            try:
                from replay_vision.squads_locator import locate_remaining_squads_bbox
                locate_squads = locate_remaining_squads_bbox
            except Exception:
                locate_squads = None
        locate_damage = None
        if self.dynamic_damage_bbox:
            try:
                from replay_vision.damage_locator import locate_damage_bbox
                locate_damage = locate_damage_bbox
            except Exception:
                locate_damage = None
        for fspec in self.cfg["fields"]:
            aname = fspec["anchor"]
            if aname not in anchors_hit:
                continue
            ax, ay, _ = anchors_hit[aname]
            ox1, oy1, ox2, oy2 = fspec["bbox"]
            if fspec["name"] == "remaining_squads" and locate_squads is not None:
                x1, y1, x2, y2 = locate_squads(
                    canonical,
                    ax,
                    ay,
                    default_bbox=(int(ox1), int(oy1), int(ox2), int(oy2)),
                )
            elif fspec["name"] == "damage" and locate_damage is not None:
                x1, y1, x2, y2 = locate_damage(
                    canonical,
                    ax,
                    ay,
                    default_bbox=(int(ox1), int(oy1), int(ox2), int(oy2)),
                )
            else:
                x1 = max(0, min(self.width, ax + int(ox1)))
                y1 = max(0, min(self.height, ay + int(oy1)))
                x2 = max(x1, min(self.width, ax + int(ox2)))
                y2 = max(y1, min(self.height, ay + int(oy2)))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            mapped = _CANONICAL_FIELD_MAP.get(fspec["name"], fspec["name"])
            crops[mapped] = canonical[y1:y2, x1:x2]
        return crops, anchors_hit

    def crop_strip(self, strip_bgr: np.ndarray) -> dict[str, np.ndarray]:
        return self.crop_strip_with_anchors(strip_bgr)[0]


_CROPPER_LOCK = threading.Lock()
_CROPPER_CACHE: CanonicalHudCropper | None | bool = False


def get_canonical_hud_cropper() -> CanonicalHudCropper | None:
    global _CROPPER_CACHE
    with _CROPPER_LOCK:
        if _CROPPER_CACHE is not False:
            return _CROPPER_CACHE if isinstance(_CROPPER_CACHE, CanonicalHudCropper) else None
        try:
            inst: CanonicalHudCropper | None = CanonicalHudCropper()
        except Exception:
            inst = None
        _CROPPER_CACHE = inst
        return inst

