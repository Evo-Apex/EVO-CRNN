"""V2 field-constrained CTC decoder, DFA validator, and calibrated confidence scoring.

Zero PyTorch dependency (pure NumPy) so it runs identically in training eval
and pure OpenCV cv2.dnn deployment.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .charset import BLANK_INDEX, CHARSET_V2, charset_maps, resolve_charset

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
    "ring_clock": re.compile(r"^(?:[0-5]?\d):[0-5]\d$"),
    "compass_heading": re.compile(r"^(?:0{0,2}\d|0?[1-9]\d|[12]\d\d|3[0-5]\d)$"),
}


def field_kind_for_name(field: str | None) -> str:
    if not field:
        return "any"
    f = str(field)
    if f == "players":
        return "players"
    if f in ("rp_delta", "xp_rp_shown"):
        return "rp_delta"
    if f in (
        "xp_combat_total",
        "xp_bonus_total",
        "xp_placement_total",
        "xp_entry_fee",
    ):
        return "xp_signed"
    if f.endswith("_kda") or f == "kda":
        return "kda"
    if f.endswith("_survival_time") or f == "survival_time":
        return "duration"
    if f in ("ring_clock", "ring_clock_wait", "ring_clock_close"):
        return "ring_clock"
    if f in ("compass_heading", "heading_deg"):
        return "compass_heading"
    return "integer"


def normalize_logits_to_tbc(logits: np.ndarray) -> np.ndarray:
    """Accept either 3D [T, B, C] or pure-4D [B, C, 1, T] and return [T, B, C]."""
    if logits.ndim == 4:
        if logits.shape[2] != 1:
            raise ValueError(f"Expected 4D logits height==1, got shape {logits.shape}")
        # [B, C, 1, T] -> [T, B, C]
        return np.transpose(logits[:, :, 0, :], (2, 0, 1))
    if logits.ndim == 3:
        return logits
    raise ValueError(f"Unsupported logits shape: {logits.shape}")


_MASK_CACHE: dict[tuple[str, str], np.ndarray] = {}


def _get_field_mask(kind: str, charset: str) -> np.ndarray:
    """获取或缓存指定字段类型对应的字符集对数掩码"""
    key = (kind, charset)
    cached = _MASK_CACHE.get(key)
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
    _MASK_CACHE[key] = mask
    return mask


def _build_mask(kind: str, charset: str) -> np.ndarray:
    """兼容旧调用入口 返回指定字段的字符掩码副本"""
    return _get_field_mask(kind, charset).copy()


@dataclass(frozen=True)
class DecodedField:
    text: str
    confidence: float
    valid_prob: float
    grammar_ok: bool
    grammar_delta: float
    rejected: bool


def _greedy_span_decode_fast(
    indices: list[int],
    top_probs: list[float],
    blank_probs: list[float],
    i2c: dict[int, str],
) -> tuple[str, float]:
    """基于纯标量单趟游程扫描解码单条时间序列 返回文本与最弱跨度置信度"""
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
) -> tuple[str, float, float]:
    """兼容旧单条解码接口 返回文本 最弱跨度置信度与路径对数概率"""
    indices = log_probs.argmax(axis=1)
    t_idx = np.arange(len(indices))
    path_lp = float(log_probs[t_idx, indices].sum())
    text, conf = _greedy_span_decode_fast(
        indices.tolist(),
        probs[t_idx, indices].tolist(),
        probs[:, BLANK_INDEX].tolist(),
        i2c,
    )
    return text, conf, path_lp


def decode_batch_v2(
    logits: np.ndarray,
    *,
    fields: list[str | None] | None = None,
    valid_logits: np.ndarray | None = None,
    charset: str = CHARSET_V2,
    temp_ctc: float = 1.0,
    temp_valid: float = 1.0,
    min_conf: float = 0.60,
    min_valid_prob: float = 0.25,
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
        v_flat = np.asarray(valid_logits, dtype=np.float32).reshape(-1) / max(float(temp_valid), 1e-4)
        v_probs = (1.0 / (1.0 + np.exp(-np.clip(v_flat, -40.0, 40.0)))).tolist()
    else:
        v_probs = [1.0] * batch_size

    raw_tbc = tbc if float(temp_ctc) == 1.0 else (tbc * np.float32(1.0 / max(float(temp_ctc), 1e-4)))

    kinds = [field_kind_for_name(field_list[b]) for b in range(batch_size)]
    masks_bc = np.stack([_get_field_mask(k, charset) for k in kinds], axis=0)
    masked_tbc = raw_tbc + masks_bc[None, :, :]

    # 空白类恒允许故掩码最大值即选中类原始对数几率 无需二次索引即可直接求出语法偏移与最大类概率
    raw_max_tb = raw_tbc.max(axis=2)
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
        pat = FIELD_GRAMMAR_RE.get(kinds[b])
        grammar_ok = bool(text) and (pat is None or bool(pat.fullmatch(text)))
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
