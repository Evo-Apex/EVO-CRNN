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
    "kda": "0123456789/",
    "duration": "0123456789:",
    "ring_clock": "0123456789:",
    "compass_heading": "0123456789",
    "any": CHARSET_V2,
}

FIELD_GRAMMAR_RE: dict[str, re.Pattern[str]] = {
    "integer": re.compile(r"^(?:0|[1-9]\d{0,4})$"),
    "players": re.compile(r"^(?:0|[1-9]\d?|\?)$"),
    "rp_delta": re.compile(r"^(?:0|[+-]?[1-9]\d{0,3})$"),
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
    if f in (
        "rp_delta",
        "xp_rp_shown",
        "xp_combat_total",
        "xp_bonus_total",
        "xp_placement_total",
        "xp_entry_fee",
    ):
        return "rp_delta"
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


def _build_mask(kind: str, charset: str) -> np.ndarray:
    c2i, _ = charset_maps(charset)
    mask = np.full((len(charset) + 1,), -1e9, dtype=np.float32)
    mask[BLANK_INDEX] = 0.0
    allowed = FIELD_ALLOWED_CHARS.get(kind, charset)
    for ch in allowed:
        idx = c2i.get(ch)
        if idx is not None:
            mask[idx] = 0.0
    return mask


@dataclass(frozen=True)
class DecodedField:
    text: str
    confidence: float
    valid_prob: float
    grammar_ok: bool
    grammar_delta: float
    rejected: bool


def _greedy_span_decode(
    log_probs: np.ndarray,
    probs: np.ndarray,
    i2c: dict[int, str],
) -> tuple[str, float, float]:
    """Decode one sample [T, C] returning (text, weakest_span_conf, path_log_prob)."""
    indices = log_probs.argmax(axis=1)
    path_lp = float(log_probs[np.arange(len(indices)), indices].sum())
    chars: list[str] = []
    span_confs: list[float] = []
    previous: int | None = None
    run_peak = 0.0
    run_blank_prod = 1.0

    for t in range(len(indices)):
        idx = int(indices[t])
        p = float(probs[t, idx])
        p_blank = float(probs[t, BLANK_INDEX])
        if idx != previous:
            if previous is not None and previous != BLANK_INDEX:
                span_confs.append(run_peak * (1.0 - run_blank_prod))
            if idx != BLANK_INDEX:
                chars.append(i2c[idx])
                run_peak = p
                run_blank_prod = p_blank
            else:
                run_peak = 0.0
                run_blank_prod = 1.0
        elif idx != BLANK_INDEX:
            if p > run_peak:
                run_peak = p
            run_blank_prod *= p_blank
        previous = idx

    if previous is not None and previous != BLANK_INDEX:
        span_confs.append(run_peak * (1.0 - run_blank_prod))

    conf = float(min(span_confs)) if span_confs else 0.0
    return "".join(chars), conf, path_lp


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
    """Decode [T, B, C] or [B, C, 1, T] logits with field-masking & calibrated rejection.

    Default thresholds prioritize HIGH RECALL at ultra-high precision so readable
    low-bitrate crops are NOT over-rejected while genuine blank/half-slid/garbage
    crops cleanly return rejected=True (caller maps to None).
    """
    tbc = normalize_logits_to_tbc(logits).astype(np.float32, copy=False)
    _, batch_size, _ = tbc.shape
    charset = resolve_charset(charset)
    _, i2c = charset_maps(charset)
    field_list = fields if fields is not None else [None] * batch_size

    if valid_logits is not None:
        v_flat = np.asarray(valid_logits, dtype=np.float32).reshape(-1) / max(float(temp_valid), 1e-4)
        v_probs = 1.0 / (1.0 + np.exp(-np.clip(v_flat, -40.0, 40.0)))
    else:
        v_probs = np.ones((batch_size,), dtype=np.float32)

    mask_cache: dict[str, np.ndarray] = {}
    outputs: list[DecodedField] = []
    inv_t = 1.0 / max(float(temp_ctc), 1e-4)

    for b in range(batch_size):
        kind = field_kind_for_name(field_list[b])
        if kind not in mask_cache:
            mask_cache[kind] = _build_mask(kind, charset)
        raw_lg = tbc[:, b, :] * inv_t

        # Unconstrained log_softmax for free-vs-masked sanity ratio
        raw_shift = raw_lg - raw_lg.max(axis=1, keepdims=True)
        raw_exp = np.exp(raw_shift)
        raw_sum = np.maximum(raw_exp.sum(axis=1, keepdims=True), 1e-12)
        raw_lse = np.log(raw_sum)
        free_lp = raw_shift - raw_lse
        free_best = float(free_lp.max(axis=1).sum())

        # Field-masked logits
        masked_lg = raw_lg + mask_cache[kind][None, :]
        m_shift = masked_lg - masked_lg.max(axis=1, keepdims=True)
        m_exp = np.exp(m_shift)
        m_sum = np.maximum(m_exp.sum(axis=1, keepdims=True), 1e-12)
        m_probs = m_exp / m_sum
        m_lp = m_shift - np.log(m_sum)

        text, conf, _ = _greedy_span_decode(m_lp, m_probs, i2c)
        # Measure how much raw unconstrained probability mass the chosen masked path lost
        chosen_idx = m_lp.argmax(axis=1)
        chosen_in_free_lp = float(free_lp[np.arange(len(chosen_idx)), chosen_idx].sum())
        grammar_delta = chosen_in_free_lp - free_best  # <= 0.0; close to 0 when model agreed

        pat = FIELD_GRAMMAR_RE.get(kind)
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
