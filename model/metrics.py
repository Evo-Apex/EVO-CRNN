from __future__ import annotations

from collections import defaultdict

import torch

from .charset import BLANK_INDEX, CHARSET, charset_maps


def greedy_decode_logits(logits: torch.Tensor, charset: str = CHARSET) -> list[str]:
    """Decode raw logits [T, B, C] using CTC greedy decoding."""
    if logits.ndim != 3:
        raise ValueError(f"Expected logits [T, B, C], got {tuple(logits.shape)}")
    _, i2c = charset_maps(charset)
    predictions = logits.argmax(dim=-1).detach().cpu().tolist()  # [T][B]
    time_steps = len(predictions)
    batch_size = logits.shape[1]
    outputs: list[str] = []
    for b in range(batch_size):
        chars: list[str] = []
        previous = None
        for t in range(time_steps):
            index = int(predictions[t][b])
            if index != previous and index != BLANK_INDEX:
                chars.append(i2c[index])
            previous = index
        outputs.append("".join(chars))
    return outputs


def levenshtein_distance(reference: str, hypothesis: str) -> int:
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_ch in enumerate(reference, 1):
        current = [i]
        for j, hyp_ch in enumerate(hypothesis, 1):
            substitution = previous[j - 1] + (ref_ch != hyp_ch)
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return previous[-1]


def compute_metrics(
    references: list[str],
    hypotheses: list[str],
    fields: list[str] | None = None,
) -> dict:
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses length mismatch")
    total_chars = sum(len(text) for text in references)
    total_edits = sum(
        levenshtein_distance(ref, hyp) for ref, hyp in zip(references, hypotheses)
    )
    exact = sum(ref == hyp for ref, hyp in zip(references, hypotheses))
    metrics = {
        "count": len(references),
        "exact": exact,
        "exact_rate": exact / max(len(references), 1),
        "cer": total_edits / max(total_chars, 1),
    }
    if fields is not None:
        per_field = defaultdict(lambda: {"count": 0, "exact": 0, "edits": 0, "chars": 0})
        for ref, hyp, field in zip(references, hypotheses, fields):
            item = per_field[field]
            item["count"] += 1
            item["exact"] += int(ref == hyp)
            item["edits"] += levenshtein_distance(ref, hyp)
            item["chars"] += len(ref)
        metrics["fields"] = {
            field: {
                "count": item["count"],
                "exact": item["exact"],
                "exact_rate": item["exact"] / max(item["count"], 1),
                "cer": item["edits"] / max(item["chars"], 1),
            }
            for field, item in sorted(per_field.items())
        }
    return metrics
