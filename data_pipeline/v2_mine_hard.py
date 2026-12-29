#!/usr/bin/env python3
"""Iterative Hard-Example Miner (zero-leakage: mines strictly from train split).

Scans the trained ONNX model over `train.jsonl` (and optional colorblind perturbations
of `train.jsonl`), extracting every mispredicted, rejected, or low-confidence
(`conf < --conf-threshold` or `valid_prob < --valid-threshold`) sample into a
`hard_examples.jsonl` manifest for focused oversampled fine-tuning (`--hard-manifest`).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from model.charset import CHARSET_V2, resolve_charset
from model.decode_v2 import decode_batch_v2, normalize_logits_to_tbc
from model.preprocess_crop import crop_bgr_to_tensor
from data_pipeline.eval_suite import APEX_PALETTE_TRANSFORMS


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine hard/low-confidence train examples for iterative retraining")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conf-threshold", type=float, default=0.88, help="Borderline-correct low-margin threshold")
    parser.add_argument("--valid-threshold", type=float, default=0.45, help="False-rejection rescue threshold")
    parser.add_argument("--quarantine-conf", type=float, default=0.975, help="Suspected GT label-noise confidence threshold (quarantined, not blindly oversampled)")
    parser.add_argument("--colorblind-mine", action="store_true", help="Also run equiluminant colorblind probe on train set to mine hard colorblind crops")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    onnx_path = args.onnx.expanduser().resolve()
    meta = json.loads(onnx_path.with_suffix(onnx_path.suffix + ".meta.json").read_text(encoding="utf-8"))
    input_mode = str(meta["input_mode"])
    height = int(meta["input_height"])
    width = int(meta["input_width"])
    charset = resolve_charset(str(meta.get("charset", CHARSET_V2)))

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    rows = read_jsonl(args.train_manifest.expanduser().resolve())
    for r in rows:
        if str(r.get("split", "")).lower() in ("val", "test"):
            raise ValueError(f"Leakage guard: val/test row found in train manifest {args.train_manifest}")

    hard: list[dict] = []
    quarantine: list[dict] = []
    reasons = Counter()
    for i in range(0, len(rows), args.batch_size):
        chunk = rows[i : i + args.batch_size]
        tensors = []
        for r in chunk:
            bgr = cv2.imdecode(np.fromfile(Path(r["crop"]), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(r["crop"])
            tensors.append(crop_bgr_to_tensor(bgr, height=height, width=width, input_mode=input_mode))
        batch = np.stack(tensors, axis=0).astype(np.float32)
        outs = sess.run(None, {in_name: batch})
        logits_tbc = normalize_logits_to_tbc(outs[0])
        valid_l = outs[1].reshape(-1) if len(outs) > 1 else None
        decs = decode_batch_v2(
            logits_tbc,
            fields=[str(r["field"]) for r in chunk],
            valid_logits=valid_l,
            charset=charset,
        )
        for r, d in zip(chunk, decs):
            ref = str(r["text"])
            is_wrong = d.text != ref
            if is_wrong and d.confidence >= args.quarantine_conf:
                # Bucket 1: High-confidence contradiction -> quarantine for audit, do NOT blind-oversample!
                reasons["quarantine_label_noise"] += 1
                quarantine.append(
                    {
                        **r,
                        "hard_reason": "quarantine_label_noise",
                        "prev_pred": d.text,
                        "prev_conf": d.confidence,
                        "prev_valid": d.valid_prob,
                    }
                )
            elif is_wrong:
                # Bucket 2: Genuine hard error -> 5x oversample
                reasons["hard_error"] += 1
                hard.append(
                    {
                        **r,
                        "hard_reason": "hard_error",
                        "hard_weight": 5,
                        "prev_pred": d.text,
                        "prev_conf": d.confidence,
                        "prev_valid": d.valid_prob,
                    }
                )
            elif d.rejected or d.valid_prob < args.valid_threshold:
                # Bucket 4: False-rejection rescue (readable correct crop with low valid_prob) -> 4x
                reasons["false_rejection_rescue"] += 1
                hard.append(
                    {
                        **r,
                        "hard_reason": "false_rejection_rescue",
                        "hard_weight": 4,
                        "prev_pred": d.text,
                        "prev_conf": d.confidence,
                        "prev_valid": d.valid_prob,
                    }
                )
            elif d.confidence < args.conf_threshold:
                # Bucket 3: Borderline correct low-margin -> 3x
                reasons["low_margin_correct"] += 1
                hard.append(
                    {
                        **r,
                        "hard_reason": "low_margin_correct",
                        "hard_weight": 3,
                        "prev_pred": d.text,
                        "prev_conf": d.confidence,
                        "prev_valid": d.valid_prob,
                    }
                )

    out_p = args.output.expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # Optional deterministic equiluminant colorblind probe on train set to mine colorblind hard cases
    if args.colorblind_mine:
        seen_hard_keys = {(r["id"], r["field"]) for r in hard} | {(r["id"], r["field"]) for r in quarantine}
        eq_fns = [
            (name, fn)
            for name, fn in APEX_PALETTE_TRANSFORMS.items()
            if name.startswith("equiluminant_")
        ][:2]
        for eq_name, eq_fn in eq_fns:
            for i in range(0, len(rows), args.batch_size):
                chunk = rows[i : i + args.batch_size]
                tensors = []
                valid_chunk = []
                for r in chunk:
                    bgr = cv2.imdecode(np.fromfile(Path(r["crop"]), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    valid_chunk.append(r)
                    tensors.append(crop_bgr_to_tensor(eq_fn(bgr), height=height, width=width, input_mode=input_mode))
                if not tensors:
                    continue
                batch = np.stack(tensors, axis=0).astype(np.float32)
                outs = sess.run(None, {in_name: batch})
                logits_tbc = normalize_logits_to_tbc(outs[0])
                valid_l = outs[1].reshape(-1) if len(outs) > 1 else None
                decs = decode_batch_v2(
                    logits_tbc,
                    fields=[str(r["field"]) for r in valid_chunk],
                    valid_logits=valid_l,
                    charset=charset,
                )
                for r, d in zip(valid_chunk, decs):
                    key = (r["id"], r["field"])
                    if key in seen_hard_keys:
                        continue
                    if d.text != str(r["text"]) or d.rejected or d.confidence < 0.75:
                        seen_hard_keys.add(key)
                        reasons["colorblind_hard"] += 1
                        hard.append(
                            {
                                **r,
                                "hard_reason": f"colorblind_hard:{eq_name}",
                                "hard_weight": 3,
                                "prev_pred": d.text,
                                "prev_conf": d.confidence,
                                "prev_valid": d.valid_prob,
                            }
                        )

    with out_p.open("w", encoding="utf-8") as handle:
        for r in hard:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    q_path = out_p.with_suffix(".quarantine.jsonl")
    with q_path.open("w", encoding="utf-8") as handle:
        for r in quarantine:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "scanned_train_crops": len(rows),
        "mined_hard_crops": len(hard),
        "quarantined_suspected_noise": len(quarantine),
        "reasons": dict(reasons),
        "by_domain": dict(Counter(r.get("domain", "unknown") for r in hard)),
        "by_field_top10": dict(Counter(r["field"] for r in hard).most_common(10)),
        "output": str(out_p),
        "quarantine_output": str(q_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
