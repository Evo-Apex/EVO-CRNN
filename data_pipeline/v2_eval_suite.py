#!/usr/bin/env python3
"""Comprehensive V2 unified-model evaluation suite (ORT + OpenCV cv2.dnn).

Evaluates a single V2 15-char ConvCTC / ConvCTCv2 model across:
1. Locked HUD v1 test split (1,087 crops) at W=96 & W=128 (raw + field-masked)
2. Summary test split (17 numeric fields) (raw + field-masked + calibrated rejection)
3. XP test split (12 split numeric fields) (raw + field-masked)
4. Colorblind (9 transforms) + Equiluminant colorblind perturbations on HUD test
5. Disjoint 2-digit colorblind stress set (360 crops)
6. Synthetic negative / clipped transition rejection audit (valid_crop TPR vs TNR)
7. PyTorch vs ORT vs OpenCV cv2.dnn numerical parity at W=96 and W=128
8. Single-core CPU latency on BOTH ORT and cv2.dnn for HUD (W=96), Summary 17-field (W=128), XP 12-field (W=128)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from data_pipeline.eval_suite import APEX_PALETTE_TRANSFORMS
from model.augment import COLORBLIND_MATRICES, make_synthetic_negative_bgr, simulate_colorblind_bgr
from model.charset import CHARSET_V2, resolve_charset
from model.conv_ctc_v2 import ConvCTCv2
from model.decode_v2 import decode_batch_v2, normalize_logits_to_tbc
from model.export_onnx import load_model_from_checkpoint
from model.infer_onnx import OnnxHudInferencer, decode_logits
from model.metrics import compute_metrics
from model.preprocess_crop import crop_bgr_to_tensor


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_crop_bgr(crop_field: str, fallback_root: Path | None = None) -> np.ndarray:
    p = Path(crop_field)
    if not p.is_absolute() and fallback_root is not None:
        p = fallback_root / p
    img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Unable to read crop: {p}")
    return img


def run_ort_batched(
    sess: ort.InferenceSession,
    input_name: str,
    crops_bgr: list[np.ndarray],
    input_mode: str,
    height: int,
    width: int,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray | None]:
    logit_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    for i in range(0, len(crops_bgr), batch_size):
        chunk = crops_bgr[i : i + batch_size]
        batch = np.stack(
            [crop_bgr_to_tensor(c, height=height, width=width, input_mode=input_mode) for c in chunk],
            axis=0,
        ).astype(np.float32)
        outs = sess.run(None, {input_name: batch})
        logit_chunks.append(normalize_logits_to_tbc(outs[0]))  # [T, b, C]
        if len(outs) > 1:
            valid_chunks.append(outs[1].reshape(-1))
    all_logits = np.concatenate(logit_chunks, axis=1)  # [T, N, C]
    all_valid = np.concatenate(valid_chunks, axis=0) if valid_chunks else None
    return all_logits, all_valid


def eval_manifest(
    sess: ort.InferenceSession,
    input_name: str,
    rows: list[dict],
    input_mode: str,
    height: int,
    width: int,
    charset: str,
    fallback_root: Path | None = None,
    min_conf: float = 0.60,
    min_valid_prob: float = 0.25,
) -> dict:
    if not rows:
        return {"count": 0}
    crops = [load_crop_bgr(r["crop"], fallback_root) for r in rows]
    refs = [str(r["text"]) for r in rows]
    fields = [str(r["field"]) for r in rows]

    logits_tbc, valid_logits = run_ort_batched(sess, input_name, crops, input_mode, height, width)
    raw_preds = decode_logits(logits_tbc, charset=charset)
    v2_dec = decode_batch_v2(
        logits_tbc,
        fields=fields,
        valid_logits=valid_logits,
        charset=charset,
        min_conf=min_conf,
        min_valid_prob=min_valid_prob,
    )
    masked_preds = [d.text for d in v2_dec]

    raw_m = compute_metrics(refs, raw_preds, fields)
    masked_m = compute_metrics(refs, masked_preds, fields)
    kept = [(ref, d) for ref, d in zip(refs, v2_dec) if not d.rejected]
    kept_ok = sum(1 for ref, d in kept if d.text == ref)

    masked_m["raw_exact"] = raw_m["exact"]
    masked_m["raw_exact_rate"] = round(raw_m["exact_rate"], 6)
    masked_m["gated_kept"] = len(kept)
    masked_m["gated_coverage"] = round(len(kept) / max(len(rows), 1), 5)
    masked_m["gated_precision"] = round(kept_ok / max(len(kept), 1), 5)
    masked_m["mean_confidence"] = round(float(np.mean([d.confidence for d in v2_dec])), 4)
    masked_m["mean_valid_prob"] = round(float(np.mean([d.valid_prob for d in v2_dec])), 4)
    masked_m["sample_errors"] = [
        {
            "id": r["id"],
            "field": r["field"],
            "ref": ref,
            "raw": raw_p,
            "masked": d.text,
            "conf": d.confidence,
            "valid_p": d.valid_prob,
            "rejected": d.rejected,
        }
        for r, ref, raw_p, d in zip(rows, refs, raw_preds, v2_dec)
        if ref != d.text
    ][:25]
    return masked_m


def benchmark_engine_cpu(
    engine: OnnxHudInferencer,
    crops_bgr: list[np.ndarray],
    fields: list[str],
    width: int,
    n_items: int,
    iters: int = 120,
) -> dict:
    if not crops_bgr:
        return {}
    sample = (crops_bgr * ((n_items // len(crops_bgr)) + 1))[:n_items]
    f_sample = (fields * ((n_items // len(fields)) + 1))[:n_items]
    for _ in range(15):
        engine.infer_crops_v2(sample, fields=f_sample, width=width)
    t_ten = t_net = t_dec = 0.0
    for _ in range(iters):
        t0 = time.perf_counter()
        batch = np.stack(
            [crop_bgr_to_tensor(c, engine.input_height, width, engine.input_mode) for c in sample],
            axis=0,
        ).astype(np.float32)
        t1 = time.perf_counter()
        logits, v_logits = engine._run_batch(batch)
        t2 = time.perf_counter()
        decode_batch_v2(logits, fields=f_sample, valid_logits=v_logits, charset=engine.charset)
        t3 = time.perf_counter()
        t_ten += (t1 - t0) * 1000.0
        t_net += (t2 - t1) * 1000.0
        t_dec += (t3 - t2) * 1000.0
    return {
        "backend": engine.backend,
        "batch_size": n_items,
        "width": width,
        "tensorize_ms": round(t_ten / iters, 3),
        "infer_ms": round(t_net / iters, 3),
        "decode_ms": round(t_dec / iters, 3),
        "total_ms": round((t_ten + t_net + t_dec) / iters, 3),
    }


def calibrate_rejection_on_val(
    sess: ort.InferenceSession,
    input_name: str,
    val_rows: list[dict],
    input_mode: str,
    height: int,
    width: int,
    charset: str,
    max_frr: float = 0.0015,
    val_real_neg_rows: list[dict] | None = None,
) -> dict:
    """Recall-first threshold calibration strictly on val.jsonl + real & synthetic negatives."""
    if not val_rows:
        return {"min_conf": 0.65, "min_valid_prob": 0.35, "val_frr": 0.0, "neg_reject_rate": 0.0}
    val_crops = [load_crop_bgr(r["crop"]) for r in val_rows]
    val_refs = [str(r["text"]) for r in val_rows]
    val_fields = [str(r["field"]) for r in val_rows]
    val_l, val_v = run_ort_batched(sess, input_name, val_crops, input_mode, height, width)
    val_base = decode_batch_v2(
        val_l, fields=val_fields, valid_logits=val_v, charset=charset, min_conf=0.0, min_valid_prob=0.0
    )

    rng_state = random.getstate()
    random.seed(9001)
    neg_sub = val_crops[:200]
    neg_fields = val_fields[:200]
    syn_crops = [make_synthetic_negative_bgr(c, "empty") for c in neg_sub] + [
        make_synthetic_negative_bgr(c, "clipped") for c in neg_sub
    ]
    random.setstate(rng_state)
    syn_l, syn_v = run_ort_batched(sess, input_name, syn_crops, input_mode, height, width)
    syn_base = decode_batch_v2(
        syn_l, fields=neg_fields * 2, valid_logits=syn_v, charset=charset, min_conf=0.0, min_valid_prob=0.0
    )

    real_base = []
    if val_real_neg_rows:
        rn_crops = [load_crop_bgr(r["crop"]) for r in val_real_neg_rows]
        rn_fields = [str(r.get("field") or "summary_placement") for r in val_real_neg_rows]
        rn_l, rn_v = run_ort_batched(sess, input_name, rn_crops, input_mode, height, width)
        real_base = decode_batch_v2(
            rn_l, fields=rn_fields, valid_logits=rn_v, charset=charset, min_conf=0.0, min_valid_prob=0.0
        )

    correct_items = [d for ref, d in zip(val_refs, val_base) if d.text == ref and d.grammar_ok]
    wrong_items = [d for ref, d in zip(val_refs, val_base) if d.text != ref]
    n_ok = max(len(correct_items), 1)
    n_syn = max(len(syn_base), 1)
    n_real = len(real_base)

    # 强制校准安全下界 防止任意分支退化到过松门限而在纯文字或空栏上误报
    best = {
        "min_conf": 0.65,
        "min_valid_prob": 0.35,
        "score": -1e9,
        "val_frr": 1.0,
        "neg_reject_rate": 0.0,
        "real_neg_reject_rate": 0.0,
        "wrong_reject_rate": 0.0,
    }
    for mc in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        for mv in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
            fr = sum(1 for d in correct_items if d.confidence < mc or d.valid_prob < mv)
            frr = fr / n_ok
            if frr > max_frr:
                continue
            syn_rej = sum(
                1 for d in syn_base if (not d.text) or (not d.grammar_ok) or d.confidence < mc or d.valid_prob < mv
            ) / n_syn
            real_rej = (
                sum(
                    1 for d in real_base if (not d.text) or (not d.grammar_ok) or d.confidence < mc or d.valid_prob < mv
                )
                / n_real
            ) if n_real > 0 else syn_rej
            wr_rej = (
                sum(1 for d in wrong_items if (not d.text) or (not d.grammar_ok) or d.confidence < mc or d.valid_prob < mv)
                / max(len(wrong_items), 1)
            ) if wrong_items else 1.0
            # 给真实非数字负样本两倍权重 兼顾合成空栏与高召回率
            score = 2.0 * real_rej + syn_rej + 0.5 * wr_rej - 3.0 * frr + 0.02 * (mc + mv)
            if score > best["score"]:
                best = {
                    "min_conf": mc,
                    "min_valid_prob": mv,
                    "score": round(score, 5),
                    "val_frr": round(frr, 5),
                    "val_recall": round(1.0 - frr, 5),
                    "neg_reject_rate": round(syn_rej, 4),
                    "real_neg_reject_rate": round(real_rej, 4),
                    "wrong_reject_rate": round(wr_rej, 4),
                }
    if best["score"] < -1e8:
        # 极端情况下退回安全底线并记录真实 FRR
        mc, mv = 0.60, 0.35
        frr = sum(1 for d in correct_items if d.confidence < mc or d.valid_prob < mv) / n_ok
        best.update(min_conf=mc, min_valid_prob=mv, val_frr=round(frr, 5), val_recall=round(1.0 - frr, 5), score=0.0)
    return best


def eval_real_negatives(
    sess: ort.InferenceSession,
    input_name: str,
    rows: list[dict],
    input_mode: str,
    height: int,
    width: int,
    charset: str,
    min_conf: float,
    min_valid_prob: float,
) -> dict:
    """Evaluate rejection rate per real negative category on locked test_real_neg.jsonl."""
    if not rows:
        return {"total": 0}
    crops = [load_crop_bgr(r["crop"]) for r in rows]
    fields = [str(r.get("field") or "summary_placement") for r in rows]
    logits_tbc, valid_logits = run_ort_batched(sess, input_name, crops, input_mode, height, width)
    decs = decode_batch_v2(
        logits_tbc,
        fields=fields,
        valid_logits=valid_logits,
        charset=charset,
        min_conf=min_conf,
        min_valid_prob=min_valid_prob,
    )
    by_cat: dict[str, dict] = {}
    false_accepts: list[dict] = []
    tot_rej = 0
    for r, d in zip(rows, decs):
        cat = str(r.get("neg_category") or "unknown")
        bucket = by_cat.setdefault(cat, {"rejected": 0, "total": 0, "false_accepts": 0})
        bucket["total"] += 1
        if d.rejected:
            bucket["rejected"] += 1
            tot_rej += 1
        else:
            bucket["false_accepts"] += 1
            if len(false_accepts) < 30:
                false_accepts.append(
                    {
                        "id": r.get("id"),
                        "category": cat,
                        "field": r.get("field"),
                        "aspect": r.get("aspect"),
                        "lang": r.get("lang"),
                        "pred": d.text,
                        "conf": d.confidence,
                        "valid_p": d.valid_prob,
                    }
                )
    for cat, b in by_cat.items():
        b["rejection_rate"] = round(b["rejected"] / max(b["total"], 1), 5)
    return {
        "rejected": tot_rej,
        "total": len(rows),
        "false_accepts": len(rows) - tot_rej,
        "rejection_rate": round(tot_rej / max(len(rows), 1), 5),
        "by_category": by_cat,
        "sample_false_accepts": false_accepts,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--val-real-neg", type=Path, default=None)
    parser.add_argument("--test-real-neg", type=Path, default=None)
    parser.add_argument("--stress-manifest", type=Path, default=None)
    parser.add_argument("--max-frr", type=float, default=0.0015, help="Max false-rejection rate on readable val crops")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    onnx_path = args.onnx.expanduser().resolve()
    meta_path = onnx_path.with_suffix(onnx_path.suffix + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    input_mode = str(meta["input_mode"])
    height = int(meta["input_height"])
    default_w = int(meta["input_width"])
    dynamic_w = bool(meta.get("dynamic_width", False))
    charset = resolve_charset(str(meta.get("charset", CHARSET_V2)))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # 1. PyTorch vs ORT parity
    ckpt = torch.load(args.checkpoint.expanduser().resolve(), map_location="cpu", weights_only=False)
    pt_model, arch = load_model_from_checkpoint(ckpt)
    if isinstance(pt_model, ConvCTCv2):
        pt_model.switch_to_deploy()
    parity: dict[str, float] = {}
    check_widths = [96, 128] if dynamic_w else [default_w]
    for w in check_widths:
        x = np.random.default_rng(w).uniform(0.0, 1.0, (4, int(meta["input_channels"]), height, w)).astype(np.float32)
        with torch.no_grad():
            if isinstance(pt_model, ConvCTCv2):
                pt_l, pt_v = pt_model.forward_4d(torch.from_numpy(x))
                pt_outs = [pt_l.numpy(), pt_v.numpy()]
            else:
                pt_outs = [pt_model(torch.from_numpy(x)).numpy()]
        ort_outs = sess.run(None, {input_name: x})
        parity[f"pt_vs_ort_w{w}"] = round(max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs)), 7)

    splits_dir = args.splits_dir.expanduser().resolve()
    val_rows = read_jsonl(splits_dir / "val.jsonl")
    hud_rows = read_jsonl(splits_dir / "test_hud_top.jsonl")
    sum_rows = read_jsonl(splits_dir / "test_summary.jsonl")
    xp_rows = read_jsonl(splits_dir / "test_xp.jsonl")
    ring_clock_rows = read_jsonl(splits_dir / "test_ring_clock.jsonl")
    compass_rows = read_jsonl(splits_dir / "test_compass.jsonl")

    val_real_neg_rows = read_jsonl(args.val_real_neg) if args.val_real_neg is not None else []
    test_real_neg_rows = read_jsonl(args.test_real_neg) if args.test_real_neg is not None else []

    cal = calibrate_rejection_on_val(
        sess,
        input_name,
        val_rows,
        input_mode,
        height,
        default_w,
        charset,
        max_frr=float(args.max_frr),
        val_real_neg_rows=val_real_neg_rows,
    )
    mc = float(cal["min_conf"])
    mv = float(cal["min_valid_prob"])

    report: dict = {
        "meta": meta,
        "parity": parity,
        "calibrated_thresholds": cal,
        "hud_test_w128": eval_manifest(sess, input_name, hud_rows, input_mode, height, default_w, charset, min_conf=mc, min_valid_prob=mv),
        "summary_test_w128": eval_manifest(sess, input_name, sum_rows, input_mode, height, default_w, charset, min_conf=mc, min_valid_prob=mv),
        "xp_test_w128": eval_manifest(sess, input_name, xp_rows, input_mode, height, default_w, charset, min_conf=mc, min_valid_prob=mv),
    }
    if test_real_neg_rows:
        report["real_negative_audit"] = eval_real_negatives(
            sess, input_name, test_real_neg_rows, input_mode, height, default_w, charset, min_conf=mc, min_valid_prob=mv
        )
    if ring_clock_rows:
        report["ring_clock_test_w128"] = eval_manifest(
            sess, input_name, ring_clock_rows, input_mode, height, default_w, charset, min_conf=mc, min_valid_prob=mv
        )
    if compass_rows:
        report["compass_test_w128"] = eval_manifest(
            sess, input_name, compass_rows, input_mode, height, default_w, charset, min_conf=mc, min_valid_prob=mv
        )
    if dynamic_w and default_w != 96:
        report["hud_test_w96"] = eval_manifest(sess, input_name, hud_rows, input_mode, height, 96, charset, min_conf=mc, min_valid_prob=mv)

    # Colorblind stress on HUD test (9 deterministic transforms)
    if hud_rows:
        hud_w = 96 if dynamic_w else default_w
        hud_crops = [load_crop_bgr(r["crop"]) for r in hud_rows]
        hud_refs = [str(r["text"]) for r in hud_rows]
        hud_fields = [str(r["field"]) for r in hud_rows]
        all_ok = all_tot = eq_ok = eq_tot = 0
        transforms = [
            (cb_name, (lambda img, n=cb_name: simulate_colorblind_bgr(img, n)), False)
            for cb_name in COLORBLIND_MATRICES
        ] + [
            (p_name, fn, p_name.startswith("equiluminant_"))
            for p_name, fn in APEX_PALETTE_TRANSFORMS.items()
        ]
        for _, fn, is_eq in transforms:
            aug_crops = [fn(c) for c in hud_crops]
            l_tbc, v_l = run_ort_batched(sess, input_name, aug_crops, input_mode, height, hud_w)
            decs = decode_batch_v2(l_tbc, fields=hud_fields, valid_logits=v_l, charset=charset)
            hit = sum(r == d.text for r, d in zip(hud_refs, decs))
            all_ok += hit
            all_tot += len(hud_refs)
            if is_eq:
                eq_ok += hit
                eq_tot += len(hud_refs)
        report["hud_colorblind"] = {
            "all_rate": round(all_ok / max(all_tot, 1), 5),
            "equilum_rate": round(eq_ok / max(eq_tot, 1), 5),
        }

    # Disjoint 2-digit stress set
    if args.stress_manifest is not None and args.stress_manifest.is_file():
        s_rows = read_jsonl(args.stress_manifest)
        s_w = 96 if dynamic_w else default_w
        report["stress_2digit"] = eval_manifest(
            sess, input_name, s_rows, input_mode, height, s_w, charset, fallback_root=args.stress_manifest.parent, min_conf=mc, min_valid_prob=mv
        )

    # Negative/clipped transition rejection audit (200 empty + 200 clipped from summary+hud)
    neg_pool = (sum_rows[:120] + hud_rows[:80])[:200]
    if neg_pool:
        rng_state = random.getstate()
        random.seed(2026)
        base_crops = [load_crop_bgr(r["crop"]) for r in neg_pool]
        base_fields = [str(r["field"]) for r in neg_pool]
        empty_crops = [make_synthetic_negative_bgr(c, "empty") for c in base_crops]
        clip_crops = [make_synthetic_negative_bgr(c, "clipped") for c in base_crops]
        random.setstate(rng_state)
        neg_audit = {}
        for tag, ncrops in (("empty_glare", empty_crops), ("clipped_fade", clip_crops)):
            l_tbc, v_l = run_ort_batched(sess, input_name, ncrops, input_mode, height, default_w)
            decs = decode_batch_v2(
                l_tbc, fields=base_fields, valid_logits=v_l, charset=charset, min_conf=mc, min_valid_prob=mv
            )
            rej = sum(1 for d in decs if d.rejected)
            neg_audit[tag] = {
                "rejected": rej,
                "total": len(decs),
                "rejection_rate": round(rej / max(len(decs), 1), 4),
                "mean_valid_prob": round(float(np.mean([d.valid_prob for d in decs])), 4),
            }
        report["negative_rejection_audit"] = neg_audit

    # Single-core CPU latency on BOTH ORT and OpenCV cv2.dnn
    lat: dict = {}
    backends = ("ort", "cv2") if meta.get("output_layout") == "4d_bct" else ("ort",)
    hc = [load_crop_bgr(r["crop"]) for r in hud_rows[:16]] if hud_rows else []
    hf = [str(r["field"]) for r in hud_rows[:16]] if hud_rows else []
    sc = [load_crop_bgr(r["crop"]) for r in sum_rows[:24]] if sum_rows else []
    sf = [str(r["field"]) for r in sum_rows[:24]] if sum_rows else []
    xc = [load_crop_bgr(r["crop"]) for r in xp_rows[:16]] if xp_rows else []
    xf = [str(r["field"]) for r in xp_rows[:16]] if xp_rows else []
    for bk in backends:
        eng = OnnxHudInferencer(onnx_path, threads=1, backend=bk)
        if hc:
            lat[f"{bk}_hud_b1_w96"] = benchmark_engine_cpu(eng, hc, hf, 96 if dynamic_w else default_w, 1)
            lat[f"{bk}_hud_b7_w96"] = benchmark_engine_cpu(eng, hc, hf, 96 if dynamic_w else default_w, 7)
        if sc:
            lat[f"{bk}_summary_b17_w128"] = benchmark_engine_cpu(eng, sc, sf, default_w, 17)
        if xc:
            lat[f"{bk}_xp_b12_w128"] = benchmark_engine_cpu(eng, xc, xf, default_w, 12)
    report["single_core_cpu_latency"] = lat

    out_p = args.output.expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    brief = {
        "mode": input_mode,
        "arch": meta.get("arch"),
        "onnx_mib": meta["onnx_mib"],
        "calibrated_thresholds": cal,
        "parity": parity,
        "cv2_ort_parity": meta.get("cv2_ort_parity"),
        "hud_w96": (
            f"masked={report['hud_test_w96']['exact']}/{report['hud_test_w96']['count']} "
            f"({100*report['hud_test_w96']['exact_rate']:.2f}%) | "
            f"gated={100*report['hud_test_w96']['gated_precision']:.2f}%@cov{100*report['hud_test_w96']['gated_coverage']:.2f}%"
        ) if "hud_test_w96" in report else None,
        "summary_w128": (
            f"masked={report['summary_test_w128']['exact']}/{report['summary_test_w128']['count']} "
            f"({100*report['summary_test_w128']['exact_rate']:.2f}%) | "
            f"gated={100*report['summary_test_w128']['gated_precision']:.2f}%@cov{100*report['summary_test_w128']['gated_coverage']:.2f}%"
        ) if report["summary_test_w128"]["count"] else "0",
        "xp_w128": (
            f"masked={report['xp_test_w128']['exact']}/{report['xp_test_w128']['count']} "
            f"({100*report['xp_test_w128']['exact_rate']:.2f}%)"
        ) if report["xp_test_w128"]["count"] else "0",
        "ring_clock_w128": (
            f"masked={report['ring_clock_test_w128']['exact']}/{report['ring_clock_test_w128']['count']} "
            f"({100*report['ring_clock_test_w128']['exact_rate']:.2f}%) | "
            f"gated={100*report['ring_clock_test_w128']['gated_precision']:.2f}%@cov{100*report['ring_clock_test_w128']['gated_coverage']:.2f}%"
        ) if "ring_clock_test_w128" in report else None,
        "compass_w128": (
            f"masked={report['compass_test_w128']['exact']}/{report['compass_test_w128']['count']} "
            f"({100*report['compass_test_w128']['exact_rate']:.2f}%) | "
            f"gated={100*report['compass_test_w128']['gated_precision']:.2f}%@cov{100*report['compass_test_w128']['gated_coverage']:.2f}%"
        ) if "compass_test_w128" in report else None,
        "hud_cb": report.get("hud_colorblind"),
        "stress_2d": f"{report['stress_2digit']['exact']}/{report['stress_2digit']['count']}" if "stress_2digit" in report else None,
        "neg_reject": report.get("negative_rejection_audit"),
        "real_neg_audit": (
            {
                "rejected": report["real_negative_audit"]["rejected"],
                "total": report["real_negative_audit"]["total"],
                "rejection_rate": report["real_negative_audit"]["rejection_rate"],
                "by_category": {
                    k: f"{v['rejected']}/{v['total']} ({100*v['rejection_rate']:.2f}%)"
                    for k, v in report["real_negative_audit"]["by_category"].items()
                },
            }
            if "real_negative_audit" in report
            else None
        ),
        "latency_ms": {k: v["total_ms"] for k, v in lat.items()},
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
