#!/usr/bin/env python3
"""Evaluate a trained CRNN checkpoint & ONNX model across real, colorblind, and 2-digit suites."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from model.augment import COLORBLIND_MATRICES, simulate_colorblind_bgr
from model.export_onnx import load_model_from_checkpoint
from model.infer_onnx import OnnxHudInferencer, decode_logits
from model.metrics import compute_metrics, levenshtein_distance
from model.preprocess_crop import crop_bgr_to_tensor, default_mode_for_channels

# Deterministic Apex in-game colorblind palette transforms for stress testing.
APEX_PALETTE_TRANSFORMS = {
    "swap_gr": lambda bgr: bgr[:, :, (0, 2, 1)].copy(),
    "swap_br": lambda bgr: bgr[:, :, (2, 1, 0)].copy(),
    "swap_bg": lambda bgr: bgr[:, :, (1, 0, 2)].copy(),
    "equiluminant_red_tint": lambda bgr: _tint_foreground_equiluminant(bgr, target_bgr=(35, 35, 205)),
    "equiluminant_purple_tint": lambda bgr: _tint_foreground_equiluminant(bgr, target_bgr=(195, 45, 165)),
    "equiluminant_blue_tint": lambda bgr: _tint_foreground_equiluminant(bgr, target_bgr=(215, 95, 45)),
}


def _tint_foreground_equiluminant(bgr: np.ndarray, target_bgr: tuple[int, int, int]) -> np.ndarray:
    """Recolor bright glyphs over dark/gray panels into saturated low-luminance colorblind hues."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h = bgr.shape[0]
    bh = min(2, max(1, h // 6))
    border = np.concatenate([gray[:bh, :].ravel(), gray[h - bh :, :].ravel()])
    bg_luma = float(np.median(border))
    # Only tint dark-background bright-text crops so red/light panels keep realistic behavior.
    if bg_luma > 135.0:
        return simulate_colorblind_bgr(bgr, "deuteranopia")
    hi = max(float(np.percentile(gray, 98)), bg_luma + 25.0)
    alpha = np.clip((gray - bg_luma) / max(hi - bg_luma, 1.0), 0.0, 1.0)[:, :, None]
    bg_color = np.median(
        np.concatenate([bgr[:bh, :, :].reshape(-1, 3), bgr[h - bh :, :, :].reshape(-1, 3)], axis=0),
        axis=0,
    ).astype(np.float32)
    fg_color = np.array(target_bgr, dtype=np.float32)
    out = bg_color * (1.0 - alpha) + fg_color * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_pt_model(checkpoint_path: Path) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model, arch = load_model_from_checkpoint(ckpt)
    channels = int(ckpt.get("input_channels", getattr(model, "in_channels", 2)))
    meta = {
        "arch": arch,
        "input_mode": str(ckpt.get("input_mode") or default_mode_for_channels(channels)),
        "input_channels": channels,
        "input_height": int(ckpt.get("input_height", 32)),
        "input_width": int(ckpt.get("input_width", 96)),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def run_ort_manifest(
    session: ort.InferenceSession,
    rows: list[dict],
    data_root: Path,
    input_mode: str,
    height: int,
    width: int,
    transform=None,
    batch_size: int = 64,
) -> tuple[dict, list[dict], list[np.ndarray]]:
    input_name = session.get_inputs()[0].name
    refs: list[str] = []
    hyps: list[str] = []
    fields: list[str] = []
    errors: list[dict] = []
    all_logits: list[np.ndarray] = []

    tensors: list[np.ndarray] = []
    batch_rows: list[dict] = []

    def flush():
        if not tensors:
            return
        batch = np.stack(tensors, axis=0).astype(np.float32)
        logits = session.run(None, {input_name: batch})[0]
        all_logits.append(logits)
        preds = decode_logits(logits)
        for row, pred in zip(batch_rows, preds):
            ref = row["text"]
            refs.append(ref)
            hyps.append(pred)
            fields.append(row["field"])
            if pred != ref:
                errors.append(
                    {
                        "id": row["id"],
                        "field": row["field"],
                        "crop": row["crop"],
                        "reference": ref,
                        "prediction": pred,
                        "edit_distance": levenshtein_distance(ref, pred),
                    }
                )
        tensors.clear()
        batch_rows.clear()

    for row in rows:
        bgr = cv2.imread(str(data_root / row["crop"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(data_root / row["crop"])
        if transform is not None:
            bgr = transform(bgr)
        tensors.append(crop_bgr_to_tensor(bgr, height=height, width=width, input_mode=input_mode, augment_shift=False))
        batch_rows.append(row)
        if len(tensors) >= batch_size:
            flush()
    flush()
    return compute_metrics(refs, hyps, fields), errors, all_logits


def verify_pt_ort_parity(
    pt_model: torch.nn.Module,
    session: ort.InferenceSession,
    rows: list[dict],
    data_root: Path,
    input_mode: str,
    height: int,
    width: int,
) -> dict:
    input_name = session.get_inputs()[0].name
    max_abs_diff = 0.0
    decode_mismatches = 0
    tensors = []
    for row in rows:
        bgr = cv2.imread(str(data_root / row["crop"]), cv2.IMREAD_COLOR)
        tensors.append(crop_bgr_to_tensor(bgr, height=height, width=width, input_mode=input_mode, augment_shift=False))
    batch = np.stack(tensors, axis=0).astype(np.float32)
    with torch.no_grad():
        pt_logits = pt_model(torch.from_numpy(batch)).numpy()
    ort_logits = session.run(None, {input_name: batch})[0]
    max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    pt_dec = decode_logits(pt_logits)
    ort_dec = decode_logits(ort_logits)
    decode_mismatches = sum(a != b for a, b in zip(pt_dec, ort_dec))
    return {
        "samples": len(rows),
        "max_abs_logit_diff": round(max_abs_diff, 7),
        "decode_mismatches": decode_mismatches,
        "passed": max_abs_diff < 1e-4 and decode_mismatches == 0,
    }


def benchmark_single_core_huds(
    onnx_path: Path,
    input_mode: str,
    height: int,
    width: int,
    test_rows: list[dict],
    pool_root: Path,
    warmup_iters: int = 20,
    bench_passes: int = 3,
    fast_early_exit: bool = False,
) -> dict:
    cv2.setNumThreads(1)
    engine = OnnxHudInferencer(
        onnx_path,
        input_height=height,
        input_width=width,
        input_mode=input_mode,
        threads=1,
        fast_early_exit=fast_early_exit,
    )
    # Deduplicate test source HUD images
    unique_sources: list[Path] = []
    seen: set[str] = set()
    for row in test_rows:
        sf = row.get("source_file")
        if sf and sf not in seen:
            p = pool_root / sf
            if p.is_file():
                seen.add(sf)
                unique_sources.append(p)
    images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in unique_sources]
    images = [im for im in images if im is not None]
    if not images:
        return {"hud_images": 0}

    for i in range(warmup_iters):
        engine.infer(images[i % len(images)])

    totals: list[float] = []
    stages = {"preprocess": [], "tensorize": [], "onnx": [], "decode": [], "total": []}
    field_counts: list[int] = []
    for _ in range(bench_passes):
        for im in images:
            _, meta = engine.infer(im, profile=True)
            tm = meta["timing_ms"]
            totals.append(tm["total"])
            field_counts.append(meta["fields_detected"])
            for k in stages:
                stages[k].append(tm[k])

    # Also measure batch=1 ONNX forward only
    dummy = np.zeros((1, 2 if input_mode.startswith("2ch_") else 1, height, width), dtype=np.float32)
    for _ in range(30):
        engine.session.run(None, {engine.input_name: dummy})
    t0 = time.perf_counter()
    for _ in range(300):
        engine.session.run(None, {engine.input_name: dummy})
    b1_ms = (time.perf_counter() - t0) * 1000.0 / 300.0

    arr = np.array(totals, dtype=np.float64)
    return {
        "hud_images": len(images),
        "avg_fields_per_hud": round(float(np.mean(field_counts)), 2),
        "ort_batch1_ms": round(b1_ms, 4),
        "hud_mean_ms": round(float(np.mean(arr)), 3),
        "hud_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "hud_p99_ms": round(float(np.percentile(arr, 99)), 3),
        "stages_mean_ms": {k: round(float(np.mean(v)), 4) for k, v in stages.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--pool-root", type=Path, default=None)
    parser.add_argument("--stress-2digit-manifest", type=Path, default=None)
    parser.add_argument("--stress-2digit-root", type=Path, default=None)
    parser.add_argument("--fast-match", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    pt_model, meta = load_pt_model(args.checkpoint.expanduser().resolve())
    onnx_path = args.onnx.expanduser().resolve()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    data_dir = args.data_dir.expanduser().resolve()
    splits_dir = args.splits_dir.expanduser().resolve()
    val_rows = read_jsonl(splits_dir / "val.jsonl")
    test_rows = read_jsonl(splits_dir / "test.jsonl")

    mode = meta["input_mode"]
    h, w = meta["input_height"], meta["input_width"]

    val_metrics, val_errors, _ = run_ort_manifest(session, val_rows, data_dir, mode, h, w)
    test_metrics, test_errors, _ = run_ort_manifest(session, test_rows, data_dir, mode, h, w)
    parity = verify_pt_ort_parity(pt_model, session, test_rows, data_dir, mode, h, w)

    # Colorblind stress suite over real_test (Machado 3 CVD + 6 Apex palette/equiluminant tints)
    cb_suites: dict[str, dict] = {}
    cb_total_count = 0
    cb_total_exact = 0
    for kind in COLORBLIND_MATRICES:
        m, _, _ = run_ort_manifest(
            session, test_rows, data_dir, mode, h, w,
            transform=lambda img, k=kind: simulate_colorblind_bgr(img, k),
        )
        cb_suites[f"cvd_{kind}"] = {"exact": m["exact"], "count": m["count"], "exact_rate": round(m["exact_rate"], 5), "cer": round(m["cer"], 5)}
        cb_total_count += m["count"]
        cb_total_exact += m["exact"]
    for name, fn in APEX_PALETTE_TRANSFORMS.items():
        m, _, _ = run_ort_manifest(session, test_rows, data_dir, mode, h, w, transform=fn)
        cb_suites[f"apex_{name}"] = {"exact": m["exact"], "count": m["count"], "exact_rate": round(m["exact_rate"], 5), "cer": round(m["cer"], 5)}
        cb_total_count += m["count"]
        cb_total_exact += m["exact"]

    equiluminant_keys = ["apex_equiluminant_red_tint", "apex_equiluminant_purple_tint", "apex_equiluminant_blue_tint"]
    eq_exact = sum(cb_suites[k]["exact"] for k in equiluminant_keys)
    eq_count = sum(cb_suites[k]["count"] for k in equiluminant_keys)

    report = {
        "model": meta,
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_mib": round(onnx_path.stat().st_size / 1048576.0, 4),
        "parity": parity,
        "real_val": val_metrics,
        "real_test": test_metrics,
        "real_test_errors": test_errors,
        "stress_colorblind": {
            "overall_exact": cb_total_exact,
            "overall_count": cb_total_count,
            "overall_exact_rate": round(cb_total_exact / max(cb_total_count, 1), 5),
            "equiluminant_exact": eq_exact,
            "equiluminant_count": eq_count,
            "equiluminant_exact_rate": round(eq_exact / max(eq_count, 1), 5),
            "breakdown": cb_suites,
        },
    }

    if args.stress_2digit_manifest is not None and args.stress_2digit_manifest.is_file():
        s2_rows = read_jsonl(args.stress_2digit_manifest)
        s2_root = args.stress_2digit_root or args.stress_2digit_manifest.parent
        s2_metrics, s2_errors, _ = run_ort_manifest(session, s2_rows, s2_root, mode, h, w)
        report["stress_2digit"] = s2_metrics
        report["stress_2digit_errors_sample"] = s2_errors[:25]

    if args.pool_root is not None:
        report["benchmark_single_core"] = benchmark_single_core_huds(
            onnx_path, mode, h, w, test_rows, args.pool_root.expanduser().resolve(),
            fast_early_exit=args.fast_match,
        )

    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact = {
        "input_mode": mode,
        "onnx_mib": report["onnx_mib"],
        "parity_ok": parity["passed"],
        "real_val_exact": round(val_metrics["exact_rate"], 5),
        "real_test_exact": round(test_metrics["exact_rate"], 5),
        "real_test_cer": round(test_metrics["cer"], 5),
        "real_test_errs": len(test_errors),
        "cb_overall_exact": report["stress_colorblind"]["overall_exact_rate"],
        "cb_equiluminant_exact": report["stress_colorblind"]["equiluminant_exact_rate"],
        "hud_mean_ms": report.get("benchmark_single_core", {}).get("hud_mean_ms"),
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
