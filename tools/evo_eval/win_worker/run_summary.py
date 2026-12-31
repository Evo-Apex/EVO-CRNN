"""Unified Windows Summary V3 observation worker (Mode D protocol) for any Evo version.

Emits ONLY canonical raw observations (`runtime.json`, 24-column `fields.csv`, and
lightweight metadata `summary.json`). Scoring, exclusions, and diffs live in `evo_eval.scoring`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

try:
    from evo_eval.win_worker import adapter, loader
except ModuleNotFoundError as _exc:
    if _exc.name not in ("evo_eval", "evo_eval.win_worker"):
        raise
    _WORKER_DIR = str(Path(__file__).resolve().parent)
    if _WORKER_DIR not in sys.path:
        sys.path.insert(0, _WORKER_DIR)
    import adapter
    import loader

FIELDS_CSV_COLUMNS: tuple[str, ...] = (
    "idx", "sample_id", "file", "screen_type", "true_aspect", "true_lang", "true_mode",
    "page_detected", "evo_lang", "evo_mode", "evo_champion", "field",
    "evo_val", "evo_status", "evo_raw", "evo_score",
    "v2_called", "v2_used", "fallback_called", "v2_text", "v2_conf", "v2_valid_prob",
    "v2_ms", "rapid_ms",
)


def _timing_stats(vals: list[float]) -> dict[str, float | None]:
    return {
        "p50": adapter.percentile(vals, 50, ndigits=3),
        "mean": round(sum(vals) / len(vals), 3) if vals else None,
        "p95": adapter.percentile(vals, 95, ndigits=3),
        "max": round(max(vals), 3) if vals else None,
    }


def tally_v2_counters(trace_log: list[dict[str, Any]], counters: Counter[str]) -> None:
    """Accumulate V2/fallback counts over ALL trace entries (including retries before deduplication)."""
    for tr in trace_log:
        if tr["v2_called"]:
            counters["v2_called"] += 1
            counters["v2_used" if tr["v2_used"] else "v2_fallback"] += 1
        elif tr["fallback_called"]:
            counters["rapid_only"] += 1


def main(argv: list[str] | None = None) -> int:
    for _stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    ap = argparse.ArgumentParser(description="Run Summary V3 Mode D observation worker on Windows.")
    ap.add_argument("--label", required=True)
    ap.add_argument("--load-mode", required=True, choices=["source_dir", "pyz"])
    ap.add_argument("--target-root", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crnn-mode", default="auto", choices=["auto", "live", "crnn_fusion", "crnn_only"])
    ap.add_argument("--crnn-variant", default="")
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--extra-env-json", default="")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--dataset-version", default="")
    args = ap.parse_args(argv)

    stage, out_dir = Path(args.stage).resolve(), Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    handle = loader.bootstrap_evo_target(
        label=args.label, load_mode=args.load_mode, target_root=args.target_root,
        rt_dir=out_dir / "_rt_summary", crnn_mode=args.crnn_mode, crnn_variant=args.crnn_variant,
        model_dir=args.model_dir or None, extra_env=adapter.parse_json_or_b64(args.extra_env_json),
    )
    handle.cv2.setNumThreads(1)
    ocr, layout, sp = handle.ocr, handle.layout, handle.summary_page

    lazy_eng = adapter.LazyOcrEngine.from_handle(handle, warmup=False)
    adapter.warmup_engines(handle, lazy_eng, field="summary_damage", v2_width=128)

    runtime_info = dict(handle.runtime_info)
    runtime_info.setdefault("schema_version", adapter.RAW_SCHEMA_VERSION)
    crnn_v2_mod = handle.modules.get("crnn_v2")
    if crnn_v2_mod is not None and hasattr(crnn_v2_mod, "should_use_v2"):
        runtime_info["should_use_v2"] = bool(crnn_v2_mod.should_use_v2(lazy_eng))
    adapter.atomic_write_json(out_dir / "runtime.json", runtime_info)
    print("RUNTIME:", json.dumps(runtime_info, ensure_ascii=False), flush=True)

    gt = json.loads(adapter.resolve_summary_gt(stage).read_text(encoding="utf-8-sig"))
    dataset_version = args.dataset_version.strip() or str(gt.get("dataset_version") or "").strip() or adapter.DEFAULT_SUMMARY_DATASET_VERSION
    gt_frames = gt["frames"][: args.max_frames] if args.max_frames > 0 else gt["frames"]
    if gt_frames:
        _ = adapter.resolve_summary_img(stage, gt_frames[0]["file"])

    langs = handle.filtered_languages()
    cfgs_summary = {lg: ocr.load_config(sp.CONFIG_NAME, lg) for lg in langs}

    trace_log: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    frame_timings_ms: list[float] = []
    stat_only_ms_list: list[float] = []
    rapid_calls_per_frame: list[int] = []
    entry_stats: Counter[str] = Counter()
    v2_counters: Counter[str] = Counter()
    csv_rows: list[dict[str, Any]] = []

    with adapter.patch_summary_crnn(handle, lazy_eng, trace_log=trace_log):
        for idx_loop, f in enumerate(gt_frames):
            idx = int(f["idx"])
            sample_id = str(f.get("sample_id") or f"#{idx:03d}")
            rg, tar = f["route_gt"], float(f["true_ar_float"])
            true_lang = rg["true_lang"]
            im = ocr.load_image(adapter.resolve_summary_img(stage, f["file"]))

            handle.reset_frame_state()
            layout.set_game_aspect(tar)
            bars = handle.game_aspect.find_bars(im, aspect=tar)
            if isinstance(bars, tuple):
                layout.set_bars(bars)

            gs = handle.screens.GameScreens(lazy_eng, langs=langs)
            page_d = gs.detect(im)
            cfg_used = cfgs_summary[gs.lang]

            trace_log.clear()
            rapid_before = lazy_eng.calls
            t0 = time.perf_counter()
            _, _, champ, mode, skip, match, mates = adapter.run_summary_full_frame(handle, lazy_eng, im, cfg_used)
            frame_timings_ms.append((time.perf_counter() - t0) * 1000.0)
            rapid_calls_per_frame.append(int(lazy_eng.calls - rapid_before))
            stat_only_ms_list.append(sum(float(r["total_ms"]) for r in trace_log))

            if rg["is_br_summary"]:
                entry_stats["summary_total"] += 1
                if page_d == "summary":
                    entry_stats["summary_entered"] += 1
                    if gs.lang == true_lang:
                        entry_stats["lang_ok"] += 1
                    if rg["true_champion"]:
                        entry_stats["champ_total"] += 1
                        if champ:
                            entry_stats["champ_ok"] += 1
                    if rg["true_mode"] == "wildcard":
                        entry_stats["wildcard_total"] += 1
                        if mode == "wildcard":
                            entry_stats["wildcard_ok"] += 1
            else:
                entry_stats["mixtape_total"] += 1
                if page_d == "summary":
                    entry_stats["mixtape_false_entry"] += 1

            tally_v2_counters(trace_log, v2_counters)
            trace_by_field = {rec["field"]: rec for rec in trace_log}
            persisted = adapter.extract_persisted_summary(page_d, match, mates)
            for k in adapter.SUMMARY_FIELD_KEYS:
                out_v = persisted[k]
                tr = trace_by_field.get(k)
                fout = (tr["final_out"] if tr else None) or {}
                role_part, fname_part = k.split(".", 1)
                evo_st = fout.get("status", "skipped" if (fname_part in skip and role_part in ("left", "right")) else "")
                evo_sc = fout.get("score")

                csv_rows.append({
                    "idx": idx, "sample_id": sample_id, "file": f["file"], "screen_type": rg["screen_type"],
                    "true_aspect": rg["true_aspect"], "true_lang": true_lang, "true_mode": rg["true_mode"],
                    "page_detected": page_d or "", "evo_lang": gs.lang or "", "evo_mode": mode or "",
                    "evo_champion": bool(champ), "field": k,
                    "evo_val": "" if out_v is None else json.dumps(out_v),
                    "evo_status": evo_st, "evo_raw": fout.get("raw", ""),
                    "evo_score": "" if evo_sc is None else round(float(evo_sc), 5),
                    "v2_called": bool(tr["v2_called"]) if tr else False,
                    "v2_used": bool(tr["v2_used"]) if tr else False,
                    "fallback_called": bool(tr["fallback_called"]) if tr else False,
                    "v2_text": tr["v2_text"] if tr else "",
                    "v2_conf": "" if (not tr or tr["v2_conf"] is None) else tr["v2_conf"],
                    "v2_valid_prob": "" if (not tr or tr["v2_valid_prob"] is None) else tr["v2_valid_prob"],
                    "v2_ms": tr["v2_ms"] if tr else 0.0, "rapid_ms": tr["rapid_ms"] if tr else 0.0,
                })

            if (idx_loop + 1) % 60 == 0 or (idx_loop + 1) == len(gt_frames):
                print(f"  [{args.label}/summary] {idx_loop + 1}/{len(gt_frames)} ({time.perf_counter() - t_start:.1f}s)", flush=True)

    elapsed_total = round(time.perf_counter() - t_start, 2)
    adapter.atomic_write_csv(out_dir / "fields.csv", FIELDS_CSV_COLUMNS, csv_rows)

    summary = {
        "schema_version": adapter.RAW_SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "label": args.label,
        "load_mode": args.load_mode,
        "effective_crnn_mode": handle.crnn_mode,
        "git_sha": runtime_info.get("git_sha", ""),
        "exe_sha256": runtime_info.get("exe_sha256", ""),
        "crnn_summary": runtime_info.get("crnn_summary"),
        "n_frames": len(gt_frames),
        "elapsed_total_s": elapsed_total,
        "frame_stat_ocr_ms": _timing_stats(frame_timings_ms),
        "stat_17_fields_only_ms": _timing_stats(stat_only_ms_list),
        "rapidocr_calls_per_frame_mean": round(sum(rapid_calls_per_frame) / len(rapid_calls_per_frame), 3) if rapid_calls_per_frame else 0.0,
        "rapidocr_calls_total_stat_phase": int(sum(rapid_calls_per_frame)),
        "v2_counters": dict(v2_counters),
        "entry": dict(entry_stats),
    }
    adapter.atomic_write_json(out_dir / "summary.json", summary)
    print(
        f"SUMMARY DONE [{args.label}] in {elapsed_total}s | frames={len(gt_frames)} | "
        f"full_p50={summary['frame_stat_ocr_ms']['p50']}ms | stat17_p50={summary['stat_17_fields_only_ms']['p50']}ms | "
        f"rapid/f={summary['rapidocr_calls_per_frame_mean']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
