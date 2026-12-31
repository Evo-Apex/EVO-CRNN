"""Persistent warmed-up latency worker subprocess for alternating Windows benchmarks.

Both `live`/`crnn_v2` and `crnn_fusion`/`crnn_only` arms execute identical production
pipelines via `adapter.py` (including full `sp.read_summary` + `tm.read_teammates` in
`summary_300_full`). Speaks newline-delimited JSON over stdin/stdout while isolating
Evo prints to stderr.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import io
import json
import os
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

ALL_LATENCY_SUITES: tuple[str, ...] = (
    "main_hud_fixed",
    "main_hud_auto",
    "main_e2e_auto",
    "xp_56_auto",
    "xp_56_fixed",
    "xp_56_prod_fixed",
    "summary_300_full",
    "summary_300_stat17",
)

_FIXED_DT = datetime(2026, 12, 30, 12, 0, 0)


def _auto_layout_and_lang(handle: Any, lazy_eng: Any, legend_det: Any, langs: list[str], img: Any) -> tuple[float, Any, str]:
    """Run auto aspect vote + bar detection + screen language detection outside timed loops."""
    handle.reset_frame_state()
    H, W = img.shape[:2]
    gs = handle.screens.GameScreens(lazy_eng, langs=langs)
    ar, _ = handle.game_aspect.AspectGuess(legend_det, lambda: list(gs.detectors.values())).vote(img)
    v = ar if ar else W / H
    handle.layout.set_game_aspect(v)
    bars = handle.game_aspect.find_bars(img, aspect=v)
    ub = bars if isinstance(bars, tuple) else None
    if ub is not None:
        handle.layout.set_bars(ub)
    _ = gs.detect(img)
    return v, ub, gs.lang


def main(argv: list[str] | None = None) -> int:
    for _stream in (sys.stdin, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    orig_stdout = sys.stdout
    saved_stdout_fd: int | None = None
    proto_fd_stream: Any = None
    proto_out: Any = orig_stdout
    try:
        stdout_fd = orig_stdout.fileno()
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, io.UnsupportedOperation, ValueError, OSError):
        stdout_fd = stderr_fd = None

    if stdout_fd == 1 and stderr_fd is not None:
        try:
            orig_stdout.flush()
            sys.stderr.flush()
            saved_stdout_fd = os.dup(1)
            os.dup2(stderr_fd, 1)
            proto_fd_stream = open(saved_stdout_fd, "w", encoding="utf-8", buffering=1, closefd=False)
            proto_out = proto_fd_stream
        except OSError:
            if saved_stdout_fd is not None:
                try:
                    os.close(saved_stdout_fd)
                except OSError:
                    pass
                saved_stdout_fd = None
            proto_fd_stream = None
            proto_out = orig_stdout

    if proto_out is orig_stdout and hasattr(proto_out, "reconfigure"):
        try:
            proto_out.reconfigure(encoding="utf-8")
        except Exception:
            pass
    sys.stdout = sys.stderr

    def _proto_send(payload: dict[str, Any]) -> None:
        proto_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proto_out.flush()

    try:
        ap = argparse.ArgumentParser(description="Persistent warmed-up Evo latency worker.")
        ap.add_argument("--label", required=True)
        ap.add_argument("--load-mode", required=True, choices=["source_dir", "pyz"])
        ap.add_argument("--target-root", required=True)
        ap.add_argument("--stage", required=True)
        ap.add_argument("--rt-dir", required=True)
        ap.add_argument("--crnn-mode", default="auto", choices=["auto", "live", "crnn_fusion", "crnn_only"])
        ap.add_argument("--crnn-variant", default="")
        ap.add_argument("--model-dir", default="")
        ap.add_argument("--extra-env-json", default="")
        ap.add_argument("--suites", default=",".join(ALL_LATENCY_SUITES))
        ap.add_argument("--max-summary-frames", type=int, default=0)
        args = ap.parse_args(argv)

        stage = Path(args.stage).resolve()
        requested_suites = {s.strip() for s in args.suites.split(",") if s.strip()}
        need_hud = bool(requested_suites & {"main_hud_fixed", "main_hud_auto", "main_e2e_auto"})

        handle = loader.bootstrap_evo_target(
            label=args.label, load_mode=args.load_mode, target_root=args.target_root,
            rt_dir=args.rt_dir, crnn_mode=args.crnn_mode, crnn_variant=args.crnn_variant,
            model_dir=args.model_dir or None, extra_env=adapter.parse_json_or_b64(args.extra_env_json),
            require_replay_analysis=need_hud,
        )
        handle.cv2.setNumThreads(1)
        ocr, hud, xp_page = handle.ocr, handle.hud, handle.xp_page
        screens, game_aspect, layout, sp = handle.screens, handle.game_aspect, handle.layout, handle.summary_page

        lazy_eng = adapter.LazyOcrEngine.from_handle(handle, warmup=False)
        adapter.warmup_engines(handle, lazy_eng, field="damage", v2_width=96)
        v2_eng = handle.capabilities.get("crnn_v2_engine")
        use_rt_wrapper = adapter.should_use_rt_wrapper(handle)
        crnn_only_mode = use_rt_wrapper and (handle.crnn_mode == "crnn_only")

        legend_det = handle.legends.LegendDetector()
        weapon_det = handle.weapons.WeaponDetector()
        name_cfg = ocr.load_config("player_name.json")
        langs = handle.filtered_languages()

        # --- Preload requested suite fixtures OUTSIDE timed loops ---
        main_hud_auto: list[tuple[str, Any, Any, float, Any]] = []
        main_hud_fixed: list[tuple[str, Any, Any, float, Any]] = []
        main_e2e_auto: list[tuple[str, Path]] = []

        if need_hud:
            ids_path = adapter.resolve_first(
                (
                    stage / "latency_main_ids.json",
                    stage / "data" / "latency_main_ids.json",
                    stage / "non-summary-090b2-eval" / "bench-090b2" / "scripts" / "latency_main_ids.json",
                    stage / "data" / "non-summary-090b2-eval" / "bench-090b2" / "scripts" / "latency_main_ids.json",
                ),
                "latency_main_ids.json",
            )
            main_rows_all = {
                r["sid"]: r
                for r in (json.loads(ln) for ln in adapter.resolve_frozen_jsonl(stage, "main").read_text(encoding="utf-8").splitlines() if ln.strip())
            }
            for sid in json.loads(ids_path.read_text(encoding="utf-8")):
                r = main_rows_all[sid]
                p = adapter.resolve_ns_image(stage, r["file"])
                main_e2e_auto.append((sid, p))
                if requested_suites & {"main_hud_fixed", "main_hud_auto"}:
                    img = ocr.load_image(p)
                    H, W = img.shape[:2]
                    if "main_hud_auto" in requested_suites:
                        v, ub, lg = _auto_layout_and_lang(handle, lazy_eng, legend_det, langs, img)
                        h_a = hud.Hud(lazy_eng, legends=legend_det, lang=lg)
                        sn_a = h_a.top_snip(img)
                        sn_a.img = sn_a.img.copy()
                        main_hud_auto.append((sid, h_a, sn_a, v, ub))
                    if "main_hud_fixed" in requested_suites:
                        handle.reset_frame_state()
                        verified = (
                            r.get("true_aspect") not in ("unknown", "other", None)
                            and r.get("aspect_basis") == "pixels"
                            and adapter.ref_bars(r) is not None
                            and r.get("lang") in ("zh-CN", "zh-TW", "en")
                        )
                        vf = adapter.recorded_aspect(r["true_aspect"] if verified else r.get("aspect", ""), W, H)
                        bf = adapter.ref_bars(r) if verified else None
                        lgf = r["lang"] if verified else (r.get("recorded_lang") or r.get("lang") or "zh-CN")
                        layout.set_game_aspect(vf)
                        bars_f = game_aspect.find_bars(img, aspect=vf) if bf is None else bf
                        ubf = bars_f if isinstance(bars_f, tuple) else None
                        if ubf is not None:
                            layout.set_bars(ubf)
                        h_f = hud.Hud(lazy_eng, legends=legend_det, lang=lgf if lgf in langs else "zh-CN")
                        sn_f = h_f.top_snip(img)
                        sn_f.img = sn_f.img.copy()
                        main_hud_fixed.append((sid, h_f, sn_f, vf, ubf))

        xp_cases_auto: list[tuple[str, Any, dict[str, Any], float, Any]] = []
        xp_cases_fixed: list[tuple[str, Any, dict[str, Any], float, Any]] = []
        if requested_suites & {"xp_56_auto", "xp_56_fixed", "xp_56_prod_fixed"}:
            xp_rows = [
                r
                for r in (json.loads(ln) for ln in adapter.resolve_frozen_jsonl(stage, "xp").read_text(encoding="utf-8").splitlines() if ln.strip())
                if r["scene"] == "xp"
            ]
            xp_cfgs = {lg: ocr.load_config("xp.json", lg) for lg in langs}
            for r in xp_rows:
                sid = r["sid"]
                img = ocr.load_image(adapter.resolve_ns_image(stage, r["file"]))
                H, W = img.shape[:2]
                if "xp_56_auto" in requested_suites:
                    v, ub, lg = _auto_layout_and_lang(handle, lazy_eng, legend_det, langs, img)
                    xp_cases_auto.append((sid, img, xp_cfgs[lg], v, ub))
                if requested_suites & {"xp_56_fixed", "xp_56_prod_fixed"}:
                    handle.reset_frame_state()
                    vf = adapter.recorded_aspect(r.get("aspect", ""), W, H)
                    layout.set_game_aspect(vf)
                    bars_f = game_aspect.find_bars(img, aspect=vf)
                    ubf = bars_f if isinstance(bars_f, tuple) else None
                    lgf = r.get("lang") if r.get("lang") in xp_cfgs else "zh-CN"
                    xp_cases_fixed.append((sid, img, xp_cfgs[lgf], vf, ubf))

        summary_cases: list[tuple[int, Path, float, Any, dict[str, Any], list[tuple[str, dict[str, Any]]]]] = []
        if requested_suites & {"summary_300_full", "summary_300_stat17"}:
            gt_frames = json.loads(adapter.resolve_summary_gt(stage).read_text(encoding="utf-8-sig"))["frames"]
            if args.max_summary_frames > 0:
                gt_frames = gt_frames[: args.max_summary_frames]
            cfgs_summary = {lg: ocr.load_config(sp.CONFIG_NAME, lg) for lg in langs}
            specs_by_lang = {lg: adapter.summary_stat17_specs(cfg) for lg, cfg in cfgs_summary.items()}
            for f in gt_frames:
                img_path = adapter.resolve_summary_img(stage, f["file"])
                im = ocr.load_image(img_path)
                tar = float(f["true_ar_float"])
                handle.reset_frame_state()
                layout.set_game_aspect(tar)
                bars_raw = game_aspect.find_bars(im, aspect=tar)
                ub = bars_raw if isinstance(bars_raw, tuple) else None
                if ub is not None:
                    layout.set_bars(ub)
                gs = screens.GameScreens(lazy_eng, langs=langs)
                _ = gs.detect(im)
                summary_cases.append((int(f["idx"]), img_path, tar, ub, cfgs_summary[gs.lang], specs_by_lang[gs.lang]))

        def run_suite(suite_name: str) -> dict[str, Any]:
            if v2_eng is not None and hasattr(v2_eng, "consume_stats"):
                v2_eng.consume_stats()
            c0 = lazy_eng.calls
            rt_stats = [0, 0]
            times_ms: list[float] = []
            errors, last_error, admitted_cnt = 0, "", 0

            if suite_name in ("main_hud_auto", "main_hud_fixed"):
                for _sid, h, snip, v, ub in (main_hud_auto if suite_name == "main_hud_auto" else main_hud_fixed):
                    handle.reset_frame_state()
                    layout.set_game_aspect(v)
                    layout.set_bars(ub)
                    frame_st: tuple[int, int] | None = None
                    t0 = time.perf_counter_ns()
                    try:
                        if use_rt_wrapper:
                            _, frame_st = adapter.run_hud_crnn_runtime(handle, h, snip, lazy_eng, fusion=not crnn_only_mode, collect_trace=False)
                        else:
                            _ = h.read_top(snip)
                    except Exception as exc:
                        errors, last_error = errors + 1, f"{type(exc).__name__}: {exc}"
                    times_ms.append((time.perf_counter_ns() - t0) / 1e6)
                    if frame_st is not None:
                        rt_stats[0] += frame_st[0]
                        rt_stats[1] += frame_st[1]

            elif suite_name == "main_e2e_auto":
                for _sid, p in main_e2e_auto:
                    handle.reset_frame_state()
                    frame_st, was_admitted = None, False
                    t0 = time.perf_counter_ns()
                    try:
                        img = ocr.load_image(p)
                        layout.set_bars(None)
                        layout.set_game_aspect(None)
                        gs = screens.GameScreens(lazy_eng, langs=langs)
                        ar, _ = game_aspect.AspectGuess(legend_det, lambda: list(gs.detectors.values())).vote(img)
                        use = ar or (img.shape[1] / img.shape[0])
                        layout.set_game_aspect(use)
                        bars = game_aspect.find_bars(img, aspect=use)
                        if isinstance(bars, tuple):
                            layout.set_bars(bars)
                        page = gs.detect(img)
                        h = hud.Hud(lazy_eng, legends=legend_det, lang=gs.lang)
                        watcher = handle.make_in_match_watcher(h, name_cfg=name_cfg, weapons=weapon_det)
                        watcher.update(page, img, _FIXED_DT)
                        if watcher.tops:
                            was_admitted = True
                            if use_rt_wrapper:
                                _, frame_st = adapter.run_hud_crnn_runtime(handle, h, watcher.tops[-1], lazy_eng, fusion=not crnn_only_mode, collect_trace=False)
                            else:
                                _ = h.read_top(watcher.tops[-1])
                    except Exception as exc:
                        errors, last_error = errors + 1, f"{type(exc).__name__}: {exc}"
                    times_ms.append((time.perf_counter_ns() - t0) / 1e6)
                    if was_admitted:
                        admitted_cnt += 1
                    if frame_st is not None:
                        rt_stats[0] += frame_st[0]
                        rt_stats[1] += frame_st[1]

            elif suite_name in ("xp_56_auto", "xp_56_fixed", "xp_56_prod_fixed"):
                prod_chain = "_prod_" in suite_name
                for _sid, img, cfg, v, ub in (xp_cases_auto if suite_name == "xp_56_auto" else xp_cases_fixed):
                    handle.reset_frame_state()
                    layout.set_game_aspect(v)
                    layout.set_bars(ub)
                    frame_st = None
                    t0 = time.perf_counter_ns()
                    try:
                        if use_rt_wrapper:
                            _, frame_st = adapter.run_xp_crnn_runtime(handle, img, cfg, lazy_eng, prod_chain=prod_chain, fusion=not crnn_only_mode, collect_trace=False)
                        elif prod_chain:
                            _, rp_raw = xp_page.read_rp(lazy_eng, img, cfg)
                            _, _ = xp_page.read_xp(lazy_eng, img, cfg, known=rp_raw)
                        else:
                            _, _ = xp_page.read_xp(lazy_eng, img, cfg)
                    except Exception as exc:
                        errors, last_error = errors + 1, f"{type(exc).__name__}: {exc}"
                    times_ms.append((time.perf_counter_ns() - t0) / 1e6)
                    if frame_st is not None:
                        rt_stats[0] += frame_st[0]
                        rt_stats[1] += frame_st[1]

            elif suite_name in ("summary_300_full", "summary_300_stat17"):
                is_full = suite_name == "summary_300_full"
                with adapter.patch_summary_crnn(handle, lazy_eng, stats_box=rt_stats):
                    for _idx, img_path, tar, ub, cfg_used, specs in summary_cases:
                        im = ocr.load_image(img_path)
                        handle.reset_frame_state()
                        layout.set_game_aspect(tar)
                        layout.set_bars(ub)
                        t0 = time.perf_counter_ns()
                        try:
                            if is_full:
                                _ = adapter.run_summary_full_frame(handle, lazy_eng, im, cfg_used)
                            else:
                                _ = adapter.run_summary_stat17_frame(handle, lazy_eng, im, cfg_used, specs)
                        except Exception as exc:
                            errors, last_error = errors + 1, f"{type(exc).__name__}: {exc}"
                        times_ms.append((time.perf_counter_ns() - t0) / 1e6)
            else:
                raise ValueError(f"Unknown latency suite: {suite_name}")

            rapid_calls = lazy_eng.calls - c0
            if use_rt_wrapper:
                v2_hits, v2_fb = rt_stats[0], rt_stats[1]
            elif v2_eng is not None and hasattr(v2_eng, "consume_stats"):
                st = v2_eng.consume_stats()
                v2_hits, v2_fb = int(st[0]), int(st[1])
            else:
                v2_hits, v2_fb = 0, 0

            return {
                "ok": True, "label": args.label, "suite": suite_name, "n": len(times_ms),
                "admitted": admitted_cnt, "errors": errors, "last_error": last_error,
                "p50": adapter.percentile(times_ms, 50), "p95": adapter.percentile(times_ms, 95),
                "mean": round(sum(times_ms) / len(times_ms), 4) if times_ms else None,
                "ms": [round(x, 4) for x in times_ms],
                "rapid_calls": int(rapid_calls), "v2_hits": int(v2_hits), "v2_fallbacks": int(v2_fb),
            }

        _proto_send({"ready": True, "label": args.label, "runtime": handle.runtime_info})
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            cmd = msg.get("cmd")
            if cmd == "quit":
                _proto_send({"ok": True, "bye": True})
                break
            if cmd == "run":
                res = run_suite(str(msg["suite"]))
                res["round"] = int(msg.get("round", 0))
                _proto_send(res)
            else:
                _proto_send({"ok": False, "error": f"Unknown command: {cmd!r}"})
        return 0
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        if proto_fd_stream is not None:
            try:
                proto_fd_stream.flush()
                proto_fd_stream.close()
            except Exception:
                pass
        if saved_stdout_fd is not None:
            try:
                os.dup2(saved_stdout_fd, 1)
            except OSError:
                pass
            try:
                os.close(saved_stdout_fd)
            except OSError:
                pass
        sys.stdout = orig_stdout


if __name__ == "__main__":
    raise SystemExit(main())
