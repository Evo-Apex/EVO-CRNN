"""Unified Windows non-summary evaluation worker for any Evo version.

Supports frozen main.jsonl, xp.jsonl, and other.jsonl across Evo 0.8.7b, 0.8.9,
0.9.0b2 (crnn_v2), 090B3 (crnn_runtime), and latest beta (evo_log).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import traceback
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

_FIXED_DT = datetime(2026, 12, 30, 12, 0, 0)


def scope_for(row: dict[str, Any]) -> str:
    sn = row["scene"]
    if sn in ("in_match", "spectate", "inventory"):
        return "hud"
    if sn == "account":
        return "xp"
    if sn in ("xp", "lobby", "eliminated"):
        return sn
    return "pack" if sn in ("pack_open", "pack_multi") else "route"


def variants_for(row: dict[str, Any], dataset: str):
    """Yield `(mode_name, aspect_str_or_none, lang_or_none, override_bars_or_none, lock_screens_lang)`."""
    yield ("auto", None, None, None, False)
    if dataset == "main":
        if (
            row.get("true_aspect") not in ("unknown", "other", None)
            and row.get("aspect_basis") == "pixels"
            and adapter.ref_bars(row) is not None
            and row.get("lang") in ("zh-CN", "zh-TW", "en")
        ):
            yield ("verified", row["true_aspect"], row["lang"], adapter.ref_bars(row), False)
        yield ("recorded", row.get("aspect", ""), row.get("recorded_lang") or row.get("lang"), None, False)
    elif dataset in ("other", "xp"):
        use_true = dataset == "other" and row.get("true_aspect") not in ("unknown", "other", None) and row.get("aspect_basis") == "pixels"
        ar = row["true_aspect"] if use_true else row.get("aspect", "")
        br = adapter.ref_bars(row) if use_true else None
        lg = row.get("lang") if row.get("lang") in ("zh-CN", "zh-TW", "en") else (row.get("recorded_lang") or None)
        yield ("fixed", ar, lg, br, True)


def _pack_pack(pack: Any) -> dict[str, Any]:
    return {k: getattr(pack, k, None) for k in ("page", "quantity", "remaining")}


def _run_hud_live_observed(handle: loader.EvoRuntimeHandle, h: Any, snip: Any, lazy_eng: Any) -> dict[str, Any]:
    """Run native `h.read_top(snip)` with purely non-invasive ROI/icon/V2/RapidOCR observation."""
    hud_mod = handle.hud
    v2_eng = handle.capabilities.get("crnn_v2_engine")
    field_rois = adapter.compute_fixed_hud_rois(h, snip)
    field_trace = {k: adapter.empty_hud_field_trace(field_rois[k]) for k in adapter.HUD_KEYS}

    top = h.cfg["top_right"]
    kp_cfg, dmg_cfg = top["kp_row"], top["damage"]
    kp_row_names = tuple(getattr(hud_mod, "KP_ROW", ("kills", "assists", "participation")))
    min_dw = int(getattr(hud_mod, "MIN_DIGIT_WIDTH", 6))

    icons_obs: dict[str, dict[str, Any]] = {}
    accepted_kp: dict[str, Any] = {}
    v2_one_events: list[dict[str, Any]] = []
    current_field: list[str | None] = [None]

    kp_tpls = getattr(h, "_kp_outlines", None) or getattr(h, "kp_templates", None) or {}
    dmg_tpl = getattr(h, "_icon_outline", None)
    if dmg_tpl is None:
        dmg_tpl = getattr(h, "icon_template", None)
    tpl_keys = {id(t): k for k, t in kp_tpls.items() if t is not None}
    if dmg_tpl is not None:
        tpl_keys[id(dmg_tpl)] = "damage"

    orig_kp_icons, orig_texts = getattr(h, "_kp_icons", None), getattr(h, "_texts", None)
    orig_damage, orig_kp_number = getattr(h, "_damage", None), getattr(h, "_kp_number", None)
    orig_number_v2, orig_region = getattr(h, "_number_v2", None), getattr(snip, "region", None)
    orig_v2_infer_one = getattr(v2_eng, "infer_one", None) if v2_eng is not None else None
    patched_match_name: str | None = None
    orig_match_fn: Any = None

    if tpl_keys:
        cand_names = ("_best_match_outline", "best_match", "_best_match_region") if getattr(h, "_kp_outlines", None) else ("best_match", "_best_match_outline", "_best_match_region")
        for cand_fn in cand_names:
            fn = getattr(hud_mod, cand_fn, None)
            if callable(fn):
                patched_match_name, orig_match_fn = cand_fn, fn

                def _obs_match(region: Any, template: Any, _orig=fn, _mname=cand_fn) -> Any:
                    res = _orig(region, template)
                    k = tpl_keys.get(id(template))
                    if k is not None and isinstance(res, tuple) and len(res) >= 3:
                        sc, x, y = float(res[0]), int(res[1]), int(res[2])
                        cfg_cell = dmg_cfg if k == "damage" else kp_cfg
                        win = cfg_cell["cell" if k == "damage" else "area"]
                        box = adapter.roi_xywh(snip.map.box([win[0] + x, win[1] + y, template.shape[1], template.shape[0]])) if sc >= 0 else None
                        icons_obs[k] = {"score": round(sc, 6), "box": box, "threshold": cfg_cell["min_similarity"], "method": _mname, "local_xy": [x, y]}
                    return res

                setattr(hud_mod, cand_fn, _obs_match)
                break

    if callable(orig_kp_icons):
        def _obs_kp_icons(*a: Any, **kw: Any) -> Any:
            sel = orig_kp_icons(*a, **kw)
            if isinstance(sel, dict):
                accepted_kp.update(sel)
            return sel
        h._kp_icons = _obs_kp_icons

    if callable(orig_v2_infer_one):
        def _obs_v2_infer_one(crop_bgr: Any, field: str, *a: Any, **kw: Any) -> Any:
            dec = orig_v2_infer_one(crop_bgr, field, *a, **kw)
            v2_one_events.append({"field": field, "dec": adapter.dec_to_dict(dec)})
            return dec
        v2_eng.infer_one = _obs_v2_infer_one

    if callable(orig_texts):
        def _obs_texts(piece: Any) -> Any:
            c0 = lazy_eng.calls
            out = orig_texts(piece)
            fk = current_field[0]
            if fk in field_trace:
                ft = field_trace[fk]
                ft["fallback_entered"] = True
                if lazy_eng.calls > c0:
                    ft["rapid_called"] = True
                ft["rapid_raw"] = [t for t, _ in out]
                ft["rapid_scores"] = [round(float(s), 5) for _, s in out]
            return out
        h._texts = _obs_texts

    if callable(orig_damage):
        def _obs_damage(s: Any, t: Any) -> Any:
            current_field[0] = "damage"
            try:
                return orig_damage(s, t)
            finally:
                current_field[0] = None
        h._damage = _obs_damage

    if callable(orig_kp_number):
        def _obs_kp_number(s: Any, t: Any, ic: Any, name: str) -> Any:
            current_field[0] = name
            try:
                return orig_kp_number(s, t, ic, name)
            finally:
                current_field[0] = None
        h._kp_number = _obs_kp_number

    if callable(orig_number_v2):
        def _obs_number_v2(raw_piece: Any, field_name: str, bounds: Any, *a: Any, **kw: Any) -> Any:
            fk = "squads_left" if field_name == "remaining_squads" else field_name
            current_field[0] = fk
            v2_one_events.clear()
            out = orig_number_v2(raw_piece, field_name, bounds, *a, **kw)
            if fk in field_trace and v2_one_events:
                ev = v2_one_events[-1]
                ft = field_trace[fk]
                ft.update(v2_called=True, v2_dec=ev["dec"])
                if isinstance(out, tuple) and out[0] is not None:
                    ft["v2_accepted"] = True
                elif ev["dec"] is not None and not ev["dec"].get("rejected", True):
                    ft["v2_out_of_range"] = True
            return out
        h._number_v2 = _obs_number_v2

    roi_to_fixed = {tuple(top["fields"][k]["roi"]): k for k in top.get("fields", {})}
    if callable(orig_region) and roi_to_fixed:
        def _obs_region(roi: Any) -> Any:
            fk = roi_to_fixed.get(tuple(roi))
            if fk is not None:
                current_field[0] = fk
            return orig_region(roi)
        snip.region = _obs_region

    if v2_eng is not None and hasattr(v2_eng, "consume_stats"):
        v2_eng.consume_stats()
    rapid_before = lazy_eng.calls
    try:
        vals, scores, shown = h.read_top(snip)
    finally:
        if patched_match_name is not None:
            setattr(hud_mod, patched_match_name, orig_match_fn)
        for obj, attr, orig in (
            (h, "_kp_icons", orig_kp_icons), (h, "_texts", orig_texts), (h, "_damage", orig_damage),
            (h, "_kp_number", orig_kp_number), (h, "_number_v2", orig_number_v2),
            (snip, "region", orig_region), (v2_eng, "infer_one", orig_v2_infer_one),
        ):
            if obj is not None and callable(orig):
                setattr(obj, attr, orig)

    rapid_delta = lazy_eng.calls - rapid_before
    v2_hits, v2_fallbacks = (0, 0)
    if v2_eng is not None and hasattr(v2_eng, "consume_stats"):
        st = v2_eng.consume_stats()
        v2_hits, v2_fallbacks = int(st[0]), int(st[1])

    try:
        kp_area = kp_cfg["area"]
        row_shown = any(k in accepted_kp for k in kp_row_names)
        for k in kp_row_names:
            if k in icons_obs:
                icons_obs[k]["accepted"] = k in accepted_kp
            if row_shown and k in accepted_kp:
                left = accepted_kp[k][1] + 1
                right = min(left + kp_cfg["digit_width"], kp_area[0] + kp_area[2])
                later = [accepted_kp[j][0] for j in kp_row_names[kp_row_names.index(k) + 1 :] if j in accepted_kp]
                if later:
                    right = min(right, later[0] - kp_cfg["gap_before_next"])
                dy, dh = kp_cfg["digits"]
                if right - left >= min_dw:
                    px_roi = adapter.roi_xywh(snip.region(kp_area).map.box([left, dy, right - left, dh]))
                    field_rois[k] = field_trace[k]["roi"] = field_trace[k]["v2_roi"] = px_roi
    except Exception:
        pass
    try:
        if "damage" in icons_obs:
            dmg_acc = icons_obs["damage"]["score"] >= dmg_cfg["min_similarity"]
            icons_obs["damage"]["accepted"] = dmg_acc
            if dmg_acc:
                d_cell = dmg_cfg["cell"]
                left = d_cell[0] + icons_obs["damage"]["local_xy"][0] + dmg_cfg["template_box"][2] + 1
                right = d_cell[0] + d_cell[2]
                if right - left >= min_dw:
                    px_roi = adapter.roi_xywh(snip.region(d_cell).map.box([left, d_cell[1], right - left, d_cell[3]]))
                    field_rois["damage"] = field_trace["damage"]["roi"] = field_trace["damage"]["v2_roi"] = px_roi
    except Exception:
        pass

    for k in adapter.HUD_KEYS:
        field_trace[k].update(value=vals.get(k), score=(None if scores.get(k) is None else round(float(scores[k]), 5)), shown=(k in shown))

    return {
        "hud_snip": [int(snip.x0), int(snip.y0), int(snip.img.shape[1]), int(snip.img.shape[0])],
        "icons": icons_obs, "fields": field_trace, "field_rois": field_rois,
        "rapid_calls": int(rapid_delta), "v2_hits": v2_hits, "v2_fallbacks": v2_fallbacks,
    }


def _run_xp_scope(handle: loader.EvoRuntimeHandle, img: Any, use_lang: str, lazy_eng: Any) -> dict[str, Any]:
    cfg = handle.ocr.load_config("xp.json", use_lang)
    if adapter.should_use_rt_wrapper(handle):
        trace, _ = adapter.run_xp_crnn_runtime(
            handle, img, cfg, lazy_eng, prod_chain=False, fusion=(handle.crnn_mode == "crnn_fusion"), collect_trace=True
        )
        return trace

    xp_page, v2_eng = handle.xp_page, handle.capabilities.get("crnn_v2_engine")
    if v2_eng is not None and hasattr(v2_eng, "consume_stats"):
        v2_eng.consume_stats()
    c0 = lazy_eng.calls
    xp_out, problems = xp_page.read_xp(lazy_eng, img, cfg)
    rapid_xp = lazy_eng.calls - c0
    v2_hits, v2_fb = (0, 0)
    if v2_eng is not None and hasattr(v2_eng, "consume_stats"):
        st = v2_eng.consume_stats()
        v2_hits, v2_fb = int(st[0]), int(st[1])
    c1 = lazy_eng.calls
    rp_verified, _ = xp_page.read_rp(lazy_eng, img, cfg)
    rapid_rp = lazy_eng.calls - c1
    if v2_eng is not None and hasattr(v2_eng, "consume_stats"):
        v2_eng.consume_stats()
    v2_standalone, _ = adapter.eval_xp_v2_standalone(handle, img, cfg)
    res: dict[str, Any] = {
        "xp": adapter.pack_xp_dict(xp_out, problems, rp_verified, cfg),
        "rapid_calls": int(rapid_xp), "rapid_calls_read_xp": int(rapid_xp), "rapid_calls_read_rp": int(rapid_rp),
        "v2_hits": v2_hits, "v2_fallbacks": v2_fb,
    }
    if v2_standalone is not None:
        res["v2_standalone"] = v2_standalone
    return res


def main(argv: list[str] | None = None) -> int:
    for _stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    ap = argparse.ArgumentParser(description="Run non-summary Evo evaluation on Windows.")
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
    ap.add_argument("--datasets", default="main,other,xp")
    args = ap.parse_args(argv)

    stage, out_dir = Path(args.stage).resolve(), Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    handle = loader.bootstrap_evo_target(
        label=args.label, load_mode=args.load_mode, target_root=args.target_root,
        rt_dir=out_dir / "_rt_nonsummary", crnn_mode=args.crnn_mode, crnn_variant=args.crnn_variant,
        model_dir=args.model_dir or None, extra_env=adapter.parse_json_or_b64(args.extra_env_json),
        require_replay_analysis=bool({"main", "other"} & set(datasets)),
    )
    handle.cv2.setNumThreads(1)
    ocr = handle.ocr
    lazy_eng = adapter.LazyOcrEngine.from_handle(handle, warmup=False)
    adapter.warmup_engines(handle, lazy_eng, field="damage", v2_width=96)

    runtime_info = dict(handle.runtime_info)
    runtime_info.setdefault("schema_version", adapter.RAW_SCHEMA_VERSION)
    crnn_v2_mod = handle.modules.get("crnn_v2")
    if crnn_v2_mod is not None and hasattr(crnn_v2_mod, "should_use_v2"):
        runtime_info["should_use_v2"] = bool(crnn_v2_mod.should_use_v2(lazy_eng))
    adapter.atomic_write_json(out_dir / "runtime.json", runtime_info)
    print("RUNTIME:", json.dumps(runtime_info, ensure_ascii=False), flush=True)

    legend_det = handle.legends.LegendDetector()
    weapon_det = handle.weapons.WeaponDetector()
    name_cfg = ocr.load_config("player_name.json")
    langs = handle.filtered_languages()
    use_rt_wrapper = adapter.should_use_rt_wrapper(handle)
    t_total = time.perf_counter()

    for ds in datasets:
        rows = [json.loads(line) for line in adapter.resolve_frozen_jsonl(stage, ds).read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.max_frames > 0:
            rows = rows[: args.max_frames]
        print(f"\n=== [{args.label}] DATASET={ds} ({len(rows)} frames) ===", flush=True)
        t_ds = time.perf_counter()
        out_records: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []

        for idx, r in enumerate(rows):
            sid = r["sid"]
            try:
                img = ocr.load_image(adapter.resolve_ns_image(stage, r["file"]))
                H, W = img.shape[:2]
                if "height" in r and "width" in r:
                    assert (H, W) == (r["height"], r["width"]), (sid, H, W, r["height"], r["width"])
                sc = scope_for(r)
                measurements: dict[str, Any] = {}

                for mode_name, ar_in, lang_in, override_bars, lock_screens_lang in variants_for(r, ds):
                    handle.reset_frame_state()
                    gs = handle.screens.GameScreens(lazy_eng, langs=langs)
                    if mode_name == "auto":
                        ar, via = handle.game_aspect.AspectGuess(legend_det, lambda: list(gs.detectors.values())).vote(img)
                        v = ar if ar else W / H
                    else:
                        ar = v = adapter.recorded_aspect(ar_in, W, H)
                        via = "verified" if mode_name == "verified" else "recorded"

                    handle.layout.set_game_aspect(v)
                    bars = handle.game_aspect.find_bars(img, aspect=v) if override_bars is None else override_bars
                    used_bars = bars if isinstance(bars, tuple) else None
                    if used_bars is not None:
                        handle.layout.set_bars(used_bars)
                    if lock_screens_lang and lang_in in gs.detectors:
                        gs.use_choice(lang_in)

                    page = gs.detect(img)
                    use_lang = gs.lang if mode_name == "auto" else (lang_in if lang_in in gs.detectors else gs.lang)
                    h = handle.hud.Hud(lazy_eng, legends=legend_det, lang=use_lang)
                    spec, own = bool(h.spectating(img)), h.own_legend(img) is not None
                    knocked = bool(h.knocked(img)) if own else None

                    handle.reset_frame_state()
                    handle.layout.set_game_aspect(v)
                    handle.layout.set_bars(used_bars)
                    watcher = handle.make_in_match_watcher(h, name_cfg=name_cfg, weapons=weapon_det)
                    watcher.update(page, img, _FIXED_DT)
                    admitted = bool(watcher.tops)
                    handle.reset_frame_state()
                    handle.layout.set_game_aspect(v)
                    handle.layout.set_bars(used_bars)

                    popup = None
                    if hasattr(h, "knock"):
                        kx = h.knock(img)
                        if kx is not None:
                            popup = "assist_knock" if (hasattr(h, "knock_assist") and h.knock_assist(img, kx)) else "knock"

                    rec: dict[str, Any] = {
                        "aspect": v, "used_aspect": v, "aspect_vote": ar, "aspect_via": via, "via": via,
                        "bars": list(used_bars) if used_bars is not None else None,
                        "detected_page": page, "detected": page, "lang": use_lang, "used_lang": use_lang,
                        "route_lang": gs.lang, "locked": bool(gs.locked), "admitted": admitted,
                        "spectating": spec, "own_legend": own, "self_legend": own, "knocked": knocked,
                        "popup": popup, "rapid_calls": 0, "v2_hits": 0, "v2_fallbacks": 0,
                    }

                    if sc == "hud":
                        snip = h.top_snip(img)
                        if use_rt_wrapper:
                            hud_res, _ = adapter.run_hud_crnn_runtime(
                                handle, h, snip, lazy_eng, fusion=(handle.crnn_mode == "crnn_fusion"), collect_trace=True
                            )
                        else:
                            hud_res = _run_hud_live_observed(handle, h, snip, lazy_eng)
                        rec.update(hud_res)
                    elif sc == "xp":
                        rec.update(_run_xp_scope(handle, img, use_lang, lazy_eng))
                    elif sc == "eliminated":
                        c0 = lazy_eng.calls
                        rec["eliminated"] = handle.eliminated.read_eliminated(lazy_eng, img, ocr.load_config("eliminated.json", use_lang))
                        rec["rapid_calls"] = int(lazy_eng.calls - c0)
                    elif sc == "route":
                        c0 = lazy_eng.calls
                        ms = handle.match_start.read_match_start(lazy_eng, img, ocr.load_config("match_start.json", use_lang))
                        rec["match_start"] = rec["start"] = {k: ms.get(k) for k in ("mode", "map", "raw_mode", "raw_map")}
                        rec["pack"] = _pack_pack(handle.pack_vision.PackScreenDetector(lazy_eng).read(img))
                        rec["rapid_calls"] = int(lazy_eng.calls - c0)
                    elif sc == "pack":
                        c0 = lazy_eng.calls
                        rec["pack"] = _pack_pack(handle.pack_vision.PackScreenDetector(lazy_eng).read(img))
                        rec["rapid_calls"] = int(lazy_eng.calls - c0)
                    elif sc == "lobby":
                        c0 = lazy_eng.calls
                        z = handle.lobby.LobbyReader(lazy_eng, ocr.load_config("lobby.json", use_lang)).read(img)
                        rec["lobby"] = {k: z.get(k) for k in ("tier", "division", "progress", "score")}
                        rec["pack"] = _pack_pack(handle.pack_vision.PackScreenDetector(lazy_eng).read(img))
                        rec["rapid_calls"] = int(lazy_eng.calls - c0)

                    measurements[mode_name] = adapter.clean_json_obj(rec)

                out_records.append({"sid": sid, "sha256": r.get("sha256", ""), "scene": r["scene"], "scope": sc, "measurements": measurements})
            except Exception as exc:
                errors.append({"sid": sid, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc(limit=6)})
                print(f"ERROR on {sid}: {type(exc).__name__}: {exc}", flush=True)
                if len(errors) >= 5:
                    break

            if (idx + 1) % 60 == 0 or (idx + 1) == len(rows):
                print(f"  [{args.label}/{ds}] {idx + 1}/{len(rows)} ({time.perf_counter() - t_ds:.1f}s) errs={len(errors)}", flush=True)

        if errors:
            raise RuntimeError(f"Non-summary errors in {args.label}/{ds}: {errors}")
        out_path = out_dir / f"{ds}.jsonl"
        adapter.atomic_write_jsonl(out_path, out_records)
        print(f"WROTE {out_path} ({len(out_records)} rows in {time.perf_counter() - t_ds:.1f}s)", flush=True)

    print(f"NON-SUMMARY COMPLETE [{args.label}] in {time.perf_counter() - t_total:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
