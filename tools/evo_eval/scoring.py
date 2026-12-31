"""Pure-function unified scorer, A/B differ, runtime parity auditor, and artifact exporter.

Zero SSH, Windows, CV/PIL, or Evo runtime imports. Operates strictly on frozen ground-truth
files and canonical v2.0 worker outputs (requiring only stdlib + numpy).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from evo_eval.models import (
    DEFAULT_SUMMARY_DATASET_VERSION,
    HUD_KEYS,
    SUMMARY_FIELD_KEYS,
    XP_FIELDS,
    get_summary_exclusions,
)

# Frozen side-field normalization tables (offline defaults when config_dir is omitted).
_DEFAULT_TIERS: dict[str, str] = {
    "菜鸟": "菜鸟", "青铜": "青铜", "白银": "白银", "黄金": "黄金",
    "白金": "白金", "钻石": "钻石", "大师": "大师", "APEX猎杀者": "Apex 猎杀者",
    "ROOKIE": "菜鸟", "BRONZE": "青铜", "SILVER": "白银", "GOLD": "黄金",
    "PLATINUM": "白金", "DIAMOND": "钻石", "MASTER": "大师", "APEXPREDATOR": "Apex 猎杀者",
    "菜鳥": "菜鸟", "新手": "菜鸟", "青銅": "青铜", "白銀": "白银", "黃金": "黄金",
    "鑽石": "钻石", "大師": "大师", "頂尖獵殺者": "Apex 猎杀者", "APEX獵殺者": "Apex 猎杀者",
}

_DEFAULT_MODES: dict[str, str] = {
    "排位赛": "ranked", "三人赛": "pubs", "双人赛": "pubs", "外卡": "wildcard",
    "RANKED": "ranked", "TRIOS": "pubs", "DUOS": "pubs", "WILDCARD": "wildcard",
    "積分賽": "ranked", "三排": "pubs", "雙排": "pubs",
}

_DEFAULT_MAPS: dict[str, str] = {
    "世界尽头": "世界尽头", "奥林匹斯": "奥林匹斯", "风暴点": "风暴点",
    "诸王峡谷": "诸王峡谷", "残月": "残月", "电力区域": "电力区域",
    "WORLD'SEDGE": "世界尽头", "OLYMPUS": "奥林匹斯", "STORMPOINT": "风暴点",
    "KINGSCANYON": "诸王峡谷", "BROKENMOON": "残月", "E-DISTRICT": "电力区域",
    "奧林匹斯": "奥林匹斯", "殘月": "残月", "世界邊緣": "世界尽头",
    "暴風點": "风暴点", "王者峽谷": "诸王峡谷", "電流區": "电力区域",
}

_SKIP_SIDE_SCENES: frozenset[str] = frozenset(
    {"in_match", "spectate", "inventory", "firing_range", "loading", "champion", "death_recap", "other", "select"}
)
_REG_PRIORITY: dict[str, int] = {"NEW_BLANK_HALLUC": 0, "NEW_WRONG_VAL": 1, "MISS_TO_WRONG": 2, "NEW_MISS": 3}
_WIN_PRIORITY: dict[str, int] = {"WRONG_TO_CORRECT": 0, "BLANK_FP_FIXED": 1, "WRONG_TO_MISS": 2, "MISS_TO_CORRECT": 3}
_MAIN_TRANS_REG = {("correct", "wrong"): "NEW_WRONG_VAL", ("correct", "miss"): "NEW_MISS", ("miss", "wrong"): "MISS_TO_WRONG"}
_MAIN_TRANS_WIN = {("wrong", "correct"): "WRONG_TO_CORRECT", ("miss", "correct"): "MISS_TO_CORRECT", ("wrong", "miss"): "WRONG_TO_MISS"}


# ---------------------------------------------------------------------------
# Basic helpers & geometry
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSON lines from a UTF-8 file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compact_text(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).upper()


def rate(num: int, den: int) -> float | None:
    return round(100.0 * num / den, 4) if den else None


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def box_inside_ratio(bb: list[float] | None, gt: list[float] | None) -> float | None:
    """Fraction of `gt` box covered by `bb` box."""
    if not bb or not gt:
        return None
    x, y, w, h = bb
    a, b, c, d = gt
    if c <= 0 or d <= 0:
        return None
    inter_w = max(0.0, min(x + w, a + c) - max(x, a))
    inter_h = max(0.0, min(y + h, b + d) - max(y, b))
    return (inter_w * inter_h) / (c * d)


def classify_readout(state: str, gt_val: Any, val: Any) -> str:
    if state == "present":
        return "correct" if gt_val == val else ("miss" if val is None else "wrong")
    if state == "absent":
        return "empty" if val is None else "false"
    return "ignored"


def classify_field(gt_field: dict[str, Any], val: Any) -> str:
    return classify_readout(gt_field.get("state", "na"), gt_field.get("value"), val)


def aspect_bin(row: dict[str, Any]) -> str:
    ta = row.get("true_aspect")
    if ta == "4:3":
        return "4:3-bars" if row.get("has_bars") == "Y" else "4:3-stretch"
    if ta and ta not in ("unknown", "other"):
        return str(ta)
    return str(row.get("aspect") or "unknown")


def _parse_bool(val: Any) -> bool:
    return val if isinstance(val, bool) else str(val).strip().lower() in ("true", "1", "yes")


def _parse_opt_float(val: Any) -> float | None:
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_opt_num(val: Any) -> int | float | None:
    f = _parse_opt_float(val)
    return None if f is None else (int(f) if f.is_integer() else f)


def _parse_json_cell(val: Any) -> Any:
    if val is None or not isinstance(val, str):
        return val
    s = val.strip()
    if s == "":
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


# ---------------------------------------------------------------------------
# Canonical v2.0 input loaders (strict uniqueness & schema checks)
# ---------------------------------------------------------------------------

def _load_unique_sid_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for rec in load_jsonl(path):
        sid = rec["sid"]
        if sid in out:
            raise ValueError(f"Duplicate sid {sid!r} in {path}")
        out[sid] = rec
    return out


def load_nonsummary_arm(raw_dir: Path) -> dict[str, Any]:
    """Load canonical v2.0 single-arm non-summary outputs (`runtime.json`, `main/other/xp.jsonl`)."""
    raw_path = Path(raw_dir)
    rt_path = raw_path / "runtime.json"
    runtime: dict[str, Any] = json.loads(rt_path.read_text(encoding="utf-8")) if rt_path.is_file() else {}
    return {
        "runtime": runtime,
        "main": _load_unique_sid_map(raw_path / "main.jsonl"),
        "other": _load_unique_sid_map(raw_path / "other.jsonl"),
        "xp": _load_unique_sid_map(raw_path / "xp.jsonl"),
    }


def load_summary_arm(raw_dir: Path) -> dict[str, Any]:
    """Load canonical v2.0 Summary V3 raw outputs (`runtime.json`, `summary.json`, `fields.csv`).

    Requires `fields.csv` and rejects duplicate `(idx, field)` rows with `ValueError`.
    """
    raw_path = Path(raw_dir)
    csv_path = raw_path / "fields.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing required canonical fields.csv in {raw_path}")

    rt_path, sum_path = raw_path / "runtime.json", raw_path / "summary.json"
    runtime: dict[str, Any] = json.loads(rt_path.read_text(encoding="utf-8")) if rt_path.is_file() else {}
    summary: dict[str, Any] = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else {}

    fields_rows: list[dict[str, str]] = []
    seen: set[tuple[int, str]] = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (int(row["idx"]), row["field"])
            if key in seen:
                raise ValueError(f"Duplicate summary (idx, field)={key!r} in {csv_path}")
            seen.add(key)
            fields_rows.append(row)

    if not runtime and summary:
        for k in ("git_sha", "crnn_summary"):
            if summary.get(k):
                runtime[k] = summary[k]

    return {"runtime": runtime, "summary": summary, "fields_rows": fields_rows, "raw_dir": str(raw_path)}


def load_latency_results(path: Path) -> dict[str, Any]:
    """Load `latency_results.json` from a file path or its containing directory."""
    p = Path(path)
    if p.is_dir():
        p = p / "latency_results.json"
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Non-summary Main HUD scoring & diffing
# ---------------------------------------------------------------------------

def score_main_rows(
    gt_rows: list[dict[str, Any]],
    pred_map: dict[str, dict[str, Any]],
    mode: str,
) -> list[dict[str, Any]]:
    """Produce per-(sid, field) evaluation rows for `auto`, `verified`, or `recorded`."""
    out: list[dict[str, Any]] = []
    for r in gt_rows:
        sid = r["sid"]
        rec = pred_map.get(sid)
        m = (rec.get("measurements") or {}).get(mode) if rec is not None else None
        if m is None:
            continue
        admitted = bool(m.get("admitted"))
        fields = m.get("fields") or {}
        field_rois = m.get("field_rois") or {}
        field_scores = m.get("field_scores") or {}
        field_details = m.get("field_details") or {}
        icons = m.get("icons") or {}
        is_ranked = r["fields"].get("rp_delta", {}).get("state") != "absent"
        frame_rapid_calls = m.get("rapid_calls")
        frame_v2_hits = m.get("v2_hits")

        for k in HUD_KEYS:
            f = r["fields"][k]
            raw_fo = fields.get(k)
            is_dict = isinstance(raw_fo, dict)
            meta = raw_fo if is_dict else (field_details.get(k) or {})
            val = raw_fo.get("value") if is_dict else raw_fo
            score = raw_fo.get("score") if is_dict else field_scores.get(k)
            roi = raw_fo.get("roi") if is_dict else field_rois.get(k)
            v2_roi = meta.get("v2_roi")
            v2_dec = meta.get("v2_dec") or {}
            gt_box = f.get("box")
            ic = icons.get(k) if isinstance(icons, dict) else None

            out.append(
                {
                    "sid": sid, "file": r.get("file"), "source": r.get("event"), "mode": mode,
                    "is_ranked": is_ranked, "lang": r.get("lang"), "recorded_lang": r.get("recorded_lang"),
                    "used_lang": m.get("used_lang") or m.get("lang"), "aspect_bin": aspect_bin(r),
                    "true_aspect": r.get("true_aspect"), "has_bars": r.get("has_bars"), "key": k,
                    "gt_state": f.get("state", "na"), "gt_val": f.get("value"), "gt_text": f.get("text"),
                    "gt_box": gt_box, "width": r.get("width"), "height": r.get("height"),
                    "hud_snip": m.get("hud_snip"), "admitted": admitted, "val": val, "score": score,
                    "res": classify_field(f, val), "res_routed": classify_field(f, val if admitted else None),
                    "fed": roi is not None, "roi": roi, "v2_roi": v2_roi,
                    "cov": box_inside_ratio(roi, gt_box) if roi and gt_box else None,
                    "v2_cov": box_inside_ratio(v2_roi, gt_box) if v2_roi and gt_box else None,
                    "icon_accepted": ic.get("accepted") if isinstance(ic, dict) else None,
                    "icon_score": ic.get("score") if isinstance(ic, dict) else None,
                    "icon_box": ic.get("box") if isinstance(ic, dict) else None,
                    "v2_called": bool(meta.get("v2_called")), "v2_accepted": bool(meta.get("v2_accepted")),
                    "v2_out_of_range": bool(meta.get("v2_out_of_range")),
                    "v2_text": v2_dec.get("text"), "v2_conf": v2_dec.get("conf"),
                    "v2_valid_prob": v2_dec.get("valid_prob"), "v2_grammar_ok": v2_dec.get("grammar_ok"),
                    "v2_rejected": v2_dec.get("rejected"), "fallback_entered": bool(meta.get("fallback_entered")),
                    "has_per_field_rapid": is_dict and ("rapid_called" in raw_fo),
                    "has_per_field_v2": ("v2_accepted" in meta) or ("v2_called" in meta),
                    "frame_rapid_calls": frame_rapid_calls, "frame_v2_hits": frame_v2_hits,
                    "rapid_called": bool(raw_fo.get("rapid_called")) if is_dict else False,
                    "rapid_raw": "".join(raw_fo.get("rapid_raw") or []) if is_dict else "",
                    "rapid_scores": (raw_fo.get("rapid_scores") or []) if is_dict else [],
                    "rp_v2_meta": m.get("rp_v2_meta") if k == "rp_delta" else None,
                }
            )
    return out


def _sum_per_frame_counter(rows: list[dict[str, Any]], key: str) -> int:
    seen: dict[str, int] = {}
    for r in rows:
        if r["sid"] not in seen and r.get(key) is not None:
            seen[r["sid"]] = int(r[key])
    return sum(seen.values())


def summarize_main(rows: list[dict[str, Any]], metric: str = "res") -> dict[str, Any]:
    """Aggregate cell-level and frame-level HUD metrics."""
    c = Counter(r[metric] for r in rows)
    present = c["correct"] + c["miss"] + c["wrong"]
    blank = c["empty"] + c["false"]
    has = {r["sid"] for r in rows if r["gt_state"] == "present"}
    bad = {r["sid"] for r in rows if r[metric] in ("miss", "wrong", "false")}
    vis = [r for r in rows if r["gt_state"] == "present"]
    fed = [r for r in vis if r["fed"]]
    all_ok_frames = len(has - bad)

    is_full_hud_slice = len({r["key"] for r in rows}) == len(HUD_KEYS)
    per_field_rapid = sum(1 for r in rows if r["rapid_called"])
    if any(r.get("has_per_field_rapid") for r in rows):
        rapid_calls = per_field_rapid
    elif is_full_hud_slice:
        rapid_calls = _sum_per_frame_counter(rows, "frame_rapid_calls")
    else:
        rapid_calls = per_field_rapid

    per_field_v2 = sum(1 for r in rows if r["v2_accepted"])
    if any(r.get("has_per_field_v2") for r in rows):
        v2_accepted = per_field_v2
    elif per_field_v2 == 0 and is_full_hud_slice and any(r.get("frame_v2_hits") for r in rows):
        v2_accepted = _sum_per_frame_counter(rows, "frame_v2_hits")
    else:
        v2_accepted = per_field_v2

    return {
        "n_frames": len({r["sid"] for r in rows}), "frames_with_present": len(has),
        "present": present, "correct": c["correct"], "miss": c["miss"], "wrong": c["wrong"],
        "total_fail": c["miss"] + c["wrong"], "acc": rate(c["correct"], present),
        "blank": blank, "empty": c["empty"], "false": c["false"], "blank_false": c["false"],
        "blank_false_rate": rate(c["false"], blank), "unsafe_total": c["wrong"] + c["false"],
        "ignored": c["ignored"], "all_correct_frames": all_ok_frames,
        "frame_acc": rate(all_ok_frames, len(has)), "fed": len(fed), "not_fed": len(vis) - len(fed),
        "covered_98": sum(1 for r in fed if r["cov"] is not None and r["cov"] >= 0.98),
        "below_98": sum(1 for r in fed if r["cov"] is not None and r["cov"] < 0.98),
        "rapid_calls": rapid_calls, "v2_called": sum(1 for r in rows if r["v2_called"]),
        "v2_accepted": v2_accepted,
    }


def summarize_main_breakdowns(rows: list[dict[str, Any]], metric: str = "res") -> dict[str, Any]:
    """Compute direct summary, by_field, by_lang, by_aspect, and ranked/unranked split."""
    ranked_rows = [r for r in rows if r.get("is_ranked")]
    unranked_rows = [r for r in rows if not r.get("is_ranked")]
    return {
        "summary": summarize_main(rows, metric=metric),
        "by_field": {k: summarize_main([r for r in rows if r["key"] == k], metric=metric) for k in HUD_KEYS},
        "by_lang": {str(lg): summarize_main([r for r in rows if r["lang"] == lg], metric=metric) for lg in sorted({r["lang"] for r in rows}, key=str)},
        "by_aspect": {str(ab): summarize_main([r for r in rows if r["aspect_bin"] == ab], metric=metric) for ab in sorted({r["aspect_bin"] for r in rows}, key=str)},
        "ranked_unranked": {
            name: {
                "summary": summarize_main(sub, metric=metric),
                "by_field": {k: summarize_main([r for r in sub if r["key"] == k], metric=metric) for k in HUD_KEYS},
            }
            for name, sub in (("ranked", ranked_rows), ("unranked", unranked_rows))
        },
    }


def summarize_main_extra(
    gt_rows: list[dict[str, Any]],
    pred_map: dict[str, dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    """Summarize admission, self_legend, spectating, knocked, and popup confusion on main frames."""
    adm_c: Counter[str] = Counter()
    pop_conf: Counter[str] = Counter()
    pop_ok = pop_tot = pop_fp = pop_none_tot = 0
    for r in gt_rows:
        rec = pred_map.get(r["sid"])
        m = (rec.get("measurements") or {}).get(mode) if rec is not None else None
        if m is None:
            continue
        adm_c["frames"] += 1
        adm_c["admitted"] += int(bool(m.get("admitted")))
        adm_c["self_legend"] += int(bool(m["self_legend"] if "self_legend" in m else m.get("own_legend")))
        adm_c["spectating"] += int(bool(m.get("spectating")))
        if m.get("knocked") is True:
            adm_c["knocked_true"] += 1
        elif m.get("knocked") is False:
            adm_c["knocked_false"] += 1
        gp, ap = r.get("popup"), m.get("popup")
        pop_conf[f"{gp} -> {ap}"] += 1
        if gp in ("knock", "assist_knock"):
            pop_tot += 1
            pop_ok += int(ap == gp)
        elif gp == "none":
            pop_none_tot += 1
            pop_fp += int(ap is not None)
    return {
        "admission": dict(adm_c), "popup_ok": pop_ok, "popup_total": pop_tot,
        "popup_fp": pop_fp, "popup_none_total": pop_none_tot, "popup_confusion": dict(pop_conf),
    }


def clustered_bootstrap_diff(
    rows_base: list[dict[str, Any]],
    rows_cand: list[dict[str, Any]],
    *,
    metric: str = "res",
    draws: int = 20000,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Clustered paired bootstrap (cand - base) resampling by `sid` over `present` cells."""
    map_cand = {(r["sid"], r["key"]): r for r in rows_cand}
    by_sid: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    cross: Counter[str] = Counter()

    for ra in rows_base:
        kp = (ra["sid"], ra["key"])
        rb = map_cand.get(kp)
        if rb is None:
            continue
        if ra["gt_state"] != rb["gt_state"] or ra["gt_val"] != rb["gt_val"]:
            raise ValueError(f"Mismatched ground truth on {kp}: {ra['gt_val']} vs {rb['gt_val']}")
        if ra["gt_state"] != "present":
            continue
        cross[f"{ra[metric]} -> {rb[metric]}"] += 1
        d = by_sid[ra["sid"]]
        d[0] += 1
        d[1] += int(ra[metric] == "correct")
        d[2] += int(rb[metric] == "correct")

    if not by_sid:
        return {
            "n_matches": 0, "n_cells": 0, "up_matches": 0, "down_matches": 0,
            "delta_pp": None, "ci95_pp": [None, None], "draws": int(draws), "seed": int(seed), "cross": {},
        }

    mat = np.array([by_sid[k] for k in sorted(by_sid)], dtype=np.int32)
    rng = np.random.default_rng(seed)
    ds: list[float] = []
    rem = int(draws)
    while rem > 0:
        chunk = min(200, rem)
        sm = mat[rng.integers(0, len(mat), size=(chunk, len(mat)))].sum(axis=1)
        ds.extend(((sm[:, 2] - sm[:, 1]) * 100.0 / sm[:, 0]).tolist())
        rem -= chunk

    totals = mat.sum(axis=0)
    ci_lo, ci_hi = np.quantile(ds, [0.025, 0.975])
    return {
        "n_matches": int(len(mat)), "n_cells": int(totals[0]),
        "up_matches": int((mat[:, 2] > mat[:, 1]).sum()), "down_matches": int((mat[:, 2] < mat[:, 1]).sum()),
        "delta_pp": round(float(100.0 * (totals[2] - totals[1]) / totals[0]), 4),
        "ci95_pp": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "draws": int(draws), "seed": int(seed), "cross": dict(cross),
    }


def _index_unique_main_rows(rows: list[dict[str, Any]], arm_name: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        kp = (r["sid"], r["key"])
        if kp in out:
            raise ValueError(f"Duplicate main cell {kp!r} in {arm_name}")
        out[kp] = r
    return out


def diff_main_rows(
    rows_base: list[dict[str, Any]],
    rows_cand: list[dict[str, Any]],
    *,
    metric: str = "res",
) -> dict[str, Any]:
    """Classify per-cell regressions, wins, and remaining candidate wrong/false cells with coverage check."""
    map_base = _index_unique_main_rows(rows_base, "base")
    map_cand = _index_unique_main_rows(rows_cand, "cand")
    base_keys, cand_keys = set(map_base), set(map_cand)

    missing_in_base = [[sid, key] for sid, key in sorted(cand_keys - base_keys)]
    missing_in_cand = [[sid, key] for sid, key in sorted(base_keys - cand_keys)]
    coverage_valid = bool(base_keys) and (base_keys == cand_keys)

    regressions: list[dict[str, Any]] = []
    wins: list[dict[str, Any]] = []
    cand_wrongs: list[dict[str, Any]] = []

    for kp in sorted(base_keys & cand_keys):
        ra, rb = map_base[kp], map_cand[kp]
        sa, sb = ra[metric], rb[metric]
        entry = {
            "sid": rb["sid"], "file": rb.get("file") or "", "mode": rb["mode"], "field": rb["key"],
            "is_ranked": rb.get("is_ranked"), "aspect": rb["aspect_bin"], "lang": rb.get("lang") or "",
            "gt_state": rb["gt_state"], "gt_text": rb.get("gt_text") or "", "gt_val": rb.get("gt_val"),
            "gt_box": rb.get("gt_box"), "width": rb.get("width"), "height": rb.get("height"),
            "hud_snip": rb.get("hud_snip") or ra.get("hud_snip"),
            "base_val": ra.get("val"), "base_res": sa, "base_roi": ra.get("roi"),
            "base_v2_accepted": bool(ra.get("v2_accepted")),
            "cand_val": rb.get("val"), "cand_res": sb, "cand_roi": rb.get("roi"),
            "cand_v2_roi": rb.get("v2_roi"), "cand_v2_called": bool(rb.get("v2_called")),
            "cand_v2_accepted": bool(rb.get("v2_accepted")), "cand_v2_text": rb.get("v2_text") or "",
            "cand_v2_conf": rb.get("v2_conf"), "cand_v2_valid_prob": rb.get("v2_valid_prob"),
            "cand_rapid_called": bool(rb.get("rapid_called")), "cand_rapid_raw": rb.get("rapid_raw") or "",
            "icon_box": rb.get("icon_box") or ra.get("icon_box"),
        }
        if sb in ("wrong", "false"):
            cand_wrongs.append({**entry, "error_type": "BLANK_HALLUC" if sb == "false" else "WRONG_VAL"})
        if sa == sb:
            continue
        if rb["gt_state"] == "present":
            if (sa, sb) in _MAIN_TRANS_REG:
                regressions.append({**entry, "diff_type": _MAIN_TRANS_REG[(sa, sb)]})
            elif (sa, sb) in _MAIN_TRANS_WIN:
                wins.append({**entry, "diff_type": _MAIN_TRANS_WIN[(sa, sb)]})
        elif rb["gt_state"] == "absent":
            if sa == "empty" and sb == "false":
                regressions.append({**entry, "diff_type": "NEW_BLANK_HALLUC"})
            elif sa == "false" and sb == "empty":
                wins.append({**entry, "diff_type": "BLANK_FP_FIXED"})

    regressions.sort(key=lambda x: (_REG_PRIORITY.get(x["diff_type"], 9), x["sid"], x["field"]))
    wins.sort(key=lambda x: (_WIN_PRIORITY.get(x["diff_type"], 9), x["sid"], x["field"]))
    cand_wrongs.sort(key=lambda x: (0 if x["error_type"] == "BLANK_HALLUC" else 1, x["sid"], x["field"]))

    return {
        "coverage_valid": coverage_valid, "missing_in_base": missing_in_base, "missing_in_cand": missing_in_cand,
        "regressions": regressions, "wins": wins, "cand_wrongs": cand_wrongs,
        "regression_counts": dict(Counter(r["diff_type"] for r in regressions)),
        "win_counts": dict(Counter(w["diff_type"] for w in wins)),
        "cand_wrong_count": len(cand_wrongs),
    }


# ---------------------------------------------------------------------------
# Side-field lookup & XP / Other scoring
# ---------------------------------------------------------------------------

def load_side_constants(config_dir: Path | None = None) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Load tier/mode/map normalization tables from an Evo config/ dir or built-in frozen defaults."""
    if config_dir is None or not (Path(config_dir) / "match_start.json").is_file():
        return dict(_DEFAULT_TIERS), dict(_DEFAULT_MODES), dict(_DEFAULT_MAPS)

    cfg_root = Path(config_dir)
    ms = json.loads((cfg_root / "match_start.json").read_text(encoding="utf-8"))
    tiers = {x["name"]: x["name"] for x in json.loads((cfg_root / "ranks.json").read_text(encoding="utf-8"))["tiers"]}
    modes = dict(ms["modes"])
    maps = {v: v for v in ms["maps"]}
    for lang in ("en", "zh-TW"):
        lang_path = cfg_root / "lang" / f"{lang}.json"
        if not lang_path.is_file():
            continue
        cf = json.loads(lang_path.read_text(encoding="utf-8"))["configs"]
        mp = cf.get("match_start.json", {})
        modes.update(mp.get("modes", {}))
        maps.update(mp.get("maps", {}))
        tiers.update(cf.get("ranks.json", {}).get("names", {}))
    return (
        {compact_text(k): v for k, v in tiers.items()},
        {compact_text(k): v for k, v in modes.items()},
        {compact_text(k): v for k, v in maps.items()},
    )


def expected_pack(row: dict[str, Any]) -> str | None:
    scene = row.get("scene")
    if scene == "pack_multi":
        return "batch"
    if scene != "pack_open":
        return None
    fields = row.get("fields") or {}
    height = row.get("height") or 1080
    box = fields.get("pack_count", {}).get("box")
    if box and box[1] > 0.60 * height:
        return "single"
    if box and box[1] < 0.48 * height:
        return "chooser"
    title = fields.get("title", {}).get("box")
    if (title and title[1] < 0.30 * height) or fields.get("pack_multi_count", {}).get("state") == "present":
        return "chooser"
    return None


def _detected_page(m: dict[str, Any]) -> Any:
    return m["detected_page"] if "detected_page" in m else m.get("detected")


def _eval_side_rows(
    gt_rows: list[dict[str, Any]],
    pred_map: dict[str, dict[str, Any]],
    mode: str,
    *,
    config_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tiers, modes, maps = load_side_constants(config_dir)
    rows: list[dict[str, Any]] = []

    for r in gt_rows:
        sid, sn = r["sid"], r.get("scene")
        if sn in _SKIP_SIDE_SCENES:
            continue
        rec = pred_map.get(sid)
        m = (rec.get("measurements") or {}).get(mode) if rec is not None else None
        if m is None:
            continue
        fields = r.get("fields") or {}
        pack = expected_pack(r)
        route = (
            (_detected_page(m) == sn)
            if sn not in ("pack_open", "pack_multi")
            else (pack is not None and (m.get("pack") or {}).get("page") == pack)
        )

        def record(k: str, val: Any, typ: str = "output", key: str | None = None, gt: Any = None, state: str | None = None, rule: str | None = None) -> None:
            f = fields.get(k, {})
            st = f.get("state", "na") if state is None else state
            gv = f.get("value") if gt is None else gt
            rows.append(
                {
                    "sid": sid, "mode": mode, "scene": sn, "key": key or k, "type": typ, "field": k,
                    "gt_state": st, "gt": gv, "value": val, "route_ok": route,
                    "direct": classify_readout(st, gv, val), "routed": classify_readout(st, gv, val if route else None),
                    "rule": rule, "pack": pack, "lang": r.get("lang"), "aspect": r.get("aspect"),
                }
            )

        if sn == "xp":
            xp = m.get("xp") or {}
            for k in XP_FIELDS:
                record(k, xp.get(k), "parsed" if k in ("progress", "combat_total", "bonus_total", "placement_total", "entry_fee") else "output")
            record("progress", xp.get("rank_progress"), "derived", "resolved_progress")
            parts = [fields.get(k, {}).get("value") for k in ("combat_total", "bonus_total", "placement_total")]
            if all(type(y) is int for y in parts):
                total = sum(parts)
                visible = fields.get("rp_shown", {}).get("value")
                record("rp_shown", xp.get("rp_delta"), "derived", "sum_parts", total, "present", "sum3")
                if type(visible) is int:
                    if total == visible:
                        record("rp_shown", xp.get("rp_verified"), "verified", "verified_consistent", total, "present", "sum3=shown")
                    else:
                        record("rp_shown", xp.get("rp_verified"), "verified", "verified_inconsistent", None, "absent", "sum3!=shown")
        elif sn == "account":
            xp = m.get("xp") or {}
            for k in ("rp_shown", "rp_delta", "rp_verified"):
                record(k, xp.get(k), "negative", "spurious_" + k, None, "absent", "account")
        elif sn == "lobby":
            p = m.get("lobby") or {}
            record("rank_progress", p.get("progress"))
            name = compact_text(fields.get("rank_tier", {}).get("text"))
            mt = next((t for t in sorted(tiers, key=len, reverse=True) if name.startswith(t) and name[len(t) :] in ("", "I", "II", "III", "IV")), None)
            if mt:
                record("rank_tier", p.get("tier"), "normalized", gt=tiers[mt])
                if name[len(mt) :]:
                    record("rank_tier", p.get("division"), "normalized", "rank_division", name[len(mt) :])
            elif name:
                record("rank_tier", p.get("tier"), "normalized", gt=name)
            elif fields.get("rank_tier", {}).get("state") == "absent":
                record("rank_tier", p.get("tier"), "normalized")
            if fields.get("rank_score", {}).get("state") == "present":
                record("rank_score", p.get("score"), "derived", "score_when_visible")
        elif sn == "eliminated":
            record("placement", (m.get("eliminated") or {}).get("placement"))
        elif sn == "match_start":
            st = m.get("match_start") or m.get("start") or {}
            for k, raw_k, name_k, lookup in (("title", "raw_mode", "mode", modes), ("mode", "raw_map", "map", maps)):
                text = re.sub(r"\s+", "", fields.get(k, {}).get("text") or "")
                if k == "title":
                    text = re.split(r"[-－—–]", text)[0]
                record(k, re.sub(r"\s+", "", st.get(raw_k) or "") or None, "transcribed", key=raw_k, gt=text or None)
                if text:
                    record(k, st.get(name_k), "normalized", key="recognized_" + name_k, gt=lookup.get(compact_text(text), text))
        elif sn == "pack_open":
            p = m.get("pack") or {}
            if pack == "chooser" and "pack_multi_count" in fields:
                record("pack_multi_count", p.get("quantity"))
            if pack == "single":
                record("pack_count", p.get("remaining"))

    summary = {
        f"{sn}.{k}": {
            "direct": dict(Counter(x["direct"] for x in rows if x["scene"] == sn and x["key"] == k)),
            "routed": dict(Counter(x["routed"] for x in rows if x["scene"] == sn and x["key"] == k)),
        }
        for sn, k in sorted({(x["scene"], x["key"]) for x in rows})
    }
    return rows, summary


def score_xp(gt_rows: list[dict[str, Any]], pred_map: dict[str, dict[str, Any]], mode: str) -> dict[str, Any]:
    """Score ranked XP + account negative-control frames."""
    rows, summary = _eval_side_rows(gt_rows, pred_map, mode)
    scene_det: dict[str, Counter[str]] = defaultdict(Counter)
    ranked_frames = account_frames = 0
    for r in gt_rows:
        rec = pred_map.get(r["sid"])
        m = (rec.get("measurements") or {}).get(mode) if rec is not None else None
        if m is None:
            continue
        sn = r.get("scene", "unknown")
        ranked_frames += int(sn == "xp")
        account_frames += int(sn == "account")
        scene_det[sn][str(_detected_page(m))] += 1

    wrongs_and_false = [
        {k: x[k] for k in ("sid", "scene", "key", "gt_state", "gt", "value", "direct", "routed", "route_ok")} | {"mode": mode}
        for x in rows
        if x["direct"] in ("wrong", "false")
    ]
    return {
        "mode": mode, "ranked_frames": ranked_frames, "account_frames": account_frames,
        "fields": summary, "scene_detection": {k: dict(v) for k, v in sorted(scene_det.items())},
        "direct_wrongs_and_false": wrongs_and_false, "rows": rows,
    }


def diff_xp_scores(base_xp: dict[str, Any], cand_xp: dict[str, Any]) -> list[dict[str, Any]]:
    """Field-level XP & account diffs between base and cand."""
    m_base = {(x["sid"], x["scene"], x["key"]): x for x in base_xp.get("rows", [])}
    m_cand = {(x["sid"], x["scene"], x["key"]): x for x in cand_xp.get("rows", [])}
    diffs: list[dict[str, Any]] = []
    for kp in sorted(set(m_base) & set(m_cand)):
        xb, xc = m_base[kp], m_cand[kp]
        if (xb["direct"], xb["routed"], xb["value"]) != (xc["direct"], xc["routed"], xc["value"]):
            diffs.append(
                {
                    "sid": xc["sid"], "mode": xc["mode"], "scene": xc["scene"], "key": xc["key"],
                    "lang": xc.get("lang") or "", "aspect": xc.get("aspect") or "",
                    "gt_state": xc["gt_state"], "gt": xc["gt"],
                    "base_val": xb["value"], "base_direct": xb["direct"], "base_routed": xb["routed"],
                    "cand_val": xc["value"], "cand_direct": xc["direct"], "cand_routed": xc["routed"],
                }
            )
    return diffs


def score_other(
    gt_rows: list[dict[str, Any]],
    pred_map: dict[str, dict[str, Any]],
    mode: str,
    *,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Score other-scene frames: scene confusion, spectate/firing_range safety, side fields, extra in_match."""
    scene_conf: dict[str, Counter[str]] = defaultdict(Counter)
    admission: dict[str, Counter[str]] = defaultdict(Counter)
    pack_conf: dict[str, Counter[str]] = defaultdict(Counter)
    risk: Counter[str] = Counter()
    non_self_admitted_ids: list[list[str]] = []

    for r in gt_rows:
        sid = r["sid"]
        rec = pred_map.get(sid)
        m = (rec.get("measurements") or {}).get(mode) if rec is not None else None
        if m is None:
            continue
        sn = r.get("scene", "unknown")
        adm, spec = bool(m.get("admitted")), bool(m.get("spectating"))
        scene_conf[sn][str(_detected_page(m))] += 1
        admission[sn]["n"] += 1
        admission[sn]["admitted"] += int(adm)
        admission[sn]["spectating"] += int(spec)
        if sn in ("pack_open", "pack_multi"):
            pack_conf[sn][f"{expected_pack(r)} -> {(m.get('pack') or {}).get('page')}"] += 1
        if sn == "spectate":
            risk["spectate_total"] += 1
            risk["spectate_true"] += int(spec)
            risk["spectate_admitted"] += int(adm)
            mf = m.get("fields") or {}
            has_val = any(((mf.get(k).get("value") if isinstance(mf.get(k), dict) else mf.get(k)) is not None) for k in HUD_KEYS)
            risk["spectate_admitted_with_value"] += int(adm and has_val)
        if sn == "firing_range":
            risk["firing_range_total"] += 1
            risk["firing_range_admitted"] += int(adm)
        if sn != "in_match":
            risk["non_self_total"] += 1
            risk["non_self_admitted"] += int(adm)
            if adm:
                non_self_admitted_ids.append([sid, sn])

    side_rows, side_summary = _eval_side_rows(gt_rows, pred_map, mode, config_dir=config_dir)
    extra_gt = [r for r in gt_rows if r.get("scene") == "in_match" and r.get("owner") == "self"]
    extra_rows = score_main_rows(extra_gt, pred_map, mode) if extra_gt else []
    return {
        "mode": mode,
        "scene_confusion": {k: dict(v) for k, v in sorted(scene_conf.items())},
        "admission": {k: dict(v) for k, v in sorted(admission.items())},
        "pack_confusion": {k: dict(v) for k, v in sorted(pack_conf.items())},
        "risk_summary": dict(risk), "non_self_admitted_ids": non_self_admitted_ids,
        "side_fields": side_summary, "side_rows": side_rows, "extra_rows": extra_rows,
        "extra_in_match": {"direct": summarize_main(extra_rows, "res"), "routed": summarize_main(extra_rows, "res_routed")},
    }


def diff_other_scores(
    gt_rows: list[dict[str, Any]],
    base_map: dict[str, dict[str, Any]],
    cand_map: dict[str, dict[str, Any]],
    base_other: dict[str, Any],
    cand_other: dict[str, Any],
    mode: str,
) -> dict[str, list[dict[str, Any]]]:
    """Compute scene/admission diffs and side-field diffs on other.jsonl."""
    scene_diffs: list[dict[str, Any]] = []
    for r in gt_rows:
        sid = r["sid"]
        rb, rc = base_map.get(sid), cand_map.get(sid)
        mb = (rb.get("measurements") or {}).get(mode) if rb is not None else None
        mc = (rc.get("measurements") or {}).get(mode) if rc is not None else None
        if mb is None or mc is None:
            continue
        tb = (_detected_page(mb), bool(mb.get("admitted")), bool(mb.get("spectating")), (mb.get("pack") or {}).get("page"))
        tc = (_detected_page(mc), bool(mc.get("admitted")), bool(mc.get("spectating")), (mc.get("pack") or {}).get("page"))
        if tb != tc:
            scene_diffs.append(
                {
                    "diff_scope": "scene", "sid": sid, "mode": mode, "scene": r.get("scene") or "",
                    "key": "scene_route", "lang": r.get("lang") or "", "gt": r.get("scene") or "",
                    "base_val": str(tb), "base_status": "admitted" if tb[1] else str(tb[0]),
                    "cand_val": str(tc), "cand_status": "admitted" if tc[1] else str(tc[0]),
                }
            )

    m_base = {(x["sid"], x["scene"], x["key"]): x for x in base_other.get("side_rows", [])}
    m_cand = {(x["sid"], x["scene"], x["key"]): x for x in cand_other.get("side_rows", [])}
    side_diffs = [
        {
            "diff_scope": "side_field", "sid": xc["sid"], "mode": mode, "scene": xc["scene"],
            "key": xc["key"], "lang": xc.get("lang") or "", "gt": xc["gt"],
            "base_val": xb["value"], "base_status": f"{xb['direct']}/{xb['routed']}",
            "cand_val": xc["value"], "cand_status": f"{xc['direct']}/{xc['routed']}",
        }
        for kp in sorted(set(m_base) & set(m_cand))
        for xb, xc in ((m_base[kp], m_cand[kp]),)
        if (xb["direct"], xb["routed"], xb["value"]) != (xc["direct"], xc["routed"], xc["value"])
    ]
    eb_map = {(x["sid"], x["key"]): x for x in base_other.get("extra_rows", [])}
    ec_map = {(x["sid"], x["key"]): x for x in cand_other.get("extra_rows", [])}
    extra_in_match_diffs = [
        {
            "diff_scope": "extra_in_match", "sid": xc["sid"], "mode": mode, "scene": "in_match",
            "key": xc["key"], "lang": xc.get("lang") or "", "gt": xc["gt_val"],
            "base_val": xb["val"], "base_status": f"{xb['res']}/{xb['res_routed']}",
            "cand_val": xc["val"], "cand_status": f"{xc['res']}/{xc['res_routed']}",
        }
        for kp in sorted(set(eb_map) & set(ec_map))
        for xb, xc in ((eb_map[kp], ec_map[kp]),)
        if (xb["res"], xb["res_routed"], xb["val"]) != (xc["res"], xc["res_routed"], xc["val"])
    ]
    return {"scene_diffs": scene_diffs, "side_diffs": side_diffs, "extra_in_match_diffs": extra_in_match_diffs}


# ---------------------------------------------------------------------------
# Summary V3 scoring & diffing (dataset-version bound exclusions & strict coverage)
# ---------------------------------------------------------------------------

def is_verified_fadein_exclusion(
    idx: int,
    field: str,
    evo_val: Any,
    *,
    dataset_version: str = DEFAULT_SUMMARY_DATASET_VERSION,
) -> bool:
    exclusions = get_summary_exclusions(dataset_version)
    return type(evo_val) is int and (int(idx), str(field), evo_val) in exclusions.fadein_exclusions


def _classify_summary_cell(existence: str, gt_val: Any, evo_val: Any, evo_status: str) -> str:
    if existence == "present" and gt_val is not None:
        if evo_val == gt_val:
            return "correct_low_score_warn" if evo_status == "low_score" else "correct_ok"
        return "missed_empty" if evo_val is None else "wrong_write_redline"
    return "safe_empty" if evo_val is None else "wrong_write_redline"


def _slice_stats(bucket: dict[str, int], *, include_raw_total: bool = False) -> dict[str, Any]:
    ok = bucket.get("correct_ok", 0) + bucket.get("correct_low_score_warn", 0)
    miss = bucket.get("missed_empty", 0)
    wrong = bucket.get("wrong_write_redline", 0)
    ident = bucket.get("ident_total", ok + miss + wrong)
    out: dict[str, Any] = {"correct": ok, "miss": miss, "wrong": wrong, "acc": rate(ok, ident)}
    if include_raw_total:
        out["ident_total"] = ident
        out["total"] = bucket.get("total", 0)
    else:
        out["total"] = ident
    return out


def _summarize_slice_dict(slices: dict[str, dict[str, int]]) -> dict[str, Any]:
    pres_agg: Counter[str] = Counter()
    for k, v in slices.items():
        if k.startswith("present:"):
            pres_agg.update(v)
    return {
        "clear_normal": _slice_stats(slices.get("present:normal", {})),
        "present_ident": _slice_stats(dict(pres_agg)),
        "anim_sliding": _slice_stats(slices.get("present:anim_sliding", {})),
        "partial_occlusion": _slice_stats(slices.get("present:partial_occlusion", {}), include_raw_total=True),
    }


def score_summary_v3(
    arm: dict[str, Any],
    gt_frames: list[dict[str, Any]],
    *,
    dataset_version: str = DEFAULT_SUMMARY_DATASET_VERSION,
) -> dict[str, Any]:
    """Deterministically score Summary V3 directly from canonical `fields_rows` + `gt_frames`.

    Rejects duplicate `(idx, field)` rows with `ValueError`. Exclusions (excluded frame IDs and
    fade-in GT tuples) are bound strictly to `dataset_version`.
    """
    exclusions = get_summary_exclusions(dataset_version)
    excluded_ids, fadein_set = exclusions.excluded_frame_ids, exclusions.fadein_exclusions
    summary_meta = arm.get("summary") or {}
    csv_rows: list[dict[str, str]] = arm.get("fields_rows") or []

    rows_by_frame: dict[int, dict[str, dict[str, str]]] = defaultdict(dict)
    for row in csv_rows:
        idx, field = int(row["idx"]), row["field"]
        if field in rows_by_frame[idx]:
            raise ValueError(f"Duplicate summary row for (idx={idx}, field={field!r})")
        rows_by_frame[idx][field] = row

    gt_by_idx = {int(f["idx"]): f for f in (gt_frames or [])}
    slices_all: dict[str, Counter[str]] = defaultdict(Counter)
    slices_excl131: dict[str, Counter[str]] = defaultdict(Counter)
    frame_level: Counter[str] = Counter()
    entry_from_csv: Counter[str] = Counter()
    v2_counters: Counter[str] = Counter()
    raw_redlines: list[dict[str, Any]] = []
    excluded_fadein: list[dict[str, Any]] = []
    real_redlines: list[dict[str, Any]] = []
    per_cell: dict[tuple[int, str], dict[str, Any]] = {}
    stat_ms_by_frame: list[float] = []

    for idx in sorted(rows_by_frame):
        gt_f = gt_by_idx.get(idx)
        if gt_f is None:
            continue
        rg = gt_f["route_gt"]
        frame_rows = rows_by_frame[idx]
        first_row = next(iter(frame_rows.values()))
        page_det = first_row["page_detected"] if "page_detected" in first_row else first_row.get("entry_page", "")
        mode_val = first_row["evo_mode"] if "evo_mode" in first_row else first_row.get("mode", "")
        has_evo_lang = "evo_lang" in first_row
        evo_lang = first_row.get("evo_lang", "")
        has_champ = "evo_champion" in first_row and first_row["evo_champion"] != ""
        evo_champ = _parse_bool(first_row["evo_champion"]) if has_champ else None

        if rg.get("is_br_summary"):
            entry_from_csv["summary_total"] += 1
            if page_det == "summary":
                entry_from_csv["summary_entered"] += 1
                if has_evo_lang:
                    entry_from_csv["lang_ok"] += int(bool(evo_lang) and evo_lang == rg.get("true_lang"))
                if rg.get("true_champion") and evo_champ is not None:
                    entry_from_csv["champ_total"] += 1
                    entry_from_csv["champ_ok"] += int(evo_champ)
                if rg.get("true_mode") == "wildcard":
                    entry_from_csv["wildcard_total"] += 1
                    entry_from_csv["wildcard_ok"] += int(mode_val == "wildcard")
        else:
            entry_from_csv["mixtape_total"] += 1
            entry_from_csv["mixtape_false_entry"] += int(page_det == "summary")

        f_has_miss = f_has_red = f_has_lsw = False
        frame_stat_ms = 0.0
        include_excl = idx not in excluded_ids
        scored_fields = 0

        for field in SUMMARY_FIELD_KEYS:
            row = frame_rows.get(field)
            if row is None:
                continue
            scored_fields += 1
            fv = gt_f["fields"][field]
            ex, cond, gt_val, gt_txt = fv["existence"], fv["condition"], fv.get("value"), fv.get("text")

            out_v = _parse_json_cell(row["evo_val"] if "evo_val" in row else row.get("evo_persisted"))
            evo_st, evo_raw = row.get("evo_status", ""), row.get("evo_raw", "")
            evo_sc = _parse_opt_float(row.get("evo_score"))
            v2_used = _parse_bool(row["v2_used"] if "v2_used" in row else row.get("used_v2"))
            v2_called = _parse_bool(row.get("v2_called")) if "v2_called" in row else v2_used
            fb_called = _parse_bool(row.get("fallback_called"))
            frame_stat_ms += (_parse_opt_float(row.get("v2_ms")) or 0.0) + (_parse_opt_float(row.get("rapid_ms")) or 0.0)

            if v2_called:
                v2_counters["v2_called"] += 1
                v2_counters["v2_used" if v2_used else "v2_fallback"] += 1
            elif fb_called:
                v2_counters["rapid_only"] += 1

            outcome = _classify_summary_cell(ex, gt_val, out_v, evo_st)
            skey = f"present:{cond}" if ex == "present" else ex
            for c in ([slices_all[skey], slices_excl131[skey]] if include_excl else [slices_all[skey]]):
                c["total"] += 1
                if ex == "present":
                    c["ident_total" if gt_val is not None else "unident_total"] += 1
                c[outcome] += 1

            is_raw_red = outcome == "wrong_write_redline"
            is_fadein = is_raw_red and type(out_v) is int and (idx, field, out_v) in fadein_set
            is_real_red = is_raw_red and not is_fadein

            cell = {
                "idx": idx, "file": gt_f.get("file", ""), "field": field, "existence": ex, "condition": cond,
                "screen_type": rg.get("screen_type", ""), "lang": rg.get("true_lang", ""),
                "gt_text": gt_txt, "gt_val": gt_val, "gt_box": fv.get("box"),
                "evo_val": out_v, "evo_raw": evo_raw, "evo_status": evo_st, "outcome": outcome,
                "is_fadein_exclusion": is_fadein, "is_real_redline": is_real_red,
                "v2_used": v2_used, "v2_text": row.get("v2_text", ""),
                "v2_conf": _parse_opt_float(row.get("v2_conf")),
                "v2_valid_prob": _parse_opt_float(row.get("v2_valid_prob")),
            }
            per_cell[(idx, field)] = cell

            if outcome == "missed_empty":
                f_has_miss = True
            elif outcome == "correct_low_score_warn":
                f_has_lsw = True
            elif is_raw_red:
                f_has_red = True
                red_item = {**cell, "ex": ex, "cond": cond, "evo_score": evo_sc}
                raw_redlines.append(red_item)
                (excluded_fadein if is_fadein else real_redlines).append(red_item)

        if scored_fields == 0:
            continue
        stat_ms_by_frame.append(frame_stat_ms)
        for tag in (("all", "excl131") if include_excl else ("all",)):
            frame_level[f"{tag}_frames"] += 1
            frame_level[f"{tag}_perfect_val"] += int(not f_has_miss and not f_has_red)
            frame_level[f"{tag}_strict_ok"] += int(not f_has_miss and not f_has_red and not f_has_lsw)
            frame_level[f"{tag}_with_miss"] += int(f_has_miss)
            frame_level[f"{tag}_with_redline"] += int(f_has_red)
            frame_level[f"{tag}_with_lsw"] += int(f_has_lsw)

    merged_entry = dict(entry_from_csv)
    if isinstance(summary_meta.get("entry"), dict):
        for k, v in summary_meta["entry"].items():
            merged_entry.setdefault(k, v)

    slices_all_d = {k: dict(v) for k, v in slices_all.items()}
    slices_excl131_d = {k: dict(v) for k, v in slices_excl131.items()}
    has_v2_col = bool(csv_rows and "v2_called" in csv_rows[0])
    v2_counters_d = dict(v2_counters) if has_v2_col or not summary_meta.get("v2_counters") else dict(summary_meta["v2_counters"])
    stat_17_ms = summary_meta.get("stat_17_fields_only_ms") or {
        "p50": percentile(stat_ms_by_frame, 50),
        "mean": round(sum(stat_ms_by_frame) / len(stat_ms_by_frame), 3) if stat_ms_by_frame else None,
        "p95": percentile(stat_ms_by_frame, 95),
    }

    return {
        "dataset_version": exclusions.version, "excluded_frame_ids": sorted(excluded_ids),
        "entry": merged_entry, "frame_level": dict(frame_level),
        "slices_all": slices_all_d, "slices_excl131": slices_excl131_d,
        "summary_all": _summarize_slice_dict(slices_all_d), "summary_excl131": _summarize_slice_dict(slices_excl131_d),
        "raw_redlines": raw_redlines, "excluded_fadein_redlines": excluded_fadein, "real_redlines": real_redlines,
        "raw_redline_count": len(raw_redlines), "excluded_fadein_count": len(excluded_fadein),
        "real_redline_count": len(real_redlines), "redline_from_v2": sum(1 for r in raw_redlines if r.get("v2_used")),
        "v2_counters": v2_counters_d, "frame_stat_ocr_ms": summary_meta.get("frame_stat_ocr_ms") or {},
        "stat_17_fields_only_ms": stat_17_ms,
        "rapidocr_calls_per_frame_mean": summary_meta.get("rapidocr_calls_per_frame_mean"),
        "per_cell": per_cell,
    }


def diff_summary_v3(
    base_sum: dict[str, Any],
    cand_sum: dict[str, Any],
    *,
    dataset_version: str = DEFAULT_SUMMARY_DATASET_VERSION,
) -> dict[str, Any]:
    """Paired per-cell Summary V3 diff with strict coverage validation and per-side fade-in accounting."""
    b_dv, c_dv = base_sum.get("dataset_version"), cand_sum.get("dataset_version")
    if b_dv and c_dv and b_dv != c_dv:
        raise ValueError(f"Mismatched summary dataset_version between base ({b_dv!r}) and cand ({c_dv!r})")

    b_cells, c_cells = base_sum.get("per_cell") or {}, cand_sum.get("per_cell") or {}
    b_keys, c_keys = set(b_cells), set(c_cells)
    missing_in_base = [[idx, field] for idx, field in sorted(c_keys - b_keys)]
    missing_in_cand = [[idx, field] for idx, field in sorted(b_keys - c_keys)]
    coverage_valid = bool(b_keys) and bool(c_keys) and (b_keys == c_keys)

    if not coverage_valid:
        return {
            "coverage_valid": False,
            "missing_in_base": missing_in_base, "missing_in_cand": missing_in_cand,
            "missing_in_base_count": len(missing_in_base), "missing_in_cand_count": len(missing_in_cand),
            "new_redlines": [], "new_real_redlines": [], "fixed_redlines": [], "fixed_real_redlines": [],
            "new_misses": [], "fixed_misses": [], "all_diffs": [],
            "raw_redline_delta": None, "real_redline_delta": None,
            "strict_ok_delta": None, "clear_normal_delta": None,
        }

    new_redlines: list[dict[str, Any]] = []
    new_real_redlines: list[dict[str, Any]] = []
    fixed_redlines: list[dict[str, Any]] = []
    fixed_real_redlines: list[dict[str, Any]] = []
    new_misses: list[dict[str, Any]] = []
    fixed_misses: list[dict[str, Any]] = []
    all_diffs: list[dict[str, Any]] = []
    base_raw_count = cand_raw_count = base_real_count = cand_real_count = 0

    for kp in sorted(b_keys):
        rb, rc = b_cells[kp], c_cells[kp]
        ob, oc = rb["outcome"], rc["outcome"]
        base_is_raw, cand_is_raw = (ob == "wrong_write_redline"), (oc == "wrong_write_redline")
        base_is_fadein = base_is_raw and is_verified_fadein_exclusion(rb["idx"], rb["field"], rb.get("evo_val"), dataset_version=dataset_version)
        cand_is_fadein = cand_is_raw and is_verified_fadein_exclusion(rc["idx"], rc["field"], rc.get("evo_val"), dataset_version=dataset_version)
        base_is_real, cand_is_real = (base_is_raw and not base_is_fadein), (cand_is_raw and not cand_is_fadein)

        base_raw_count += int(base_is_raw)
        cand_raw_count += int(cand_is_raw)
        base_real_count += int(base_is_real)
        cand_real_count += int(cand_is_real)

        if ob == oc and rb.get("evo_val") == rc.get("evo_val") and base_is_real == cand_is_real:
            continue

        item_common = {
            "idx": rc["idx"], "file": rc.get("file") or rb.get("file") or "", "field": rc["field"],
            "existence": rc["existence"], "condition": rc["condition"], "screen_type": rc["screen_type"],
            "lang": rc["lang"], "gt_text": rc.get("gt_text") or "", "gt_val": rc.get("gt_val"), "gt_box": rc.get("gt_box"),
            "base_val": rb.get("evo_val"), "base_outcome": ob, "base_v2_used": bool(rb.get("v2_used", False)),
            "base_is_fadein_exclusion": base_is_fadein, "base_is_real_redline": base_is_real,
            "cand_val": rc.get("evo_val"), "cand_outcome": oc, "cand_v2_used": bool(rc.get("v2_used", False)),
            "cand_v2_text": rc.get("v2_text") or "", "cand_v2_conf": rc.get("v2_conf"),
            "cand_is_fadein_exclusion": cand_is_fadein, "cand_is_real_redline": cand_is_real,
        }

        entry: dict[str, Any] | None = None
        if cand_is_raw and not base_is_raw:
            entry = {**item_common, "diff_type": "NEW_REDLINE"}
            new_redlines.append(entry)
        elif base_is_raw and not cand_is_raw:
            entry = {**item_common, "diff_type": "FIXED_REDLINE"}
            fixed_redlines.append(entry)
        elif base_is_raw and cand_is_raw:
            dt = "NEW_REAL_REDLINE" if (not base_is_real and cand_is_real) else ("FIXED_REAL_REDLINE" if (base_is_real and not cand_is_real) else "BOTH_REDLINE_DIFF_VAL")
            entry = {**item_common, "diff_type": dt}
        elif oc == "missed_empty" and ob in ("correct_ok", "correct_low_score_warn"):
            entry = {**item_common, "diff_type": "NEW_MISS"}
            new_misses.append(entry)
        elif ob == "missed_empty" and oc in ("correct_ok", "correct_low_score_warn"):
            entry = {**item_common, "diff_type": "FIXED_MISS"}
            fixed_misses.append(entry)

        if entry is not None:
            all_diffs.append(entry)
            if not base_is_real and cand_is_real:
                new_real_redlines.append(entry)
            elif base_is_real and not cand_is_real:
                fixed_real_redlines.append(entry)

    raw_redline_delta = cand_raw_count - base_raw_count
    real_redline_delta = cand_real_count - base_real_count
    if len(new_real_redlines) - len(fixed_real_redlines) != real_redline_delta:
        raise AssertionError(f"Summary V3 real redline accounting mismatch: {len(new_real_redlines)} - {len(fixed_real_redlines)} != {real_redline_delta}")

    b_fl, c_fl = base_sum.get("frame_level") or {}, cand_sum.get("frame_level") or {}
    b_norm = (base_sum.get("summary_excl131") or {}).get("clear_normal") or {}
    c_norm = (cand_sum.get("summary_excl131") or {}).get("clear_normal") or {}

    return {
        "coverage_valid": True, "missing_in_base": [], "missing_in_cand": [],
        "missing_in_base_count": 0, "missing_in_cand_count": 0,
        "new_redlines": new_redlines, "new_real_redlines": new_real_redlines,
        "fixed_redlines": fixed_redlines, "fixed_real_redlines": fixed_real_redlines,
        "new_misses": new_misses, "fixed_misses": fixed_misses, "all_diffs": all_diffs,
        "raw_redline_delta": raw_redline_delta, "real_redline_delta": real_redline_delta,
        "strict_ok_delta": (c_fl.get("excl131_strict_ok") or 0) - (b_fl.get("excl131_strict_ok") or 0),
        "clear_normal_delta": (c_norm.get("correct") or 0) - (b_norm.get("correct") or 0),
    }


# ---------------------------------------------------------------------------
# Runtime parity audit ("Explain the Number") & strict latency comparison
# ---------------------------------------------------------------------------

def _infer_effective_crnn_mode(rt: dict[str, Any]) -> str:
    if rt.get("effective_crnn_mode"):
        return str(rt["effective_crnn_mode"])
    if rt.get("_sub_key"):
        return str(rt["_sub_key"])
    if rt.get("should_use_v2") is True or rt.get("crnn_model_sha256") or rt.get("v2_meta"):
        return "crnn_enabled"
    return "live" if rt.get("should_use_v2") is False else "unknown"


def _extract_crnn_sha(rt: dict[str, Any]) -> str:
    if rt.get("crnn_model_sha256"):
        return str(rt["crnn_model_sha256"])
    v2m = rt.get("v2_meta")
    return str(v2m["model_sha256"]) if isinstance(v2m, dict) and v2m.get("model_sha256") else ""


def _extract_ort_version(rt: dict[str, Any]) -> str:
    return str(rt.get("onnxruntime") or rt.get("ort") or "")


def audit_runtime_parity(
    base_rt: dict[str, Any] | None,
    cand_rt: dict[str, Any] | None,
    *,
    base_label: str = "base",
    cand_label: str = "cand",
    base_suite_runtimes: dict[str, dict[str, Any]] | None = None,
    cand_suite_runtimes: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit runtime parity across both versions and all present suites, flagging every fairness/provenance issue."""
    b, c = dict(base_rt or {}), dict(cand_rt or {})
    findings: list[dict[str, Any]] = []

    def add(check: str, severity: str, message: str, bv: Any, cv: Any) -> None:
        findings.append({"check": check, "severity": severity, "message": message, "base": bv, "cand": cv})

    bh, ch = b.get("rapidocr_model_hashes") or {}, c.get("rapidocr_model_hashes") or {}
    if not bh or not ch:
        add("rapidocr_model_hashes", "warning", "至少一侧缺少 RapidOCR 模型哈希指纹，无法确认两侧使用同一套 RapidOCR 权重。", bh or None, ch or None)
    elif bh != ch:
        add("rapidocr_model_hashes", "critical", f"RapidOCR ONNX 模型哈希不一致（{base_label} vs {cand_label}），准确率与耗时差异可能混入底层 OCR 权重变化！", bh, ch)

    bt, ct = b.get("cv_threads"), c.get("cv_threads")
    if bt is None or ct is None:
        add("cv_threads", "warning", f"OpenCV 线程数未完整记录（{base_label}={bt}, {cand_label}={ct}），无法确认均锁定为单线程 cv_threads=1。", bt, ct)
    elif bt != 1 or ct != 1:
        add("cv_threads", "critical", f"OpenCV 线程数未锁定为 1（{base_label}={bt}, {cand_label}={ct}），多线程调度会导致耗时不可比。", bt, ct)

    version_specs = (
        ("python", "Python 版本", lambda d: str(d.get("python") or "")),
        ("cv2", "OpenCV 版本", lambda d: str(d.get("cv2") or "")),
        ("onnxruntime", "ONNXRuntime 版本", _extract_ort_version),
        ("numpy", "NumPy 版本", lambda d: str(d.get("numpy") or "")),
    )
    primary_ver: dict[str, tuple[str, str]] = {}
    for key, label, getter in version_specs:
        bv, cv = getter(b), getter(c)
        primary_ver[key] = (bv, cv)
        if (bv or cv) and bv != cv:
            if bool(bv) != bool(cv):
                add(f"version_{key}", "warning", f"{label}仅单侧有记录：{base_label}={bv or '缺失'} vs {cand_label}={cv or '缺失'}，无法确认依赖一致。", bv or None, cv or None)
            else:
                add(f"version_{key}", "warning", f"{label}不一致：{base_label}={bv} vs {cand_label}={cv}。", bv, cv)

    host_specs = (("platform", "操作系统"), ("processor", "CPU 处理器"))
    primary_host: dict[str, tuple[str, str]] = {}
    for key, label in host_specs:
        bv, cv = str(b.get(key) or ""), str(c.get(key) or "")
        primary_host[key] = (bv, cv)
        if (bv or cv) and bv != cv:
            if bool(bv) != bool(cv):
                add(f"host_{key}", "warning", f"{label}仅单侧有记录：{base_label}={bv or '缺失'} vs {cand_label}={cv or '缺失'}（无法确认同机运行）。", bv or None, cv or None)
            else:
                add(f"host_{key}", "warning", f"{label}不一致：{base_label}={bv} vs {cand_label}={cv}（跨机耗时不可直接比较）。", bv, cv)

    bm, cm = _infer_effective_crnn_mode(b), _infer_effective_crnn_mode(c)
    if bm != cm:
        is_fusion_asym = any(m in ("crnn_fusion", "crnn_only") for m in (bm, cm))
        has_unknown = "unknown" in (bm, cm)
        sev = "warning" if (is_fusion_asym or has_unknown) else "info"
        note = (
            "注意：至少一侧 CRNN 执行模式未知 (unknown)，无法确认两侧口径一致。"
            if has_unknown
            else ("注意：crnn_fusion/crnn_only 由评测框架注入小模型，不等同于未改造的原生 live 主链路。" if is_fusion_asym else "")
        )
        add("effective_crnn_mode", sev, f"CRNN 执行模式不同：{base_label}={bm} vs {cand_label}={cm}。{note}", bm, cm)
    elif bm in ("crnn_fusion", "crnn_only"):
        add("effective_crnn_mode", "info", f"两侧均运行于评测注入模式 ({bm})。", bm, cm)

    # Intra-arm cross-suite drift audit (nonsummary / summary / latency)
    b_suites = dict(base_suite_runtimes or {})
    c_suites = dict(cand_suite_runtimes or {})
    for arm_key, arm_lbl, s_map, primary_rt in (
        ("base", base_label, b_suites, b),
        ("cand", cand_label, c_suites, c),
    ):
        for sname, srt in sorted(s_map.items()):
            st_thr = srt.get("cv_threads")
            if st_thr is not None and st_thr != 1 and st_thr != primary_rt.get("cv_threads"):
                add(
                    f"suite_{sname}_{arm_key}_cv_threads",
                    "critical",
                    f"{arm_lbl} 套件 {sname} 的 OpenCV 线程数未锁定为 1（cv_threads={st_thr}）。",
                    st_thr if arm_key == "base" else None,
                    st_thr if arm_key == "cand" else None,
                )
        if len(s_map) < 2:
            continue
        hashes_by_suite = {sn: rt["rapidocr_model_hashes"] for sn, rt in sorted(s_map.items()) if rt.get("rapidocr_model_hashes")}
        if len(hashes_by_suite) >= 2:
            first_h = next(iter(hashes_by_suite.values()))
            if any(h != first_h for h in hashes_by_suite.values()):
                add(
                    f"intra_arm_drift_{arm_key}_rapidocr_model_hashes",
                    "critical",
                    f"{arm_lbl} 内部跨套件 RapidOCR 模型哈希漂移（{', '.join(hashes_by_suite)}）！",
                    hashes_by_suite if arm_key == "base" else None,
                    hashes_by_suite if arm_key == "cand" else None,
                )
        threads_by_suite = {sn: rt["cv_threads"] for sn, rt in sorted(s_map.items()) if rt.get("cv_threads") is not None}
        if len(threads_by_suite) >= 2 and len(set(threads_by_suite.values())) > 1:
            add(
                f"intra_arm_drift_{arm_key}_cv_threads",
                "critical",
                f"{arm_lbl} 内部跨套件 cv_threads 漂移：{threads_by_suite}。",
                threads_by_suite if arm_key == "base" else None,
                threads_by_suite if arm_key == "cand" else None,
            )
        def _known_crnn_mode(d: dict[str, Any]) -> str:
            m = _infer_effective_crnn_mode(d)
            return "" if m == "unknown" else m

        for fkey, flbl, getter, sev in (
            ("git_sha", "Git SHA", lambda d: str(d.get("git_sha") or ""), "critical"),
            ("exe_sha256", "EXE SHA-256", lambda d: str(d.get("exe_sha256") or ""), "critical"),
            ("crnn_model_sha256", "CRNN 权重 SHA-256", _extract_crnn_sha, "critical"),
            ("effective_crnn_mode", "CRNN 执行模式", _known_crnn_mode, "warning"),
            ("python", "Python 版本", lambda d: str(d.get("python") or ""), "warning"),
            ("cv2", "OpenCV 版本", lambda d: str(d.get("cv2") or ""), "warning"),
            ("onnxruntime", "ONNXRuntime 版本", _extract_ort_version, "warning"),
            ("numpy", "NumPy 版本", lambda d: str(d.get("numpy") or ""), "warning"),
            ("platform", "操作系统", lambda d: str(d.get("platform") or ""), "warning"),
            ("processor", "CPU 处理器", lambda d: str(d.get("processor") or ""), "warning"),
        ):
            vals_by_suite = {sn: v for sn, rt in sorted(s_map.items()) if (v := getter(rt))}
            if len(vals_by_suite) >= 2 and len(set(vals_by_suite.values())) > 1:
                add(
                    f"intra_arm_drift_{arm_key}_{fkey}",
                    sev,
                    f"{arm_lbl} 内部跨套件 {flbl} 漂移：{vals_by_suite}。",
                    vals_by_suite if arm_key == "base" else None,
                    vals_by_suite if arm_key == "cand" else None,
                )

    # Cross-arm per-suite audit for suites beyond the primary runtime
    for sname in sorted(set(b_suites) & set(c_suites)):
        sb, sc = b_suites[sname], c_suites[sname]
        sbh, sch = sb.get("rapidocr_model_hashes") or {}, sc.get("rapidocr_model_hashes") or {}
        if sbh and sch and sbh != sch and (sbh, sch) != (bh, ch):
            add(f"suite_{sname}_rapidocr_model_hashes", "critical", f"套件 {sname} 的 RapidOCR 模型哈希不一致（{base_label} vs {cand_label}）！", sbh, sch)
        sbt, sct = sb.get("cv_threads"), sc.get("cv_threads")
        if ((sbt is not None and sbt != 1) or (sct is not None and sct != 1)) and (sbt, sct) != (bt, ct):
            add(f"suite_{sname}_cv_threads", "critical", f"套件 {sname} 的 OpenCV 线程数未锁定为 1（{base_label}={sbt}, {cand_label}={sct}）。", sbt, sct)
        for key, label, getter in version_specs:
            sbv, scv = getter(sb), getter(sc)
            if (sbv or scv) and sbv != scv and (sbv, scv) != primary_ver[key]:
                add(f"suite_{sname}_version_{key}", "warning", f"套件 {sname} 的 {label} 不一致：{base_label}={sbv or '缺失'} vs {cand_label}={scv or '缺失'}。", sbv or None, scv or None)
        for key, label in host_specs:
            sbv, scv = str(sb.get(key) or ""), str(sc.get(key) or "")
            if (sbv or scv) and sbv != scv and (sbv, scv) != primary_host[key]:
                add(f"suite_{sname}_host_{key}", "warning", f"套件 {sname} 的 {label} 不一致：{base_label}={sbv or '缺失'} vs {cand_label}={scv or '缺失'}。", sbv or None, scv or None)
        sbm, scm = _infer_effective_crnn_mode(sb), _infer_effective_crnn_mode(sc)
        if sbm != scm and (sbm, scm) != (bm, cm):
            s_sev = "warning" if (any(m in ("crnn_fusion", "crnn_only") for m in (sbm, scm)) or "unknown" in (sbm, scm)) else "info"
            add(f"suite_{sname}_effective_crnn_mode", s_sev, f"套件 {sname} 的 CRNN 执行模式不同：{base_label}={sbm} vs {cand_label}={scm}。", sbm, scm)

    has_critical = any(f["severity"] == "critical" for f in findings)
    has_warning = any(f["severity"] in ("critical", "warning") for f in findings)

    def pack_fp(d: dict[str, Any], lbl: str) -> dict[str, Any]:
        return {
            "label": lbl, "app_version": d.get("app_version") or "", "git_sha": d.get("git_sha") or "",
            "exe_sha256": d.get("exe_sha256") or "", "effective_crnn_mode": _infer_effective_crnn_mode(d),
            "crnn_model_sha256": _extract_crnn_sha(d), "crnn_summary": d.get("crnn_summary") or d.get("v2_meta"),
            "rapidocr_model_hashes": d.get("rapidocr_model_hashes") or {}, "python": d.get("python") or "",
            "cv2": d.get("cv2") or "", "onnxruntime": _extract_ort_version(d), "numpy": d.get("numpy") or "",
            "cv_threads": d.get("cv_threads"), "platform": d.get("platform") or "",
            "processor": d.get("processor") or "", "cpu_count": d.get("cpu_count"),
        }

    return {
        "ok": not has_critical, "has_warnings": has_warning,
        "status": "critical" if has_critical else ("warn" if has_warning else "pass"),
        "findings": findings, "base_fingerprint": pack_fp(b, base_label), "cand_fingerprint": pack_fp(c, cand_label),
    }


def _extract_runtime_from_latency(lat_data: dict[str, Any] | None, arm_key: str) -> dict[str, Any]:
    if not isinstance(lat_data, dict):
        return {}
    rt = {
        k: lat_data[k]
        for k in ("git_sha", "crnn_summary", "rapidocr_model_hashes", "python", "cv2", "onnxruntime", "ort", "numpy", "cv_threads", "platform", "processor", "cpu_count")
        if lat_data.get(k) is not None
    }
    arms = lat_data.get("arms")
    if isinstance(arms, dict) and isinstance(arms.get(arm_key), dict):
        for k, v in arms[arm_key].items():
            if v is not None or k not in rt:
                rt[k] = v
    return rt


def compare_latency(
    lat_data: dict[str, Any],
    *,
    base_key: str = "base",
    cand_key: str = "cand",
    cand_lat_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare latency suites with strict comparability, error, admission, and spread checks."""
    same_run = cand_lat_data is None
    base_suites = (lat_data or {}).get("suites") or {}
    cand_suites = ((cand_lat_data if cand_lat_data is not None else lat_data) or {}).get("suites") or {}

    compared: dict[str, Any] = {}
    all_errors_ok = True
    uninterpretable: list[str] = []

    for suite in base_suites:
        if suite not in cand_suites:
            continue
        bs, cs = base_suites[suite].get(base_key), cand_suites[suite].get(cand_key)
        if not isinstance(bs, dict) or not isinstance(cs, dict):
            continue

        base_p50, cand_p50 = _parse_opt_float(bs.get("p50_ms")), _parse_opt_float(cs.get("p50_ms"))
        base_spread, cand_spread = float(bs.get("round_p50_spread") or 0.0), float(cs.get("round_p50_spread") or 0.0)
        max_spread_ms = round(max(base_spread, cand_spread), 4)
        delta_p50_ms = round(cand_p50 - base_p50, 4) if (base_p50 is not None and cand_p50 is not None) else None
        speedup_x = round(base_p50 / cand_p50, 4) if (base_p50 is not None and cand_p50 is not None and cand_p50 > 0) else None

        base_rapid, cand_rapid = bs.get("rapid_calls_per_round"), cs.get("rapid_calls_per_round")
        rapid_red_pct = (
            round((float(base_rapid) - float(cand_rapid)) / float(base_rapid) * 100.0, 2)
            if base_rapid is not None and cand_rapid is not None and float(base_rapid) > 0
            else None
        )

        base_n, cand_n = _parse_opt_num(bs.get("n_per_round")), _parse_opt_num(cs.get("n_per_round"))
        same_n = base_n is not None and cand_n is not None and base_n > 0 and base_n == cand_n
        base_rounds, cand_rounds = _parse_opt_num(bs.get("rounds")), _parse_opt_num(cs.get("rounds"))
        same_rounds = base_rounds is not None and cand_rounds is not None and base_rounds > 0 and base_rounds == cand_rounds
        base_err, cand_err = int(bs.get("errors") or 0), int(cs.get("errors") or 0)
        errors_ok = base_err == 0 and cand_err == 0
        all_errors_ok = all_errors_ok and errors_ok

        b_adm_r, c_adm_r = _parse_opt_float(bs.get("admitted_per_round")), _parse_opt_float(cs.get("admitted_per_round"))
        b_adm_t, c_adm_t = _parse_opt_num(bs.get("admitted_total")), _parse_opt_num(cs.get("admitted_total"))
        adm_checks = [
            *([] if (b_adm_r is None and c_adm_r is None) else [b_adm_r is not None and c_adm_r is not None and b_adm_r == c_adm_r]),
            *([] if (b_adm_t is None and c_adm_t is None) else [b_adm_t is not None and c_adm_t is not None and b_adm_t == c_adm_t]),
        ]
        same_admitted = all(adm_checks) if adm_checks else True

        has_multi_rounds = (
            base_rounds is not None
            and cand_rounds is not None
            and base_rounds >= 2
            and cand_rounds >= 2
        )
        reasons: list[str] = []
        if not same_run:
            reasons.append("cross_run")
        if not errors_ok:
            reasons.append(f"errors(base={base_err},cand={cand_err})")
        if not same_n:
            reasons.append(f"unequal_n_per_round(base={base_n},cand={cand_n})")
        if not same_rounds:
            reasons.append(f"unequal_rounds(base={base_rounds},cand={cand_rounds})")
        if (base_rounds is not None and base_rounds < 2) or (cand_rounds is not None and cand_rounds < 2):
            reasons.append("single_round_no_spread")
        if not same_admitted:
            reasons.append(f"unequal_admitted(base={b_adm_r if b_adm_r is not None else b_adm_t},cand={c_adm_r if c_adm_r is not None else c_adm_t})")
        if delta_p50_ms is None:
            reasons.append("missing_p50_ms")

        comparable = same_run and errors_ok and same_n and same_rounds and same_admitted and (delta_p50_ms is not None)
        interpretable = comparable and has_multi_rounds and (delta_p50_ms is not None and abs(delta_p50_ms) > max_spread_ms)
        if not interpretable:
            uninterpretable.append(suite)

        compared[suite] = {
            "n_per_round": base_n if same_n else None, "base_n_per_round": base_n, "cand_n_per_round": cand_n,
            "rounds": base_rounds if same_rounds else None, "base_rounds": base_rounds, "cand_rounds": cand_rounds,
            "base_admitted_per_round": b_adm_r, "cand_admitted_per_round": c_adm_r,
            "base_p50_ms": round(base_p50, 4) if base_p50 is not None else None,
            "cand_p50_ms": round(cand_p50, 4) if cand_p50 is not None else None,
            "base_p95_ms": bs.get("p95_ms"), "cand_p95_ms": cs.get("p95_ms"),
            "base_mean_ms": bs.get("mean_ms"), "cand_mean_ms": cs.get("mean_ms"),
            "base_spread_ms": round(base_spread, 4), "cand_spread_ms": round(cand_spread, 4),
            "max_spread_ms": max_spread_ms, "delta_p50_ms": delta_p50_ms, "speedup_x": speedup_x,
            "base_rapid_calls": base_rapid, "cand_rapid_calls": cand_rapid, "rapid_call_reduction_pct": rapid_red_pct,
            "base_errors": base_err, "cand_errors": cand_err, "errors_ok": errors_ok,
            "comparable": comparable, "interpretable": interpretable, "non_comparable_reasons": reasons,
        }

    return {
        "base_key": base_key, "cand_key": cand_key, "same_run": same_run,
        "rounds": lat_data.get("rounds") if isinstance(lat_data, dict) else None,
        "cv_threads": lat_data.get("cv_threads") if isinstance(lat_data, dict) else None,
        "all_errors_ok": all_errors_ok,
        "all_comparable": bool(compared) and all(s["comparable"] for s in compared.values()),
        "uninterpretable_suites": uninterpretable, "suites": compared,
    }


# ---------------------------------------------------------------------------
# Top-level orchestrator & deterministic verdict
# ---------------------------------------------------------------------------

def _resolve_ns_gt_file(gt_dir: Path, filename: str) -> Path:
    for cand in (gt_dir / filename, gt_dir / "frozen" / filename):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Cannot locate {filename} under {gt_dir}")


def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.2f}%"


def _fmt_ms(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.2f} ms"


def _fmt_delta(val: int | None) -> str:
    return "N/A" if val is None else f"{val:+d}"


def _compare_main_mode_signal(
    label: str,
    b: dict[str, Any],
    c: dict[str, Any],
    improvements: list[str],
    regressions: list[str],
    diff_res: dict[str, Any] | None = None,
) -> None:
    wrong_delta = c["wrong"] - b["wrong"]
    false_delta = int(c.get("false") or 0) - int(b.get("false") or 0)
    if c["present"] == b["present"] and c["present"] > 0:
        acc_cmp: float = c["correct"] - b["correct"]
    elif c["acc"] is not None and b["acc"] is not None:
        acc_cmp = c["acc"] - b["acc"]
    else:
        acc_cmp = 0.0

    reg_counts = (diff_res or {}).get("regression_counts") or {}
    new_wrong_val = int(reg_counts.get("NEW_WRONG_VAL") or 0)
    miss_to_wrong = int(reg_counts.get("MISS_TO_WRONG") or 0)
    new_blank_halluc = int(reg_counts.get("NEW_BLANK_HALLUC") or 0)
    paired_unsafe_new = new_wrong_val + miss_to_wrong + new_blank_halluc

    msg = f"{label}: {_fmt_pct(b['acc'])} (wrong={b['wrong']}) -> {_fmt_pct(c['acc'])} (wrong={c['wrong']})"
    if (wrong_delta < 0 and acc_cmp >= 0) or (wrong_delta == 0 and acc_cmp > 0) or (false_delta < 0 and wrong_delta <= 0 and acc_cmp >= 0):
        improvements.append(msg)
    if wrong_delta > 0 or acc_cmp < 0 or false_delta > 0 or paired_unsafe_new > 0:
        reg_parts: list[str] = []
        if new_wrong_val:
            reg_parts.append(f"NEW_WRONG_VAL={new_wrong_val}")
        if miss_to_wrong:
            reg_parts.append(f"MISS_TO_WRONG={miss_to_wrong}")
        if new_blank_halluc:
            reg_parts.append(f"NEW_BLANK_HALLUC={new_blank_halluc}")
        if false_delta > 0:
            reg_parts.append(f"blank_false={b.get('false', 0)}->{c.get('false', 0)}")
        regressions.append(f"{msg} [{', '.join(reg_parts)}]" if reg_parts else msg)


def _build_verdict(analysis: dict[str, Any]) -> dict[str, Any]:
    meta = analysis["meta"]
    base_lbl, cand_lbl = meta["base_label"], meta["cand_label"]
    suites_present: list[str] = meta.get("suites_present") or []
    bullets: list[str] = []
    improvements: list[str] = []
    regressions: list[str] = []
    invalid_reasons: list[str] = []

    if not suites_present:
        invalid_reasons.append("未提供任何可评测套件（nonsummary / summary / latency 均为空）")
    if not meta.get("coverage_valid", True):
        invalid_reasons.extend(meta.get("coverage_issues") or ["基线与候选样本覆盖率不一致或为空"])

    ns_main = (analysis.get("nonsummary") or {}).get("main") or {}
    for mode_key, title, sig_label, include_ci in (
        ("verified", "局内稳态 Mode D", "Mode D (verified)", True),
        ("auto", "冷启动盲猜 auto", "冷启动 (auto)", False),
    ):
        m = ns_main.get(mode_key)
        if not m:
            continue
        b, c = m["base"]["direct"], m["cand"]["direct"]
        if m["diff"].get("coverage_valid", True):
            _compare_main_mode_signal(sig_label, b, c, improvements, regressions, diff_res=m["diff"])
        ci_txt = ""
        if include_ci:
            boot = m["bootstrap"]["direct"]
            delta_pp, ci = boot.get("delta_pp"), boot.get("ci95_pp") or [None, None]
            if delta_pp is not None and ci[0] is not None and ci[1] is not None:
                ci_txt = f"，Δ={delta_pp:+.2f} pp (95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}])"
        bullets.append(
            f"{title}（{c['frames_with_present']} 局 / {c['present']} 格）："
            f"{base_lbl} {_fmt_pct(b['acc'])} (错写 {b['wrong']}) → {cand_lbl} {_fmt_pct(c['acc'])} (错写 {c['wrong']}){ci_txt}"
        )

    sv = analysis.get("summary_v3")
    if sv:
        b_fl, c_fl, diff_s = sv["base"]["frame_level"], sv["cand"]["frame_level"], sv["diff"]
        b_ok, c_ok = b_fl.get("excl131_strict_ok", 0), c_fl.get("excl131_strict_ok", 0)
        b_tot, c_tot = b_fl.get("excl131_frames", 0), c_fl.get("excl131_frames", 0)
        if diff_s.get("coverage_valid"):
            d_real, new_real = diff_s["real_redline_delta"], diff_s["new_real_redlines"]
            d_strict, d_clear = diff_s["strict_ok_delta"], diff_s["clear_normal_delta"]
            if (d_real < 0 and not new_real) or (d_real == 0 and not new_real and (d_strict > 0 or d_clear > 0)):
                improvements.append(f"Summary V3: real_redline_delta={d_real:+d}, strict_ok_delta={d_strict:+d}, clear_normal_delta={d_clear:+d}")
            if d_real > 0 or len(new_real) > 0 or d_strict < 0 or d_clear < 0:
                regressions.append(f"Summary V3: real_redline_delta={d_real:+d}, new_real_redlines={len(new_real)}, strict_ok_delta={d_strict:+d}, clear_normal_delta={d_clear:+d}")
            bullets.append(
                f"总结页 V3（{c_tot} 有效局）：严格全对 {b_ok} → {c_ok} 局，"
                f"真实红线 {sv['base']['real_redline_count']} → {sv['cand']['real_redline_count']}（Δ={d_real:+d}，新红线 {len(new_real)}）"
            )
        else:
            bullets.append(
                f"总结页 V3：覆盖率无效（基线 {b_tot} 有效局 vs 候选 {c_tot} 有效局，"
                f"missing_in_base={diff_s['missing_in_base_count']}, missing_in_cand={diff_s['missing_in_cand_count']}）"
            )

    lat = analysis.get("latency")
    if lat is not None:
        lat_suites = lat.get("suites") or {}
        if suites_present == ["latency"]:
            if not lat_suites:
                invalid_reasons.append("延迟套件缺少成对可对比项")
            elif not lat.get("all_errors_ok", True):
                invalid_reasons.append("延迟套件存在执行错误（errors > 0）")
            elif not any(sd["comparable"] for sd in lat_suites.values()):
                invalid_reasons.append("延迟套件无任何可比子项（跨跑次/帧数/轮次/准入数不一致）")

        for sname, sd in lat_suites.items():
            if sd["comparable"] and sd["interpretable"] and sd["delta_p50_ms"] is not None:
                msg = f"Latency {sname}: {_fmt_ms(sd['base_p50_ms'])} -> {_fmt_ms(sd['cand_p50_ms'])} ({sd['delta_p50_ms']:+.2f} ms)"
                (improvements if sd["delta_p50_ms"] < 0 else regressions).append(msg)

        if lat_suites:
            sname = "main_hud_fixed" if "main_hud_fixed" in lat_suites else next(iter(lat_suites))
            sd = lat_suites[sname]
            prefix = "同机延迟" if lat.get("same_run") else "跨跑次延迟"
            tag = (
                f" [不可比: {', '.join(sd['non_comparable_reasons'])}]"
                if not sd["comparable"]
                else (
                    ""
                    if sd["interpretable"]
                    else (
                        " [单轮无极差，不可解释]"
                        if "single_round_no_spread" in sd["non_comparable_reasons"]
                        else " [差异在轮间噪声范围内]"
                    )
                )
            )
            sp_s = f"（{sd['speedup_x']:.2f}×）" if sd.get("speedup_x") else ""
            bullets.append(f"{prefix}（{sname}）：{_fmt_ms(sd['base_p50_ms'])} → {_fmt_ms(sd['cand_p50_ms'])}{sp_s}{tag}")

    parity = analysis.get("runtime_parity") or {}
    if invalid_reasons:
        status, headline = "invalid", f"结论无效（{base_lbl} vs {cand_lbl}）：样本覆盖率缺失或无可比套件，不能据此下结论"
    elif not parity.get("ok", True):
        status, headline = "parity_warning", f"对比完成，但检测到运行环境/模型权重不一致（{base_lbl} vs {cand_lbl}），请先核查下方一致性质检"
    elif improvements and not regressions:
        status, headline = "better", f"结论：{cand_lbl} 相对 {base_lbl} 综合表现更优（存在明确正向提升且无退化）"
    elif regressions and not improvements:
        status, headline = "worse", f"结论：{cand_lbl} 相对 {base_lbl} 存在退化或新增错写红线，建议排查后再合入"
    elif improvements and regressions:
        status, headline = "mixed", f"结论：{cand_lbl} 相对 {base_lbl} 有升有降（存在明确收益但也伴随需核查的退化项）"
    else:
        status, headline = "parity", f"结论：{cand_lbl} 与 {base_lbl} 指标持平"

    return {
        "status": status, "headline": headline, "bullets": bullets,
        "improvements": improvements, "regressions": regressions, "invalid_reasons": invalid_reasons,
    }


def _collect_arm_suite_runtimes(
    nonsummary: dict[str, Any] | None,
    summary: dict[str, Any] | None,
    latency: dict[str, Any] | None,
    lat_key: str,
) -> dict[str, dict[str, Any]]:
    suites: dict[str, dict[str, Any]] = {}
    if nonsummary is not None and nonsummary.get("runtime"):
        suites["nonsummary"] = dict(nonsummary["runtime"])
    if summary is not None and summary.get("runtime"):
        suites["summary"] = dict(summary["runtime"])
    if latency is not None:
        lat_rt = _extract_runtime_from_latency(latency, lat_key)
        if lat_rt:
            suites["latency"] = lat_rt
    return suites


def _resolve_arm_runtime(
    explicit: dict[str, Any] | None,
    nonsummary: dict[str, Any] | None,
    summary: dict[str, Any] | None,
    latency: dict[str, Any] | None,
    lat_key: str,
) -> dict[str, Any]:
    for candidate in (explicit, (nonsummary or {}).get("runtime"), (summary or {}).get("runtime")):
        if candidate:
            return dict(candidate)
    return _extract_runtime_from_latency(latency, lat_key) if latency is not None else {}


def _pack_main_arm(rows: list[dict[str, Any]], gt_main: list[dict[str, Any]], pred_map: dict[str, Any], mode: str) -> dict[str, Any]:
    bd = summarize_main_breakdowns(rows, "res")
    return {
        "direct": bd["summary"], "routed": summarize_main(rows, "res_routed"),
        "by_field": bd["by_field"], "by_lang": bd["by_lang"], "by_aspect": bd["by_aspect"],
        "ranked_unranked": bd["ranked_unranked"], "extra": summarize_main_extra(gt_main, pred_map, mode),
    }


def compare_two_versions(
    *,
    base_label: str = "base",
    cand_label: str = "cand",
    base_nonsummary: dict[str, Any] | None = None,
    cand_nonsummary: dict[str, Any] | None = None,
    nonsummary_gt_dir: Path | None = None,
    gt_main: list[dict[str, Any]] | None = None,
    gt_other: list[dict[str, Any]] | None = None,
    gt_xp: list[dict[str, Any]] | None = None,
    base_summary: dict[str, Any] | None = None,
    cand_summary: dict[str, Any] | None = None,
    summary_gt_path: Path | None = None,
    summary_gt_frames: list[dict[str, Any]] | None = None,
    summary_dataset_version: str = DEFAULT_SUMMARY_DATASET_VERSION,
    latency_data: dict[str, Any] | None = None,
    latency_base_key: str = "base",
    latency_cand_key: str = "cand",
    cand_latency_data: dict[str, Any] | None = None,
    base_runtime: dict[str, Any] | None = None,
    cand_runtime: dict[str, Any] | None = None,
    config_dir: Path | None = None,
    bootstrap_draws: int = 20000,
    bootstrap_seed: int = 20261230,
) -> dict[str, Any]:
    """Run unified scoring, A/B diffing, coverage validation, and runtime parity audit."""
    eff_base_rt = _resolve_arm_runtime(base_runtime, base_nonsummary, base_summary, latency_data, latency_base_key)
    cand_lat_src = cand_latency_data if cand_latency_data is not None else latency_data
    eff_cand_rt = _resolve_arm_runtime(cand_runtime, cand_nonsummary, cand_summary, cand_lat_src, latency_cand_key)
    base_suite_rts = _collect_arm_suite_runtimes(base_nonsummary, base_summary, latency_data, latency_base_key)
    cand_suite_rts = _collect_arm_suite_runtimes(cand_nonsummary, cand_summary, cand_lat_src, latency_cand_key)

    suites_present: list[str] = []
    coverage_issues: list[str] = []
    analysis: dict[str, Any] = {
        "meta": {
            "base_label": base_label, "cand_label": cand_label, "suites_present": suites_present,
            "coverage_valid": True, "coverage_issues": coverage_issues,
            "summary_dataset_version": summary_dataset_version,
        },
        "runtime_parity": audit_runtime_parity(
            eff_base_rt,
            eff_cand_rt,
            base_label=base_label,
            cand_label=cand_label,
            base_suite_runtimes=base_suite_rts,
            cand_suite_runtimes=cand_suite_rts,
        ),
        "nonsummary": None, "summary_v3": None, "latency": None,
    }

    # --- 1. Non-summary suite ---
    if (base_nonsummary is None) != (cand_nonsummary is None):
        coverage_issues.append("nonsummary: only one arm was provided")
    elif base_nonsummary is not None and cand_nonsummary is not None:
        suites_present.append("nonsummary")
        if nonsummary_gt_dir is not None:
            gt_dir = Path(nonsummary_gt_dir)
            if gt_main is None and (base_nonsummary.get("main") or cand_nonsummary.get("main")):
                gt_main = load_jsonl(_resolve_ns_gt_file(gt_dir, "main.jsonl"))
            if gt_xp is None and (base_nonsummary.get("xp") or cand_nonsummary.get("xp")):
                gt_xp = load_jsonl(_resolve_ns_gt_file(gt_dir, "xp.jsonl"))
            if gt_other is None and (base_nonsummary.get("other") or cand_nonsummary.get("other")):
                gt_other = load_jsonl(_resolve_ns_gt_file(gt_dir, "other.jsonl"))

        ns_out: dict[str, Any] = {"main": {}, "xp": {}, "other": {}, "coverage": {}}
        for split in ("main", "xp", "other"):
            b_map, c_map = base_nonsummary.get(split) or {}, cand_nonsummary.get(split) or {}
            if not (b_map or c_map):
                continue
            b_sids, c_sids = set(b_map), set(c_map)
            miss_b, miss_c = sorted(c_sids - b_sids), sorted(b_sids - c_sids)
            split_ok = bool(b_sids) and (b_sids == c_sids)
            ns_out["coverage"][split] = {"coverage_valid": split_ok, "missing_in_base": miss_b, "missing_in_cand": miss_c}
            if not split_ok:
                coverage_issues.append(f"nonsummary.{split}: sid mismatch (missing_in_base={len(miss_b)}, missing_in_cand={len(miss_c)})")

        if gt_main and (base_nonsummary.get("main") or cand_nonsummary.get("main")):
            b_m, c_m = base_nonsummary.get("main") or {}, cand_nonsummary.get("main") or {}
            for mode in ("verified", "auto", "recorded"):
                r_base, r_cand = score_main_rows(gt_main, b_m, mode), score_main_rows(gt_main, c_m, mode)
                if not r_base and not r_cand:
                    continue
                if not r_base or not r_cand:
                    coverage_issues.append(f"nonsummary.main.{mode}: missing mode rows (base={len(r_base)}, cand={len(r_cand)})")
                    continue
                diff_res = diff_main_rows(r_base, r_cand, metric="res")
                if not diff_res["coverage_valid"]:
                    coverage_issues.append(
                        f"nonsummary.main.{mode}: cell mismatch (missing_in_base={len(diff_res['missing_in_base'])}, missing_in_cand={len(diff_res['missing_in_cand'])})"
                    )
                ns_out["main"][mode] = {
                    "base": _pack_main_arm(r_base, gt_main, b_m, mode),
                    "cand": _pack_main_arm(r_cand, gt_main, c_m, mode),
                    "bootstrap": {
                        "direct": clustered_bootstrap_diff(r_base, r_cand, metric="res", draws=bootstrap_draws, seed=bootstrap_seed),
                        "routed": clustered_bootstrap_diff(r_base, r_cand, metric="res_routed", draws=bootstrap_draws, seed=bootstrap_seed),
                        "by_field_direct": {
                            k: clustered_bootstrap_diff([x for x in r_base if x["key"] == k], [x for x in r_cand if x["key"] == k], metric="res", draws=bootstrap_draws, seed=bootstrap_seed)
                            for k in HUD_KEYS
                        },
                    },
                    "diff": diff_res,
                    "diff_routed": diff_main_rows(r_base, r_cand, metric="res_routed"),
                }

        if gt_xp and (base_nonsummary.get("xp") or cand_nonsummary.get("xp")):
            b_x, c_x = base_nonsummary.get("xp") or {}, cand_nonsummary.get("xp") or {}
            for mode in ("auto", "fixed"):
                xb, xc = score_xp(gt_xp, b_x, mode), score_xp(gt_xp, c_x, mode)
                if not xb["rows"] and not xc["rows"]:
                    continue
                if not xb["rows"] or not xc["rows"]:
                    coverage_issues.append(f"nonsummary.xp.{mode}: missing mode rows (base={len(xb['rows'])}, cand={len(xc['rows'])})")
                    continue
                bk = {(x["sid"], x["scene"], x["key"]) for x in xb["rows"]}
                ck = {(x["sid"], x["scene"], x["key"]) for x in xc["rows"]}
                if bk != ck:
                    coverage_issues.append(f"nonsummary.xp.{mode}: key mismatch (missing_in_base={len(ck - bk)}, missing_in_cand={len(bk - ck)})")
                ns_out["xp"][mode] = {
                    "base": {k: v for k, v in xb.items() if k != "rows"},
                    "cand": {k: v for k, v in xc.items() if k != "rows"},
                    "diffs": diff_xp_scores(xb, xc),
                }

        if gt_other and (base_nonsummary.get("other") or cand_nonsummary.get("other")):
            b_o, c_o = base_nonsummary.get("other") or {}, cand_nonsummary.get("other") or {}
            for mode in ("auto", "fixed"):
                ob = score_other(gt_other, b_o, mode, config_dir=config_dir)
                oc = score_other(gt_other, c_o, mode, config_dir=config_dir)
                if not ob["scene_confusion"] and not oc["scene_confusion"]:
                    continue
                if not ob["scene_confusion"] or not oc["scene_confusion"]:
                    coverage_issues.append(f"nonsummary.other.{mode}: missing mode rows")
                    continue
                b_ev = {r["sid"] for r in gt_other if r["sid"] in b_o and mode in (b_o[r["sid"]].get("measurements") or {})}
                c_ev = {r["sid"] for r in gt_other if r["sid"] in c_o and mode in (c_o[r["sid"]].get("measurements") or {})}
                if b_ev != c_ev:
                    coverage_issues.append(f"nonsummary.other.{mode}: sid mismatch (missing_in_base={len(c_ev - b_ev)}, missing_in_cand={len(b_ev - c_ev)})")
                ns_out["other"][mode] = {
                    "base": {k: v for k, v in ob.items() if k not in ("side_rows", "extra_rows")},
                    "cand": {k: v for k, v in oc.items() if k not in ("side_rows", "extra_rows")},
                    "diffs": diff_other_scores(gt_other, b_o, c_o, ob, oc, mode),
                }

        if not ns_out["main"] and not ns_out["xp"] and not ns_out["other"]:
            coverage_issues.append("nonsummary: 0 scored frames/modes")
        analysis["nonsummary"] = ns_out

    # --- 2. Summary V3 suite ---
    if (base_summary is None) != (cand_summary is None):
        coverage_issues.append("summary: only one arm was provided")
    elif base_summary is not None and cand_summary is not None:
        suites_present.append("summary")
        gt_frames = summary_gt_frames
        if gt_frames is None and summary_gt_path is not None:
            gt_frames = json.loads(Path(summary_gt_path).read_text(encoding="utf-8-sig"))["frames"]
        sb = score_summary_v3(base_summary, gt_frames or [], dataset_version=summary_dataset_version)
        sc = score_summary_v3(cand_summary, gt_frames or [], dataset_version=summary_dataset_version)
        sdiff = diff_summary_v3(sb, sc, dataset_version=summary_dataset_version)
        if not sdiff["coverage_valid"]:
            coverage_issues.append(
                f"summary: cell coverage invalid (base_cells={len(sb['per_cell'])}, cand_cells={len(sc['per_cell'])}, "
                f"missing_in_base={sdiff['missing_in_base_count']}, missing_in_cand={sdiff['missing_in_cand_count']})"
            )
        analysis["summary_v3"] = {
            "base": {k: v for k, v in sb.items() if k != "per_cell"},
            "cand": {k: v for k, v in sc.items() if k != "per_cell"},
            "diff": sdiff,
        }

    # --- 3. Latency suite ---
    if latency_data is not None:
        suites_present.append("latency")
        analysis["latency"] = compare_latency(
            latency_data, base_key=latency_base_key, cand_key=latency_cand_key, cand_lat_data=cand_latency_data
        )

    analysis["meta"]["coverage_valid"] = not coverage_issues
    analysis["verdict"] = _build_verdict(analysis)
    return analysis


# ---------------------------------------------------------------------------
# Artifact serialization (JSON, Markdown, CSVs)
# ---------------------------------------------------------------------------

_MAIN_CSV_HEAD = ("sid", "mode", "field", "is_ranked", "aspect", "lang", "gt_state", "gt_text", "gt_val", "base_val", "base_res")
_MAIN_CSV_TAIL = ("cand_val", "cand_res", "cand_v2_called", "cand_v2_accepted", "cand_v2_text", "cand_v2_conf", "cand_v2_valid_prob", "cand_rapid_called", "cand_rapid_raw")
_MAIN_DIFF_CSV_COLS = ["diff_type", *_MAIN_CSV_HEAD, "base_v2_accepted", *_MAIN_CSV_TAIL]
_MAIN_WRONG_CSV_COLS = ["error_type", *_MAIN_CSV_HEAD, *_MAIN_CSV_TAIL]
_XP_DIFF_CSV_COLS = ["sid", "mode", "scene", "key", "lang", "aspect", "gt_state", "gt", "base_val", "base_direct", "base_routed", "cand_val", "cand_direct", "cand_routed"]
_OTHER_DIFF_CSV_COLS = ["diff_scope", "sid", "mode", "scene", "key", "lang", "gt", "base_val", "base_status", "cand_val", "cand_status"]
_SUMMARY_DIFF_CSV_COLS = [
    "diff_type", "idx", "file", "field", "existence", "condition", "screen_type", "lang", "gt_text", "gt_val",
    "base_val", "base_outcome", "base_is_fadein_exclusion", "base_is_real_redline",
    "cand_val", "cand_outcome", "cand_is_fadein_exclusion", "cand_is_real_redline",
    "cand_v2_used", "cand_v2_text", "cand_v2_conf",
]


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    return path


def _fmt_ci(boot: dict[str, Any]) -> str:
    dp, ci = boot.get("delta_pp"), boot.get("ci95_pp") or [None, None]
    return f"{dp:+.2f} pp [{ci[0]:+.2f}, {ci[1]:+.2f}]" if (dp is not None and ci[0] is not None and ci[1] is not None) else "—"


def render_diff_markdown(analysis: dict[str, Any]) -> str:
    """Render concise Markdown comparison summary covering parity, accuracy, redlines, latency, and diffs."""
    meta = analysis["meta"]
    base_lbl, cand_lbl = meta["base_label"], meta["cand_label"]
    verdict, parity = analysis.get("verdict") or {}, analysis.get("runtime_parity") or {}

    lines: list[str] = [f"# Evo 评测对比报告：`{base_lbl}` vs `{cand_lbl}`", "", "## 结论", "", f"**{verdict.get('headline', '')}**", ""]
    lines.extend(f"- ❌ 无效原因：{reason}" for reason in (verdict.get("invalid_reasons") or []))
    lines.extend(f"- {b}" for b in (verdict.get("bullets") or []))

    status_tag = {"pass": "✅ PASS", "warn": "⚠️ WARN", "critical": "❌ CRITICAL"}.get(parity.get("status", "pass"), "UNKNOWN")
    lines.extend(["", "## 运行环境与权重一致性质检", "", f"- 状态：**{status_tag}**"])
    findings = parity.get("findings") or []
    if not findings:
        lines.append("- RapidOCR ONNX 哈希一致、单线程 `cv_threads=1`、依赖版本与主机一致。")
    else:
        for f in findings:
            icon = {"critical": "❌", "warning": "⚠️", "info": "ℹ️"}.get(f["severity"], "•")
            lines.append(f"- {icon} `[{f['check']}]` {f['message']}")

    bfp, cfp = parity.get("base_fingerprint") or {}, parity.get("cand_fingerprint") or {}
    lines.extend([
        "", f"| 指纹项 | {base_lbl} | {cand_lbl} |", "|---|---|---|",
        f"| Git / EXE 指纹 | `{bfp.get('git_sha') or bfp.get('exe_sha256') or '—'}` | `{cfp.get('git_sha') or cfp.get('exe_sha256') or '—'}` |",
        f"| CRNN 模式 | `{bfp.get('effective_crnn_mode')}` | `{cfp.get('effective_crnn_mode')}` |",
        f"| CRNN 权重 SHA-256 | `{(bfp.get('crnn_model_sha256') or '—')[:16]}` | `{(cfp.get('crnn_model_sha256') or '—')[:16]}` |",
        f"| Python / cv2 / ORT | `{bfp.get('python')}` / `{bfp.get('cv2')}` / `{bfp.get('onnxruntime')}` | `{cfp.get('python')}` / `{cfp.get('cv2')}` / `{cfp.get('onnxruntime')}` |",
        f"| `cv_threads` | `{bfp.get('cv_threads')}` | `{cfp.get('cv_threads')}` |",
    ])

    ns = analysis.get("nonsummary")
    if ns and ns.get("main"):
        lines.extend(["", "## 一、非总结页主集（HUD 6 项）", "", "| 口径 | 版本 | 正确率 | 漏读 / **错写** | 空白误报 | 整图全对 | Δ (95% CI) |", "|---|---|---:|---:|---:|---:|---|"])
        for mode in ("verified", "auto", "recorded"):
            if mode not in ns["main"]:
                continue
            m = ns["main"][mode]
            bd, cd = m["base"]["direct"], m["cand"]["direct"]
            lines.append(f"| `{mode}` | {base_lbl} | {_fmt_pct(bd['acc'])} (`{bd['correct']}/{bd['present']}`) | `{bd['miss']}` / **`{bd['wrong']}`** | `{bd['false']}` | {_fmt_pct(bd['frame_acc'])} (`{bd['all_correct_frames']}/{bd['frames_with_present']}`) | 基线 |")
            lines.append(f"| `{mode}` | **{cand_lbl}** | **{_fmt_pct(cd['acc'])}** (`{cd['correct']}/{cd['present']}`) | `{cd['miss']}` / **`{cd['wrong']}`** | `{cd['false']}` | {_fmt_pct(cd['frame_acc'])} (`{cd['all_correct_frames']}/{cd['frames_with_present']}`) | {_fmt_ci(m['bootstrap']['direct'])} |")

        if "verified" in ns["main"]:
            mv = ns["main"]["verified"]
            lines.extend(["", "### Mode D 逐字段 & 排位/非排位拆解", "", f"| 字段 | {base_lbl} | {cand_lbl} | 95% CI |", "|---|---:|---:|---|"])
            for k in HUD_KEYS:
                bf, cf = mv["base"]["by_field"][k], mv["cand"]["by_field"][k]
                lines.append(f"| `{k}` | {_fmt_pct(bf['acc'])} (`m{bf['miss']}/w{bf['wrong']}`) | {_fmt_pct(cf['acc'])} (`m{cf['miss']}/w{cf['wrong']}`) | {_fmt_ci(mv['bootstrap']['by_field_direct'][k])} |")
            lines.extend(["", f"| 子集 | {base_lbl} | {cand_lbl} |", "|---|---:|---:|"])
            for sub_key, sub_lbl in (("ranked", "排位局"), ("unranked", "非排位局")):
                bs, cs = mv["base"]["ranked_unranked"][sub_key]["summary"], mv["cand"]["ranked_unranked"][sub_key]["summary"]
                lines.append(f"| {sub_lbl} ({cs['frames_with_present']} 局 / {cs['present']} 格) | {_fmt_pct(bs['acc'])} (`m{bs['miss']}/w{bs['wrong']}`, 整图 {bs['all_correct_frames']}/{bs['frames_with_present']}) | {_fmt_pct(cs['acc'])} (`m{cs['miss']}/w{cs['wrong']}`, 整图 {cs['all_correct_frames']}/{cs['frames_with_present']}) |")
            diff_v = mv["diff"]
            lines.append(f"\n- Mode D 退化数：`{len(diff_v['regressions'])}` {diff_v['regression_counts']}；修复/提升数：`{len(diff_v['wins'])}` {diff_v['win_counts']}；候选残余错写/空白误报：`{diff_v['cand_wrong_count']}`")
            if diff_v["regressions"]:
                lines.append("- Top 退化样本（最多 8 条）：")
                lines.extend(f"  - `{it['sid']}` `{it['field']}` [{it['diff_type']}]: GT=`{it['gt_val']}`, {base_lbl}=`{it['base_val']}`, {cand_lbl}=`{it['cand_val']}`" for it in diff_v["regressions"][:8])

    sv = analysis.get("summary_v3")
    if sv:
        b, c, d = sv["base"], sv["cand"], sv["diff"]
        bn, cn = b["summary_excl131"]["clear_normal"], c["summary_excl131"]["clear_normal"]
        bfl, cfl = b["frame_level"], c["frame_level"]
        b_valid, c_valid = bfl.get("excl131_frames", 0), cfl.get("excl131_frames", 0)
        excl_ids = b.get("excluded_frame_ids") or []
        excl_note = f"，剔除 {', '.join(f'#{i}' for i in excl_ids)}" if excl_ids else ""
        frame_hdr = f"{b_valid} 有效局" if b_valid == c_valid else f"基线 {b_valid} / 候选 {c_valid} 有效局"
        lines.extend(["", f"## 二、总结页 V3（{frame_hdr}{excl_note}）", ""])
        if not d.get("coverage_valid"):
            lines.append(f"> ⚠️ 覆盖率不一致或为空（missing_in_base={d['missing_in_base_count']}, missing_in_cand={d['missing_in_cand_count']}），变化列记为 N/A。\n")
        lines.extend([
            f"| 指标 | {base_lbl} | {cand_lbl} | 变化 |", "|---|---:|---:|---:|",
            f"| 清晰无遮挡格 | {_fmt_pct(bn['acc'])} (`{bn['correct']}/{bn['total']}`, 漏{bn['miss']}/错{bn['wrong']}) | {_fmt_pct(cn['acc'])} (`{cn['correct']}/{cn['total']}`, 漏{cn['miss']}/错{cn['wrong']}) | `{_fmt_delta(d['clear_normal_delta'])}` |",
            f"| 整局严格全对 | `{bfl.get('excl131_strict_ok', 0)}/{b_valid}` | `{cfl.get('excl131_strict_ok', 0)}/{c_valid}` | `{_fmt_delta(d['strict_ok_delta'])}` |",
            f"| 原始红线 | `{b['raw_redline_count']}` | `{c['raw_redline_count']}` | `{_fmt_delta(d['raw_redline_delta'])}` |",
            f"| **真实红线**（扣除淡入真值） | **`{b['real_redline_count']}`** | **`{c['real_redline_count']}`** | **`{_fmt_delta(d['real_redline_delta'])}`** |",
            f"| 17 项统计 P50 | {_fmt_ms((b.get('stat_17_fields_only_ms') or {}).get('p50'))} | {_fmt_ms((c.get('stat_17_fields_only_ms') or {}).get('p50'))} | — |",
        ])

    lat = analysis.get("latency")
    if lat and lat.get("suites"):
        lat_heading = "## 三、同机交替延迟对比" if lat.get("same_run") else "## 三、跨跑次延迟参考（非同机交替，不可直接作加速结论）"
        lines.extend(["", lat_heading, "", f"| 套件 | {base_lbl} P50 | {cand_lbl} P50 | Δ P50 | 倍率 | 最大轮间极差 | 可解释 | RapidOCR 调用 |", "|---|---:|---:|---:|---:|---:|:---:|---:|"])
        for sname, sd in lat["suites"].items():
            sp_s = f"{sd['speedup_x']:.2f}×" if sd.get("speedup_x") else "—"
            interp_s = (
                f"⚠️ 不可比 ({', '.join(sd['non_comparable_reasons'])})"
                if not sd["comparable"]
                else (
                    "⚠️ 单轮无极差"
                    if (not sd["interpretable"] and "single_round_no_spread" in sd["non_comparable_reasons"])
                    else ("⚠️ 噪声内" if not sd["interpretable"] else "✅")
                )
            )
            rc_s = f"{sd['base_rapid_calls']} → {sd['cand_rapid_calls']} ({sd['rapid_call_reduction_pct']:+.1f}%)" if sd.get("rapid_call_reduction_pct") is not None else f"{sd.get('base_rapid_calls')} → {sd.get('cand_rapid_calls')}"
            delta_s = f"{sd['delta_p50_ms']:+.2f} ms" if sd.get("delta_p50_ms") is not None else "N/A"
            lines.append(f"| `{sname}` | {_fmt_ms(sd['base_p50_ms'])} | {_fmt_ms(sd['cand_p50_ms'])} | {delta_s} | {sp_s} | {sd['max_spread_ms']:.2f} ms | {interp_s} | {rc_s} |")

    lines.append("")
    return "\n".join(lines)


def write_diff_artifacts(analysis: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Write diff_report.json, diff_report.md, and all per-suite CSV tables to `out_dir`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    json_path = out_path / "diff_report.json"
    json_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    written["diff_report_json"] = json_path

    md_path = out_path / "diff_report.md"
    md_path.write_text(render_diff_markdown(analysis), encoding="utf-8")
    written["diff_report_md"] = md_path

    ns = analysis.get("nonsummary") or {}
    main_ns = ns.get("main") or {}
    for mode in ("verified", "auto"):
        diff_d = (main_ns.get(mode) or {}).get("diff") or {}
        written[f"main_{mode}_regressions_csv"] = _write_csv(out_path / f"main_{mode}_regressions.csv", _MAIN_DIFF_CSV_COLS, diff_d.get("regressions") or [])
        written[f"main_{mode}_wins_csv"] = _write_csv(out_path / f"main_{mode}_wins.csv", _MAIN_DIFF_CSV_COLS, diff_d.get("wins") or [])
        written[f"main_{mode}_cand_wrongs_csv"] = _write_csv(out_path / f"main_{mode}_cand_wrongs.csv", _MAIN_WRONG_CSV_COLS, diff_d.get("cand_wrongs") or [])

    xp_rows = [r for mode in ("auto", "fixed") for r in (((ns.get("xp") or {}).get(mode) or {}).get("diffs") or [])]
    written["xp_diffs_csv"] = _write_csv(out_path / "xp_diffs.csv", _XP_DIFF_CSV_COLS, xp_rows)

    other_rows: list[dict[str, Any]] = []
    for mode in ("auto", "fixed"):
        od = ((ns.get("other") or {}).get(mode) or {}).get("diffs") or {}
        other_rows.extend(od.get("scene_diffs") or [])
        other_rows.extend(od.get("side_diffs") or [])
        other_rows.extend(od.get("extra_in_match_diffs") or [])
    written["other_diffs_csv"] = _write_csv(out_path / "other_diffs.csv", _OTHER_DIFF_CSV_COLS, other_rows)

    sum_diffs = ((analysis.get("summary_v3") or {}).get("diff") or {}).get("all_diffs") or []
    written["summary_v3_diffs_csv"] = _write_csv(out_path / "summary_v3_diffs.csv", _SUMMARY_DIFF_CSV_COLS, sum_diffs)
    return written
