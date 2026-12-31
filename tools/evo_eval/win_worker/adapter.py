"""Single shared Evo/CRNN execution adapter and worker IO utilities.

Shared by accuracy workers (`run_nonsummary.py`, `run_summary.py`) and the alternating
latency benchmark (`latency_worker.py`, `run_latency.py`) so every suite executes the
exact same production pipelines, ROIs, and CRNN fallbacks. Zero non-stdlib imports.
"""

from __future__ import annotations

import base64
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
import csv
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

try:
    from evo_eval.win_worker import constants as _C
except ModuleNotFoundError as _exc:
    if _exc.name not in ("evo_eval", "evo_eval.win_worker"):
        raise
    _WORKER_DIR = str(Path(__file__).resolve().parent)
    if _WORKER_DIR not in sys.path:
        sys.path.insert(0, _WORKER_DIR)
    import constants as _C

RAW_SCHEMA_VERSION = _C.RAW_SCHEMA_VERSION
DEFAULT_SUMMARY_DATASET_VERSION = _C.DEFAULT_SUMMARY_DATASET_VERSION
HUD_KEYS = _C.HUD_KEYS
XP_FIELDS = _C.XP_FIELDS
SUMMARY_FIELD_KEYS = _C.SUMMARY_FIELD_KEYS
SUMMARY_V2_ROIS = _C.SUMMARY_V2_ROIS
XP_V2_ROIS = _C.XP_V2_ROIS
XP_RP_KEYS_4 = _C.XP_RP_KEYS_4


# ---------------------------------------------------------------------------
# Counting OCR wrapper & warmup
# ---------------------------------------------------------------------------

class LazyOcrEngine:
    """Counting wrapper around Evo's `ocr.LazyEngine` (or any callable OCR engine)."""

    def __init__(self, engine: Any):
        self._inner = engine
        self.calls = 0

    @classmethod
    def from_handle(cls, handle: Any, *, warmup: bool = True) -> LazyOcrEngine:
        ocr = handle.ocr
        base_cls = getattr(ocr, "LazyEngine", None)
        params = getattr(ocr, "SMALL_CROP_PARAMS", None)
        if isinstance(base_cls, type):
            class _CountingEvoLazyEngine(base_cls, cls):  # type: ignore[misc,valid-type]
                def __init__(self, *a: Any, **kw: Any) -> None:
                    base_cls.__init__(self, *a, **kw)
                    if not hasattr(self, "calls"):
                        self.calls = 0

                def reset_calls(self) -> None:
                    self.calls = 0

                def __call__(self, img: Any, **kw: Any) -> Any:
                    before = getattr(self, "calls", 0)
                    res = base_cls.__call__(self, img, **kw)
                    if getattr(self, "calls", 0) == before:
                        self.calls = before + 1
                    return res

                def __getattr__(self, name: str) -> Any:
                    raise AttributeError(name)

            eng: LazyOcrEngine = _CountingEvoLazyEngine(params)
        else:
            eng = cls(base_cls(params) if callable(base_cls) else ocr.create_engine(params))
        if warmup:
            _ = eng(handle.np.zeros((32, 64, 3), dtype=handle.np.uint8))
            eng.reset_calls()
        return eng

    def reset_calls(self) -> None:
        self.calls = 0
        if hasattr(self._inner, "calls"):
            self._inner.calls = 0

    def __call__(self, img: Any, **kw: Any) -> Any:
        self.calls += 1
        return self._inner(img, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def warmup_engines(handle: Any, lazy_eng: Any, *, field: str = "damage", v2_width: int = 96) -> None:
    dummy = handle.np.zeros((32, 64, 3), dtype=handle.np.uint8)
    _ = lazy_eng(dummy)
    if hasattr(lazy_eng, "reset_calls"):
        lazy_eng.reset_calls()
    else:
        lazy_eng.calls = 0
    v2_eng = handle.capabilities.get("crnn_v2_engine")
    if v2_eng is not None:
        if hasattr(v2_eng, "infer_one"):
            _ = v2_eng.infer_one(dummy, field, width=v2_width)
        elif hasattr(v2_eng, "infer_crops"):
            _ = v2_eng.infer_crops([dummy], fields=[field], width=v2_width)
        if hasattr(v2_eng, "consume_stats"):
            v2_eng.consume_stats()
    crnn_rt_eng = handle.capabilities.get("crnn_rt_engine")
    if crnn_rt_eng is not None:
        _ = crnn_rt_eng.infer_crops([dummy], fields=[field], width=128)


def should_use_rt_wrapper(handle: Any) -> bool:
    """Return True iff worker-side `crnn_runtime` wrapping is active; never silently downgrades."""
    if handle.crnn_mode not in ("crnn_fusion", "crnn_only") or handle.capabilities.get("live_wires_crnn_runtime"):
        return False
    if handle.capabilities.get("crnn_rt_engine") is None:
        raise RuntimeError(f"crnn_mode={handle.crnn_mode!r} requested, but crnn_rt_engine is not loaded.")
    return True


# ---------------------------------------------------------------------------
# Atomic IO, JSON/parsing, geometry & fixture resolvers
# ---------------------------------------------------------------------------

def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    lines = [json.dumps(rec, ensure_ascii=False, separators=(",", ":")) for rec in records]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buf.getvalue())


def percentile(vals: Sequence[float], p: float, *, ndigits: int = 4) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    return round(s[f] + (s[min(f + 1, len(s) - 1)] - s[f]) * (k - f), ndigits)


def parse_json_or_b64(raw: str) -> Any:
    s = (raw or "").strip()
    if not s:
        return {}
    if s.startswith("b64:"):
        return json.loads(base64.b64decode(s[4:].encode("ascii")).decode("utf-8"))
    if s.startswith("@"):
        return json.loads(Path(s[1:]).read_text(encoding="utf-8"))
    if not s.startswith(("{", "[")) and Path(s).is_file():
        return json.loads(Path(s).read_text(encoding="utf-8"))
    return json.loads(s)


def clean_json_obj(obj: Any) -> Any:
    if hasattr(obj, "tolist") and not isinstance(obj, (bytes, bytearray, str)):
        return clean_json_obj(obj.tolist())
    if hasattr(obj, "item") and callable(obj.item) and not isinstance(obj, (dict, list, tuple)):
        try:
            return clean_json_obj(obj.item())
        except Exception:
            pass
    if isinstance(obj, (list, tuple, set)):
        return [clean_json_obj(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): clean_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return round(obj, 7) if math.isfinite(obj) else None
    return obj


def roi_xywh(box: Any) -> list[int]:
    x, y, x2, y2 = map(int, box)
    return [x, y, x2 - x, y2 - y]


def recorded_aspect(aspect: Any, width: int, height: int) -> float:
    if aspect in ("21:9", "other", "", None):
        return width / height
    m = re.fullmatch(r"(\d+):(\d+)(?:-bars|-stretch)?", str(aspect))
    if m and int(m[2]) and 0.95 <= int(m[1]) / int(m[2]) < 4.0:
        return int(m[1]) / int(m[2])
    return width / height


def ref_bars(row: dict[str, Any]) -> bool | tuple[float, ...] | None:
    if row.get("has_bars") == "N":
        return False
    return tuple(row["bar_ratio"]) if (row.get("has_bars") == "Y" and row.get("bar_ratio")) else None


def dec_to_dict(dec: Any) -> dict[str, Any] | None:
    if dec is None:
        return None
    return {
        "text": getattr(dec, "text", ""),
        "conf": round(float(getattr(dec, "confidence", 0.0)), 5),
        "valid_prob": round(float(getattr(dec, "valid_prob", 0.0)), 5),
        "grammar_ok": bool(getattr(dec, "grammar_ok", False)),
        "grammar_delta": round(float(getattr(dec, "grammar_delta", 0.0)), 5),
        "rejected": bool(getattr(dec, "rejected", True)),
    }


def resolve_first(candidates: Sequence[Path], label: str) -> Path:
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not locate {label}; checked {list(candidates)}")


def resolve_frozen_jsonl(stage: Path, dataset: str) -> Path:
    return resolve_first(
        (
            stage / "non-summary-v2-20261230-2146" / "frozen" / f"{dataset}.jsonl",
            stage / "data" / "non-summary-v2-20261230-2146" / "frozen" / f"{dataset}.jsonl",
            stage / "frozen" / f"{dataset}.jsonl",
        ),
        f"{dataset}.jsonl",
    )


def resolve_ns_image(stage: Path, rel_path: str) -> Path:
    return resolve_first(
        (
            stage / rel_path,
            stage / "data" / rel_path,
            stage / "non-summary-v2-20261230-2146" / rel_path,
            stage / "data" / "non-summary-v2-20261230-2146" / rel_path,
        ),
        rel_path,
    )


def resolve_summary_gt(stage: Path) -> Path:
    return resolve_first(
        (
            stage / "v3-finegrained" / "gt_v3_finegrained.json",
            stage / "data" / "v3-finegrained" / "gt_v3_finegrained.json",
            stage / "gt_v3_finegrained.json",
        ),
        "gt_v3_finegrained.json",
    )


def resolve_summary_img(stage: Path, rel_path: str) -> Path:
    return resolve_first(
        (
            stage / "summary-20261228-2058" / rel_path,
            stage / rel_path,
            stage / "data" / "summary-20261228-2058" / rel_path,
            stage / "data" / rel_path,
        ),
        rel_path,
    )


def _resolve_mod_rois(handle: Any, lookup: Sequence[tuple[str, tuple[str, ...]]], default: dict[str, Any]) -> dict[str, Any]:
    modules = getattr(handle, "modules", {}) or {}
    for mod_name, attrs in lookup:
        mod = modules.get(mod_name)
        if mod is None:
            continue
        for attr in attrs:
            val = getattr(mod, attr, None)
            if isinstance(val, dict) and val:
                return val
    return default


def resolve_xp_rois(handle: Any) -> dict[str, tuple[tuple[int, int, int, int], str]]:
    """Resolve XP CRNN ROIs: target `xp_page` first, then `crnn_v2`/`crnn_runtime`, else `XP_V2_ROIS`."""
    return _resolve_mod_rois(
        handle,
        (("xp_page", ("XP_V2_ROIS", "CRNN_ROIS")), ("crnn_v2", ("XP_V2_ROIS",)), ("crnn_runtime", ("XP_V2_ROIS",))),
        XP_V2_ROIS,
    )


def resolve_summary_rois(handle: Any) -> dict[str, tuple[int, int, int, int]]:
    return _resolve_mod_rois(
        handle,
        (("summary_page", ("SUMMARY_V2_ROIS", "CRNN_ROIS")), ("crnn_v2", ("SUMMARY_V2_ROIS",)), ("crnn_runtime", ("SUMMARY_V2_ROIS",))),
        SUMMARY_V2_ROIS,
    )


# ---------------------------------------------------------------------------
# HUD CRNN runtime helper (single implementation for accuracy & latency)
# ---------------------------------------------------------------------------

def empty_hud_field_trace(roi: list[int] | None = None) -> dict[str, Any]:
    return {
        "value": None, "score": None, "shown": False, "roi": roi, "v2_roi": roi,
        "v2_called": False, "v2_accepted": False, "v2_out_of_range": False,
        "v2_dec": None, "fallback_entered": False, "rapid_called": False,
        "rapid_raw": [], "rapid_scores": [],
    }


def compute_fixed_hud_rois(hud_inst: Any, snip: Any) -> dict[str, list[int] | None]:
    rois: dict[str, list[int] | None] = {k: None for k in HUD_KEYS}
    try:
        top = hud_inst.cfg["top_right"]
        for fname in ("squads_left", "rp_delta"):
            spec_roi = top["fields"][fname]["roi"]
            rois[fname] = roi_xywh(snip.region(spec_roi).map.box(spec_roi))
    except Exception:
        pass
    return rois


def _observe_hud_icon_rois(
    hud_mod: Any, hud_inst: Any, snip: Any, kp_row_names: tuple[str, ...],
    field_rois: dict[str, list[int] | None], field_trace: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], bool]:
    top = hud_inst.cfg["top_right"]
    kp_cfg, dmg_cfg = top["kp_row"], top["damage"]
    min_dw = int(getattr(hud_mod, "MIN_DIGIT_WIDTH", 6))
    icons_obs: dict[str, dict[str, Any]] = {}
    icons_raw: dict[str, Any] = {}
    row_shown = False
    try:
        icons_raw = hud_inst._kp_icons(snip, kp_cfg)
        row_shown = bool(icons_raw and any(k in icons_raw for k in kp_row_names))
        kp_area = kp_cfg["area"]
        for k in kp_row_names:
            icons_obs[k] = {"accepted": k in icons_raw, "score": None, "box": None}
            if row_shown and k in icons_raw:
                left = icons_raw[k][1] + 1
                right = min(left + kp_cfg["digit_width"], kp_area[0] + kp_area[2])
                later = [icons_raw[j][0] for j in kp_row_names[kp_row_names.index(k) + 1 :] if j in icons_raw]
                if later:
                    right = min(right, later[0] - kp_cfg["gap_before_next"])
                dy, dh = kp_cfg["digits"]
                if right - left >= min_dw:
                    px_roi = roi_xywh(snip.region(kp_area).map.box([left, dy, right - left, dh]))
                    field_rois[k] = field_trace[k]["roi"] = field_trace[k]["v2_roi"] = px_roi
    except Exception:
        icons_raw = {}
    try:
        d_cell = dmg_cfg["cell"]
        dmg_gray = snip.region(d_cell).gray(d_cell)
        dmg_tpl = getattr(hud_inst, "_icon_outline", None)
        match_fn = getattr(hud_mod, "_best_match_region", None)
        if dmg_gray.size and dmg_tpl is not None and callable(match_fn):
            dm = match_fn(dmg_gray, dmg_tpl)
            dmg_acc = bool(dm and dm[0] >= dmg_cfg["min_similarity"])
            icons_obs["damage"] = {"accepted": dmg_acc, "score": round(float(dm[0]), 5) if dm else None, "box": None}
            if dmg_acc:
                left = d_cell[0] + dm[1] + dmg_cfg["template_box"][2] + 1
                right = d_cell[0] + d_cell[2]
                if right - left >= min_dw:
                    px_roi = roi_xywh(snip.region(d_cell).map.box([left, d_cell[1], right - left, d_cell[3]]))
                    field_rois["damage"] = field_trace["damage"]["roi"] = field_trace["damage"]["v2_roi"] = px_roi
    except Exception:
        pass
    return icons_obs, icons_raw, row_shown


def _resolve_extract_hud_field_crops(handle: Any) -> Any:
    """Resolve `extract_hud_field_crops`: prefer `replay_crops` over legacy `replay_analysis`."""
    modules = getattr(handle, "modules", {}) or {}
    for mod_name in ("replay_crops", "replay_analysis"):
        mod = modules.get(mod_name)
        fn = getattr(mod, "extract_hud_field_crops", None) if mod is not None else None
        if callable(fn):
            return fn
    return None


def run_hud_crnn_runtime(
    handle: Any,
    hud_inst: Any,
    snip: Any,
    lazy_eng: Any,
    *,
    fusion: bool,
    collect_trace: bool = False,
) -> tuple[dict[str, Any], tuple[int, int]]:
    """Run CRNN-first HUD recognition; returns `(vals_or_trace, (v2_hits, v2_fallbacks))`."""
    crnn_rt_eng = handle.capabilities.get("crnn_rt_engine")
    extract_crops_fn = _resolve_extract_hud_field_crops(handle)
    if crnn_rt_eng is None or extract_crops_fn is None:
        raise RuntimeError(
            f"crnn_mode={handle.crnn_mode!r} requires both crnn_runtime inferencer and "
            "extract_hud_field_crops (from replay_crops or replay_analysis)."
        )

    hud_mod = handle.hud
    top = hud_inst.cfg["top_right"]
    kp_cfg = top["kp_row"]
    kp_row_names = tuple(getattr(hud_mod, "KP_ROW", ("kills", "assists", "participation")))
    ranges = {
        "squads_left": top["fields"]["squads_left"]["range"],
        "rp_delta": top["fields"]["rp_delta"]["range"],
        "kills": kp_cfg["range"],
        "assists": kp_cfg["range"],
        "participation": kp_cfg["range"],
        "damage": top["damage"]["range"],
    }

    field_crops = extract_crops_fn(hud_inst, snip)
    crop_keys = [k for k in HUD_KEYS if k in field_crops and field_crops[k] is not None and field_crops[k].size > 0]
    decs_map = (
        dict(zip(crop_keys, crnn_rt_eng.infer_crops([field_crops[k] for k in crop_keys], fields=crop_keys, width=128)))
        if crop_keys
        else {}
    )

    out_vals: dict[str, int | None] = {k: None for k in HUD_KEYS}
    field_rois: dict[str, list[int] | None] = {}
    field_trace: dict[str, dict[str, Any]] = {}
    icons_obs: dict[str, dict[str, Any]] = {}
    icons_raw: dict[str, Any] | None = None
    row_shown = False

    if collect_trace:
        field_rois = compute_fixed_hud_rois(hud_inst, snip)
        field_trace = {k: empty_hud_field_trace(field_rois[k]) for k in HUD_KEYS}
        icons_obs, icons_raw, row_shown = _observe_hud_icon_rois(hud_mod, hud_inst, snip, kp_row_names, field_rois, field_trace)

    v2_hits = v2_fallbacks = 0
    missing: list[str] = []
    for k in HUD_KEYS:
        dec = decs_map.get(k)
        accepted = out_of_range = False
        c_val: int | None = None
        if dec is not None and not dec.rejected:
            try:
                parsed = int(dec.text)
                lo, hi = ranges[k]
                if lo <= parsed <= hi:
                    c_val, accepted = parsed, True
                else:
                    out_of_range = True
            except ValueError:
                pass
        if accepted:
            out_vals[k] = c_val
            v2_hits += 1
        elif fusion:
            missing.append(k)
            v2_fallbacks += 1
        if collect_trace:
            ft = field_trace[k]
            ft.update(v2_called=(k in decs_map), v2_accepted=accepted, v2_out_of_range=out_of_range, v2_dec=dec_to_dict(dec))
            if accepted:
                ft.update(value=c_val, score=round(float(dec.confidence), 5), shown=True)
            elif fusion:
                ft["fallback_entered"] = True

    rapid_before = lazy_eng.calls if collect_trace else 0
    if fusion and missing:
        if icons_raw is None and any(k in kp_row_names for k in missing):
            icons_raw = hud_inst._kp_icons(snip, kp_cfg)
            row_shown = bool(icons_raw and any(k in icons_raw for k in kp_row_names))
        for k in missing:
            c_k0 = lazy_eng.calls if collect_trace else 0
            val: int | None = None
            sc: float | None = None
            if k in ("squads_left", "rp_delta"):
                if k == "rp_delta" and getattr(snip, "custom", False):
                    continue
                spec = top["fields"][k]
                piece = snip.region(spec["roi"]).crop(spec["roi"], top["upscale"], pad=top["pad"])
                texts = hud_inst._texts(piece)
                val, sc = hud_inst._number_from_texts(texts, spec["pattern"], spec["range"], top)
                if collect_trace:
                    field_trace[k]["rapid_raw"] = [t for t, _ in texts]
                    field_trace[k]["rapid_scores"] = [round(float(s), 5) for _, s in texts]
            elif k in kp_row_names:
                val, sc = hud_inst._kp_number(snip, top, icons_raw, k) if row_shown else (None, None)
            elif k == "damage":
                val, sc, _ = hud_inst._damage(snip, top)
            out_vals[k] = val
            if collect_trace:
                ft = field_trace[k]
                ft.update(
                    value=val,
                    score=(None if sc is None else round(float(sc), 5)),
                    shown=(val is not None),
                    rapid_called=((lazy_eng.calls - c_k0) > 0),
                )

    if not collect_trace:
        return out_vals, (v2_hits, v2_fallbacks)
    trace = {
        "hud_snip": [int(snip.x0), int(snip.y0), int(snip.img.shape[1]), int(snip.img.shape[0])],
        "icons": icons_obs,
        "fields": field_trace,
        "field_rois": field_rois,
        "rapid_calls": int(lazy_eng.calls - rapid_before),
        "v2_hits": v2_hits,
        "v2_fallbacks": v2_fallbacks,
    }
    return trace, (v2_hits, v2_fallbacks)


# ---------------------------------------------------------------------------
# XP CRNN runtime helpers
# ---------------------------------------------------------------------------

def pack_xp_dict(xp_res: dict[str, Any], problems: list[Any], rp_verified: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    raw = xp_res.get("raw") or {}
    pts_pat = cfg["patterns"]["points"]

    def _pts(key: str) -> int | None:
        m = re.match(pts_pat, str(raw.get(key, "")))
        return int(m[1]) if m else None

    return {
        "rp_shown": xp_res.get("rp_shown"),
        "progress": _pts("progress"),
        "rank_progress": xp_res.get("rank_progress"),
        "combat_total": _pts("combat_total"),
        "bonus_total": _pts("bonus_total"),
        "placement_total": _pts("placement_total"),
        "kills": xp_res.get("kills"),
        "assists": xp_res.get("assists"),
        "placement": xp_res.get("placement"),
        "entry_fee": _pts("entry_fee"),
        "rp_delta": xp_res.get("rp_delta"),
        "rp_verified": rp_verified,
        "rank_tier": xp_res.get("rank_tier"),
        "rank_division": xp_res.get("rank_division"),
        "issues_count": len(problems),
        "problems": problems,
        "raw": raw,
    }


def eval_xp_v2_standalone(
    handle: Any, img: Any, cfg: dict[str, Any]
) -> tuple[dict[str, dict[str, Any] | None] | None, dict[str, str]]:
    crnn_rt_eng = handle.capabilities.get("crnn_rt_engine")
    v2_eng = handle.capabilities.get("crnn_v2_engine")
    if crnn_rt_eng is None and v2_eng is None:
        return None, {}
    base = cfg["base_resolution"]
    crops, valid_keys = [], []
    for k, (roi, anchor) in resolve_xp_rois(handle).items():
        cut_img = handle.layout.cut(img, roi, base, anchor)
        if cut_img is not None and cut_img.size:
            crops.append(cut_img)
            valid_keys.append(k)
    if not crops:
        return {}, {}
    if crnn_rt_eng is not None:
        decs = crnn_rt_eng.infer_crops(crops, fields=valid_keys, width=128)
    else:
        if hasattr(v2_eng, "consume_stats"):
            v2_eng.consume_stats()
        decs = (
            v2_eng.infer_crops(crops, fields=valid_keys, width=128)
            if hasattr(v2_eng, "infer_crops")
            else [v2_eng.infer_one(c, k, width=128) for c, k in zip(crops, valid_keys)]
        )
        if hasattr(v2_eng, "consume_stats"):
            v2_eng.consume_stats()
    standalone = {k: dec_to_dict(dec) for k, dec in zip(valid_keys, decs)}
    accepted = {k: str(dec.text) for k, dec in zip(valid_keys, decs) if dec is not None and not getattr(dec, "rejected", True)}
    return standalone, accepted


def _check_xp_rp4(vmap: dict[str, str]) -> tuple[bool, int | None, dict[str, str]]:
    if all(k in vmap for k in XP_RP_KEYS_4):
        try:
            v_sh, v_cb, v_bn, v_pl = (int(vmap[k]) for k in XP_RP_KEYS_4)
            if v_cb + v_bn + v_pl == v_sh:
                return True, v_sh, {
                    "rp_shown": vmap["xp_rp_shown"],
                    "combat_total": f"{vmap['xp_combat_total']} RP",
                    "bonus_total": f"{vmap['xp_bonus_total']} RP",
                    "placement_total": f"{vmap['xp_placement_total']} RP",
                }
        except ValueError:
            pass
    return False, None, {}


def _populate_xp_known(vmap: dict[str, str], cfg: dict[str, Any], *, rp_ok: bool, base_known: dict[str, str]) -> dict[str, str]:
    known = dict(base_known)
    if rp_ok and all(k in vmap for k in ("xp_placement_rank", "xp_placement_pts", "xp_entry_fee")):
        try:
            rk, pp, fe, pt = int(vmap["xp_placement_rank"]), int(vmap["xp_placement_pts"]), int(vmap["xp_entry_fee"]), int(vmap["xp_placement_total"])
            if 1 <= rk <= 20 and pp + fe == pt:
                pref = "第" if "第" in cfg["patterns"]["placement_points"] else "#"
                known["placement"], known["entry_fee"] = f"{pref}{rk} {pp} RP", f"{fe} RP"
        except ValueError:
            pass
    for fname, kc, kp in (("kills", "xp_kills_count", "xp_kills_pts"), ("assists", "xp_assists_count", "xp_assists_pts")):
        if kc in vmap and kp in vmap:
            try:
                ci, pi = int(vmap[kc]), int(vmap[kp])
                if ci >= 0 and pi >= 0:
                    known[fname] = f"{ci} {pi} RP"
            except ValueError:
                pass
    if "xp_progress" in vmap:
        try:
            if int(vmap["xp_progress"]) >= 0:
                known["progress"] = f"{vmap['xp_progress']} RP"
        except ValueError:
            pass
    return known


def run_xp_crnn_runtime(
    handle: Any,
    img: Any,
    cfg: dict[str, Any],
    lazy_eng: Any,
    *,
    prod_chain: bool,
    fusion: bool,
    collect_trace: bool = False,
) -> tuple[Any, tuple[int, int]]:
    """Run CRNN-first XP recognition shared by `run_nonsummary.py` and `latency_worker.py`."""
    crnn_rt_eng = handle.capabilities.get("crnn_rt_engine")
    if crnn_rt_eng is None:
        raise RuntimeError(f"crnn_mode={handle.crnn_mode!r} requires loaded crnn_runtime inferencer.")

    rois_def = resolve_xp_rois(handle)
    xp_page, layout, base = handle.xp_page, handle.layout, cfg["base_resolution"]
    v2_standalone: dict[str, dict[str, Any] | None] = {}
    vmap: dict[str, str] = {}

    def _infer_keys(keys: Iterable[str]) -> None:
        crops, valid = [], []
        for k in keys:
            if k not in rois_def:
                continue
            roi, anc = rois_def[k]
            ci = layout.cut(img, roi, base, anc)
            if ci is not None and ci.size:
                crops.append(ci)
                valid.append(k)
        if crops:
            for k, d in zip(valid, crnn_rt_eng.infer_crops(crops, fields=valid, width=128)):
                if collect_trace:
                    v2_standalone[k] = dec_to_dict(d)
                if not d.rejected:
                    vmap[k] = str(d.text)

    rapid_rp = 0
    if prod_chain:
        _infer_keys(XP_RP_KEYS_4)
        rp_ok, rp_v, rp_known = _check_xp_rp4(vmap)
        if not rp_ok and fusion:
            c0 = lazy_eng.calls
            rp_v, rp_known = xp_page.read_rp(lazy_eng, img, cfg)
            rapid_rp = lazy_eng.calls - c0
        _infer_keys(k for k in rois_def if k not in XP_RP_KEYS_4)
        base_known = dict(rp_known)
    else:
        _infer_keys(rois_def)
        rp_ok, rp_v, rp_known = _check_xp_rp4(vmap)
        base_known = dict(rp_known) if rp_ok else {}

    if not fusion:
        if not collect_trace:
            known = _populate_xp_known(vmap, cfg, rp_ok=rp_ok, base_known=base_known)
            return known, (len(known), 0)

        def _pint(key: str, *, lo: int | None = None, hi: int | None = None) -> int | None:
            if key not in vmap:
                return None
            try:
                v = int(vmap[key])
            except ValueError:
                return None
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                return None
            return v

        pr = _pint("xp_progress", lo=0)
        xp_only = {
            "rp_shown": _pint("xp_rp_shown"), "progress": pr, "rank_progress": pr,
            "combat_total": _pint("xp_combat_total"), "bonus_total": _pint("xp_bonus_total"),
            "placement_total": _pint("xp_placement_total"), "kills": _pint("xp_kills_count", lo=0),
            "assists": _pint("xp_assists_count", lo=0), "placement": _pint("xp_placement_rank", lo=1, hi=20),
            "entry_fee": _pint("xp_entry_fee"), "rp_delta": rp_v, "rp_verified": rp_v,
            "rank_tier": None, "rank_division": None, "issues_count": 0, "problems": [], "raw": dict(vmap),
        }
        return {
            "xp": xp_only, "v2_standalone": v2_standalone, "rapid_calls": 0,
            "rapid_calls_read_xp": 0, "rapid_calls_read_rp": 0, "v2_hits": len(vmap), "v2_fallbacks": 0,
        }, (len(vmap), 0)

    if collect_trace and not prod_chain and not rp_ok:
        c0 = lazy_eng.calls
        rp_v, _ = xp_page.read_rp(lazy_eng, img, cfg)
        rapid_rp = lazy_eng.calls - c0

    known = _populate_xp_known(vmap, cfg, rp_ok=rp_ok, base_known=base_known)
    v2_hits, v2_fallbacks = len(known), max(0, len(XP_FIELDS) - len(known))
    c1 = lazy_eng.calls
    xp_res, xp_probs = xp_page.read_xp(lazy_eng, img, cfg, known=known)
    rapid_xp = lazy_eng.calls - c1
    if not collect_trace:
        return (xp_res, xp_probs), (v2_hits, v2_fallbacks)
    return {
        "xp": pack_xp_dict(xp_res, xp_probs, rp_v, cfg), "v2_standalone": v2_standalone,
        "rapid_calls": int(rapid_xp), "rapid_calls_read_xp": int(rapid_xp),
        "rapid_calls_read_rp": int(rapid_rp), "v2_hits": v2_hits, "v2_fallbacks": v2_fallbacks,
    }, (v2_hits, v2_fallbacks)


# ---------------------------------------------------------------------------
# Summary CRNN context manager & unified execution helpers (fixes P0-3)
# ---------------------------------------------------------------------------

def _supports_kw(fn: Any, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kw in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


@contextmanager
def patch_summary_crnn(
    handle: Any,
    lazy_eng: Any,
    *,
    trace_log: list[dict[str, Any]] | None = None,
    stats_box: list[int] | None = None,
) -> Iterator[None]:
    """Patch BOTH `summary_page.read_field` and `teammates.read_field` cleanly.

    Zero-hook for native `live`/`crnn_v2` when `trace_log=None`. Restores everything in `finally`.
    """
    _ = lazy_eng
    use_rt_wrapper = should_use_rt_wrapper(handle)
    tracing = trace_log is not None
    if not use_rt_wrapper and not tracing:
        yield
        return

    sp, tm, layout = handle.summary_page, handle.teammates, handle.layout
    crnn_rt_eng = handle.capabilities.get("crnn_rt_engine")
    v2_eng = handle.capabilities.get("crnn_v2_engine")
    crnn_only_mode = use_rt_wrapper and (handle.crnn_mode == "crnn_only")
    summary_rois = resolve_summary_rois(handle)

    orig_read_field, orig_tm_read_field = sp.read_field, tm.read_field
    orig_read_field_v2 = getattr(sp, "_read_field_v2", None)
    orig_v2_infer_one = getattr(v2_eng, "infer_one", None) if (tracing and v2_eng is not None and not use_rt_wrapper) else None

    has_roi_ov = _supports_kw(orig_read_field, "roi_overrides")
    has_px_roi = _supports_kw(orig_read_field, "pixel_roi")
    has_strict = _supports_kw(orig_read_field, "strict")
    fv_strict = _supports_kw(sp.field_value, "strict")

    native_v2_event: dict[str, Any] = {}
    native_v2_dec_box: dict[str, Any] = {}

    if callable(orig_v2_infer_one):
        def _obs_v2_infer_one(crop_bgr: Any, field: str, *a: Any, **kw: Any) -> Any:
            t0 = time.perf_counter()
            dec = orig_v2_infer_one(crop_bgr, field, *a, **kw)
            native_v2_dec_box["dec"] = dec
            native_v2_dec_box["ms"] = (time.perf_counter() - t0) * 1000.0
            return dec
        v2_eng.infer_one = _obs_v2_infer_one

    if tracing and (not use_rt_wrapper) and callable(orig_read_field_v2):
        def _obs_native_v2(engine: Any, img: Any, name: str, spec: dict[str, Any], cfg: dict[str, Any], *a: Any, **kw: Any) -> Any:
            native_v2_dec_box.clear()
            t0 = time.perf_counter()
            out = orig_read_field_v2(engine, img, name, spec, cfg, *a, **kw)
            dec = native_v2_dec_box.get("dec")
            native_v2_event.update(
                called=(dec is not None or out is not None),
                used=(out is not None),
                ms=float(native_v2_dec_box.get("ms", (time.perf_counter() - t0) * 1000.0)),
                dec=dec,
            )
            return out
        sp._read_field_v2 = _obs_native_v2

    def _wrapped_read_field(
        engine: Any, img: Any, name: str, spec: dict[str, Any], cfg: dict[str, Any],
        save_crops: bool = False, memo: Any = None, roi_overrides: Any = None,
        *extra_args: Any, pixel_roi: Any = None, strict: bool = False, **extra_kwargs: Any,
    ) -> dict[str, Any]:
        cfg_fields = cfg.get("fields", {})
        dx = (int(spec["roi"][0]) - int(cfg_fields[name]["roi"][0])) if (name in cfg_fields and "roi" in spec and "roi" in cfg_fields[name]) else 0
        rec: dict[str, Any] | None = None
        if tracing:
            role = "team" if name in ("placement", "squad_kills") else ("self" if dx == 0 else ("left" if dx < 0 else "right"))
            rec = {
                "field": f"{role}.{name}", "v2_called": False, "v2_used": False, "v2_ms": 0.0,
                "v2_text": "", "v2_conf": None, "v2_valid_prob": None, "fallback_called": False,
                "rapid_ms": 0.0, "total_ms": 0.0, "final_out": None,
            }

        if use_rt_wrapper and pixel_roi is None and name in summary_rois and not (roi_overrides and name in roi_overrides):
            vx, vy, vw, vh = summary_rois[name]
            raw_bgr = layout.cut(img, (vx + dx, vy, vw, vh), cfg["base_resolution"], spec.get("anchor") or cfg.get("anchor"))
            dec, ms = None, 0.0
            if raw_bgr is not None and raw_bgr.size:
                t0 = time.perf_counter() if tracing else 0.0
                dec = crnn_rt_eng.infer_crops([raw_bgr], fields=[f"summary_{name}"], width=128)[0]
                if tracing and rec is not None:
                    ms = (time.perf_counter() - t0) * 1000.0
                    rec.update(
                        v2_called=True, v2_ms=round(ms, 3), v2_text=getattr(dec, "text", ""),
                        v2_conf=round(float(getattr(dec, "confidence", 0.0)), 5),
                        v2_valid_prob=round(float(getattr(dec, "valid_prob", 0.0)), 5),
                    )
                if not dec.rejected:
                    val = sp.field_value(name, dec.text, spec, cfg, strict=strict) if fv_strict else sp.field_value(name, dec.text, spec, cfg)
                    if val is not None and sp.in_range(val, spec.get("range")):
                        if stats_box is not None:
                            stats_box[0] += 1
                        out = {"name": name, "label": spec["label"], "value": val, "raw": dec.text, "score": float(dec.confidence), "ms": ms, "status": "ok"}
                        if tracing and rec is not None and trace_log is not None:
                            rec.update(v2_used=True, total_ms=round(ms, 3), final_out=out)
                            trace_log.append(rec)
                        return out
            if crnn_only_mode:
                out = {
                    "name": name, "label": spec["label"], "value": None,
                    "raw": getattr(dec, "text", "") if dec is not None else "",
                    "score": float(getattr(dec, "confidence", 0.0)) if dec is not None else None,
                    "ms": ms, "status": "not_found",
                }
                if tracing and rec is not None and trace_log is not None:
                    rec.update(total_ms=round(ms, 3), final_out=out)
                    trace_log.append(rec)
                return out

        if use_rt_wrapper and stats_box is not None:
            stats_box[1] += 1
        if tracing:
            native_v2_event.clear()
        t1 = time.perf_counter() if tracing else 0.0
        call_args: list[Any] = [engine, img, name, spec, cfg, save_crops, memo]
        if has_roi_ov or extra_args:
            call_args.append(roi_overrides)
        if extra_args:
            call_args.extend(extra_args)
        call_kw: dict[str, Any] = dict(extra_kwargs)
        if has_px_roi and pixel_roi is not None:
            call_kw["pixel_roi"] = pixel_roi
        if has_strict and strict:
            call_kw["strict"] = strict
        out = orig_read_field(*call_args, **call_kw)
        if tracing and rec is not None and trace_log is not None:
            elapsed_ms = (time.perf_counter() - t1) * 1000.0
            if (not use_rt_wrapper) and native_v2_event.get("called"):
                dec_n = native_v2_event.get("dec")
                rec.update(v2_called=True, v2_used=bool(native_v2_event.get("used")), v2_ms=round(float(native_v2_event.get("ms", 0.0)), 3))
                if dec_n is not None:
                    rec.update(
                        v2_text=getattr(dec_n, "text", ""),
                        v2_conf=round(float(getattr(dec_n, "confidence", 0.0)), 5),
                        v2_valid_prob=round(float(getattr(dec_n, "valid_prob", 0.0)), 5),
                    )
                if not rec["v2_used"]:
                    rec.update(fallback_called=True, rapid_ms=round(max(0.0, elapsed_ms - rec["v2_ms"]), 3))
            else:
                rec.update(fallback_called=True, rapid_ms=round(elapsed_ms, 3))
            rec["total_ms"] = round(rec["v2_ms"] + rec["rapid_ms"] if use_rt_wrapper else elapsed_ms, 3)
            rec["final_out"] = out
            trace_log.append(rec)
        return out

    sp.read_field = _wrapped_read_field
    tm.read_field = _wrapped_read_field
    try:
        yield
    finally:
        sp.read_field = orig_read_field
        tm.read_field = orig_tm_read_field
        if orig_read_field_v2 is not None:
            sp._read_field_v2 = orig_read_field_v2
        if callable(orig_v2_infer_one):
            v2_eng.infer_one = orig_v2_infer_one


def run_summary_full_frame(
    handle: Any, lazy_eng: Any, im: Any, cfg_used: dict[str, Any]
) -> tuple[dict[str, Any], list[Any], bool, str | None, tuple[str, ...], dict[str, Any], list[dict[str, Any]]]:
    """Execute the exact production Summary pipeline (identical across all arms)."""
    sp, tm = handle.summary_page, handle.teammates
    results, problems = sp.read_summary(lazy_eng, im, cfg_used)
    champ = sp.is_champion(lazy_eng, im, cfg_used)
    mode = sp.detect_mode(lazy_eng, im, cfg_used)
    skip = sp.skip_fields(cfg_used, mode)
    match = sp.summary_to_match(results, problems, None, mode=mode, skip=skip)
    mates = tm.read_teammates(lazy_eng, im, cfg_used, mode)
    return results, problems, champ, mode, skip, match, mates


def summary_stat17_specs(cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    fields_cfg = cfg["fields"]
    items: list[tuple[str, dict[str, Any]]] = [
        (name, fields_cfg[name])
        for name in ("placement", "squad_kills", "kda", "damage", "survival_time", "revives", "respawns")
    ]
    offsets = cfg.get("teammates", {}).get("offsets", {})
    for slot in ("left", "right"):
        dx = int(offsets.get(slot, 0))
        for name in ("kda", "damage", "survival_time", "revives", "respawns"):
            ox, oy, ow, oh = fields_cfg[name]["roi"]
            items.append((name, {**fields_cfg[name], "roi": [ox + dx, oy, ow, oh]}))
    return items


def run_summary_stat17_frame(
    handle: Any, lazy_eng: Any, im: Any, cfg_used: dict[str, Any], specs: Sequence[tuple[Any, ...]]
) -> list[dict[str, Any]]:
    sp = handle.summary_page
    return [sp.read_field(lazy_eng, im, item[0], item[1], cfg_used, False) for item in specs]


def extract_persisted_summary(entry_page: str | None, match: dict[str, Any], mates: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {k: None for k in SUMMARY_FIELD_KEYS}
    if entry_page != "summary":
        return out
    out["team.placement"], out["team.squad_kills"] = match.get("placement"), match.get("squad_kills")
    out["self.kda"] = [match["kills"], match["assists"], match["knockdowns"]] if match.get("kills") is not None else None
    for f in ("damage", "survival_time", "revives", "respawns"):
        out[f"self.{f}"] = match.get(f)
    for who in ("left", "right"):
        mate = next((m for m in mates if m.get("slot") == who), {})
        out[f"{who}.kda"] = [mate["kills"], mate["assists"], mate["knockdowns"]] if mate.get("kills") is not None else None
        for f in ("damage", "survival_time", "revives", "respawns"):
            out[f"{who}.{f}"] = mate.get(f)
    return out
