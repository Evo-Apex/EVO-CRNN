"""赛后总结页与经验值页轻量推理桥接 顶层仅依赖标准库"""

from __future__ import annotations

import re
import time
from typing import Any

_INT_RE = re.compile(r"^[+-]?\d+$")
_SUPPRESSED_REASONS = frozenset(("edge_clipped", "sliding", "placement_sliding", "low_contrast"))
_SUMMARY_MIN_CONF = 0.90
_SUMMARY_FIELDS = ("placement", "squad_kills", "kda", "damage", "survival_time", "revives", "respawns")
_XP_FIELD_ROIS: dict[str, tuple[str, ...]] = {
    "rp_shown": ("xp_rp_shown",),
    "combat_total": ("xp_combat_total",),
    "bonus_total": ("xp_bonus_total",),
    "placement_total": ("xp_placement_total",),
    "kills": ("xp_kills_count", "xp_kills_pts"),
    "assists": ("xp_assists_count", "xp_assists_pts"),
    "placement": ("xp_placement_rank", "xp_placement_pts"),
    "entry_fee": ("xp_entry_fee",),
    "progress": ("xp_progress",),
}
_XP_TOTAL_KEYS = ("combat_total", "bonus_total", "placement_total")
_NO_PREFIX_FALLBACK_LIMIT = 3


def _parse_int(text: str | None) -> int | None:
    if not text:
        return None
    s = str(text).strip()
    return int(s) if _INT_RE.fullmatch(s) else None


def _empty_summary_result(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "label": spec["label"], "value": None, "raw": "", "score": None, "ms": 0.0, "status": "not_found"}


def _is_s31_progress_layout(next_rank_text: str, cfg: dict[str, Any]) -> bool:
    if not next_rank_text:
        return False
    old_pat = (cfg.get("fields", {}).get("progress") or {}).get("old_layout")
    if old_pat and re.search(old_pat, next_rank_text.replace(" ", "")):
        return False
    if "▶" in next_rank_text:
        return True
    import xp_page

    return xp_page.remaining_rp(next_rank_text) is not None


def _parse_known_points(known: dict[str, str], name: str, points_pat: str) -> int | None:
    raw = known.get(name)
    if not raw:
        return None
    if name == "rp_shown":
        return _parse_int(raw)
    m = re.match(points_pat, raw)
    return int(m[1]) if m else None


def set_summary_min_conf(val: float) -> float:
    """动态更新总结页识别置信度门槛"""
    global _SUMMARY_MIN_CONF
    if not isinstance(val, bool):
        num = float(val)
        if 0.0 <= num <= 1.0:
            _SUMMARY_MIN_CONF = num
    return _SUMMARY_MIN_CONF


def read_summary_via_crnn(
    img: Any,
    cfg: dict[str, Any],
    inferencer: Any,
    *,
    memo: dict[str, Any] | None = None,
    out_crops: dict[str, Any] | None = None,
    out_valid_probs: dict[str, float] | None = None,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """批量识别总结页七项数值 返回已定结果与需回退字段集合"""
    fields_cfg = cfg["fields"]
    if img is None or getattr(img, "size", 0) == 0 or inferencer is None:
        return {}, set(fields_cfg)
    import crnn_diagnostics
    import layout
    import summary_page
    from replay_vision import summary_gate

    diag = crnn_diagnostics.current_diagnostics()
    aspect = layout.game_aspect()
    resolved_bars = summary_gate.resolve_effective_bars(img, aspect=aspect)
    crops, skipped = summary_gate.crop_summary_gated(
        img, aspect=aspect, bars=resolved_bars, include_teammates=False,
        anchor=summary_gate.get_shared_summary_top_anchor(),
    )
    partial_results: dict[str, dict[str, Any]] = {}
    fallback_fields: set[str] = set()
    batch_names: list[str] = []
    batch_crnn_names: list[str] = []
    batch_crops: list[Any] = []
    unchanged_rule = cfg.get("unchanged")

    for name, spec in fields_cfg.items():
        if name not in _SUMMARY_FIELDS:
            fallback_fields.add(name)
            continue
        crnn_name = f"summary_{name}"
        piece = crops.get(crnn_name)
        if piece is not None:
            if out_crops is not None:
                out_crops[name] = piece
            memo_key = f"_crnn_sum_{name}"
            before = memo.get(memo_key) if memo is not None else None
            if before is not None and unchanged_rule is not None and summary_page.same_piece(before[0], piece, unchanged_rule):
                reused = {**before[1], "ms": 0.0, "reused": True}
                partial_results[name] = reused
                if name == "placement" and memo is not None and reused.get("status") == "ok":
                    memo["_crnn_no_prefix"] = 0
                continue
            batch_names.append(name)
            batch_crnn_names.append(crnn_name)
            batch_crops.append(piece)
            continue
        reason = skipped.get(crnn_name)
        if reason:
            diag.note_gate_skipped(reason)
        if reason in _SUPPRESSED_REASONS:
            partial_results[name] = _empty_summary_result(name, spec)
        elif reason == "no_prefix" and name == "placement":
            if memo is None:
                fallback_fields.add("placement")
                diag.note_ocr_fallback()
            else:
                cnt = int(memo.get("_crnn_no_prefix", 0)) + 1
                memo["_crnn_no_prefix"] = cnt
                if cnt < _NO_PREFIX_FALLBACK_LIMIT:
                    partial_results["placement"] = _empty_summary_result("placement", spec)
                else:
                    fallback_fields.add("placement")
                    diag.note_ocr_fallback()
        else:
            fallback_fields.add(name)
            diag.note_ocr_fallback()

    if batch_crops:
        t0 = time.perf_counter()
        decs = inferencer.infer_crops(batch_crops, fields=batch_crnn_names, width="auto", min_conf=_SUMMARY_MIN_CONF)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_ms = total_ms / len(batch_crops)
        diag.note_attempt(len(batch_crops))
        diag.note_infer_ms(total_ms)
        if len(decs) != len(batch_crops):
            fallback_fields.update(batch_names)
            diag.note_ocr_fallback(len(batch_names))
        else:
            for name, piece, dec in zip(batch_names, batch_crops, decs):
                if out_valid_probs is not None:
                    out_valid_probs[name] = float(dec.valid_prob)
                spec = fields_cfg[name]
                if dec.rejected or float(dec.confidence) < _SUMMARY_MIN_CONF:
                    diag.note_low_conf()
                    fallback_fields.add(name)
                    diag.note_ocr_fallback()
                    continue
                val = summary_page.field_value(name, dec.text, spec, cfg, strict=True)
                if val is None or not summary_page.in_range(val, spec.get("range")):
                    fallback_fields.add(name)
                    diag.note_ocr_fallback()
                    continue
                diag.note_accepted()
                out = {"name": name, "label": spec["label"], "value": val, "raw": dec.text,
                       "score": float(dec.confidence), "ms": per_ms, "status": "ok"}
                partial_results[name] = out
                if memo is not None:
                    memo[f"_crnn_sum_{name}"] = (piece.copy() if piece is not None else None, out)
                    if name == "placement":
                        memo["_crnn_no_prefix"] = 0
    return partial_results, fallback_fields


def read_teammates_numeric_via_crnn(
    img: Any,
    cfg: dict[str, Any],
    inferencer: Any,
    *,
    skip: tuple[str, ...] | list[str] | set[str] = (),
    out_confs: dict[str, dict[str, float]] | None = None,
    out_crops: dict[str, dict[str, Any]] | None = None,
    out_valid_probs: dict[str, dict[str, float]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, set[str]], set[str]]:
    """批量识别左右队友卡片数值 返回槽位值 回退项与空槽位集合"""
    import crnn_diagnostics
    import layout
    import summary_page
    from replay_vision import summary_gate

    diag = crnn_diagnostics.current_diagnostics()
    slots = tuple(summary_gate.TEAMMATE_OFFSETS.keys())
    values_by_slot: dict[str, dict[str, Any]] = {slot: {} for slot in slots}
    fallback_by_slot: dict[str, set[str]] = {slot: set() for slot in slots}
    empty_slots: set[str] = set()
    skip_set = set(skip)
    tm_fields = [f for f in cfg.get("teammates", {}).get("fields", ()) if f in cfg["fields"] and f not in skip_set]
    if img is None or getattr(img, "size", 0) == 0 or inferencer is None or not tm_fields:
        return values_by_slot, fallback_by_slot, empty_slots
    aspect = layout.game_aspect()
    resolved_bars = summary_gate.resolve_effective_bars(img, aspect=aspect, bars=layout.bars() or "auto")
    crops, skipped = summary_gate.crop_teammates_gated(img, aspect=aspect, bars=resolved_bars, skip_fields=skip_set)
    for slot in slots:
        if all(skipped.get(f"summary_{slot}_{name}") == "empty_teammate_slot" for name in tm_fields):
            empty_slots.add(slot)
            diag.note_gate_skipped("empty_teammate_slot")
    batch_meta: list[tuple[str, str]] = []
    batch_crnn_names: list[str] = []
    batch_crops: list[Any] = []
    for slot in slots:
        if slot in empty_slots:
            continue
        for name in tm_fields:
            crnn_name = f"summary_{slot}_{name}"
            piece = crops.get(crnn_name)
            if piece is not None:
                if out_crops is not None:
                    out_crops.setdefault(slot, {})[name] = piece
                batch_meta.append((slot, name))
                batch_crnn_names.append(crnn_name)
                batch_crops.append(piece)
            else:
                reason = skipped.get(crnn_name)
                if reason:
                    diag.note_gate_skipped(reason)
                if reason in ("low_contrast", "occluded_overlay", "no_prefix"):
                    fallback_by_slot[slot].add(name)
                    diag.note_ocr_fallback()
    if batch_crops:
        t0 = time.perf_counter()
        decs = inferencer.infer_crops(batch_crops, fields=batch_crnn_names, width="auto", min_conf=_SUMMARY_MIN_CONF)
        diag.note_attempt(len(batch_crops))
        diag.note_infer_ms((time.perf_counter() - t0) * 1000.0)
        if len(decs) != len(batch_crops):
            for slot, name in batch_meta:
                fallback_by_slot[slot].add(name)
            diag.note_ocr_fallback(len(batch_meta))
        else:
            for (slot, name), dec in zip(batch_meta, decs):
                if out_valid_probs is not None:
                    out_valid_probs.setdefault(slot, {})[name] = float(dec.valid_prob)
                spec = cfg["fields"][name]
                if dec.rejected or float(dec.confidence) < _SUMMARY_MIN_CONF:
                    diag.note_low_conf()
                    fallback_by_slot[slot].add(name)
                    diag.note_ocr_fallback()
                    continue
                val = summary_page.field_value(name, dec.text, spec, cfg, strict=True)
                if val is not None and summary_page.in_range(val, spec.get("range")):
                    values_by_slot[slot][name] = val
                    diag.note_accepted()
                    if out_confs is not None:
                        out_confs.setdefault(slot, {})[name] = float(dec.confidence)
                else:
                    fallback_by_slot[slot].add(name)
                    diag.note_ocr_fallback()
    return values_by_slot, fallback_by_slot, empty_slots


def read_xp_details_via_crnn(
    img: Any,
    cfg: dict[str, Any],
    inferencer: Any,
    *,
    known: dict[str, str] | None = None,
    next_rank_text: str = "",
    out_confs: dict[str, float] | None = None,
    out_crops: dict[str, Any] | None = None,
    out_valid_probs: dict[str, float] | None = None,
) -> dict[str, str]:
    """批量识别经验值页明细数字并执行双代数锁校验"""
    if img is None or getattr(img, "size", 0) == 0 or inferencer is None:
        return {}
    import crnn_diagnostics
    import layout
    from replay_vision import summary_gate

    diag = crnn_diagnostics.current_diagnostics()
    known_map = known or {}
    needed_roi_names: list[str] = []
    for field_name, roi_names in _XP_FIELD_ROIS.items():
        if field_name in known_map:
            continue
        if field_name == "progress" and not _is_s31_progress_layout(next_rank_text, cfg):
            continue
        needed_roi_names.extend(roi_names)
    if not needed_roi_names:
        return {}
    fh, fw = img.shape[:2]
    base = cfg["base_resolution"]
    aspect = layout.game_aspect()
    resolved_bars = summary_gate.resolve_effective_bars(img, aspect=aspect, bars=layout.bars() or "auto")
    m_top = summary_gate.make_safe_mapping(img.shape, base, "top", aspect=aspect, bars=resolved_bars)
    m_bottom = summary_gate.make_safe_mapping(img.shape, base, "bottom", aspect=aspect, bars=resolved_bars)
    batch_names: list[str] = []
    batch_crops: list[Any] = []
    for roi_name in needed_roi_names:
        roi, anchor = summary_gate.XP_NUMERIC_ROIS[roi_name]
        x0, y0, x1, y1 = (m_top if anchor == "top" else m_bottom).box(roi)
        x0, x1 = max(0, min(fw, x0)), max(0, min(fw, x1))
        y0, y1 = max(0, min(fh, y0)), max(0, min(fh, y1))
        piece = img[y0:max(y0, y1), x0:max(x0, x1)]
        if piece.size:
            batch_names.append(roi_name)
            batch_crops.append(piece)
    if not batch_crops:
        return {}
    t0 = time.perf_counter()
    decs = inferencer.infer_crops(batch_crops, fields=batch_names, width="auto")
    diag.note_attempt(len(batch_crops))
    diag.note_infer_ms((time.perf_counter() - t0) * 1000.0)
    if len(decs) != len(batch_crops):
        diag.note_ocr_fallback(len(batch_names))
        return {}
    roi_crops = dict(zip(batch_names, batch_crops))
    roi_vprobs = {roi_name: float(dec.valid_prob) for roi_name, dec in zip(batch_names, decs)}
    parsed: dict[str, int] = {}
    roi_confs: dict[str, float] = {}
    for roi_name, dec in zip(batch_names, decs):
        if dec.rejected:
            diag.note_low_conf()
            continue
        val = _parse_int(dec.text)
        if val is not None:
            parsed[roi_name] = val
            roi_confs[roi_name] = float(dec.confidence)
    patterns = cfg["patterns"]
    points_pat = patterns["points"]
    # 第一重代数锁 校验顶部数字等于三项合计之和
    new_totals = {
        key: v for key in ("rp_shown", *_XP_TOTAL_KEYS)
        if (v := parsed.get(f"xp_{key}")) is not None and -500 <= v <= 5000
    }
    eff_totals = {
        key: new_totals[key] if key in new_totals else _parse_known_points(known_map, key, points_pat)
        for key in ("rp_shown", *_XP_TOTAL_KEYS)
    }
    if all(eff_totals[key] is not None for key in ("rp_shown", *_XP_TOTAL_KEYS)):
        if eff_totals["combat_total"] + eff_totals["bonus_total"] + eff_totals["placement_total"] != eff_totals["rp_shown"]:
            diag.note_algebra_fail()
            new_totals.clear()
            eff_totals = {key: _parse_known_points(known_map, key, points_pat) for key in ("rp_shown", *_XP_TOTAL_KEYS)}
    # 第二重代数锁 校验定级名次 分数与参赛花费
    rank, p_pts, fee = parsed.get("xp_placement_rank"), parsed.get("xp_placement_pts"), parsed.get("xp_entry_fee")
    if fee is not None and not (-200 <= fee <= 0):
        fee = None
    placement_pair = (rank, p_pts) if rank is not None and p_pts is not None and 1 <= rank <= 20 and 0 <= p_pts <= 1000 else None
    pt_total = eff_totals["placement_total"]
    eff_fee = fee if fee is not None else _parse_known_points(known_map, "entry_fee", points_pat)
    pts_for_lock = p_pts if p_pts is not None and 0 <= p_pts <= 1000 else None
    if pt_total is not None and pts_for_lock is not None and eff_fee is not None and pts_for_lock + eff_fee != pt_total:
        diag.note_algebra_fail()
        placement_pair, fee = None, None
    # 组装并核对各字段正则兼容三语配置
    candidates: dict[str, tuple[str, str]] = {}
    if "rp_shown" in new_totals:
        v = new_totals["rp_shown"]
        candidates["rp_shown"] = ("0" if v == 0 else f"{v:+d}", r"^[+-]?\d+$")
    for key in _XP_TOTAL_KEYS:
        if key in new_totals:
            candidates[key] = (f"{new_totals[key]} RP", points_pat)
    if fee is not None:
        candidates["entry_fee"] = (f"{fee} RP", points_pat)
    if placement_pair is not None:
        prefix = "第" if str(patterns["placement_points"]).lstrip().startswith("第") else "#"
        candidates["placement"] = (f"{prefix}{placement_pair[0]} {placement_pair[1]} RP", patterns["placement_points"])
    for key in ("kills", "assists"):
        kc, kp = parsed.get(f"xp_{key}_count"), parsed.get(f"xp_{key}_pts")
        if kc is not None and kp is not None and 0 <= kc <= 60 and 0 <= kp <= 2000:
            if (kc == 0 and kp == 0) or (kc > 0 and kp <= kc * 60):
                candidates[key] = (f"{kc} {kp} RP", patterns["count_points"])
    prog = parsed.get("xp_progress")
    if prog is not None and 0 <= prog <= 5000:
        candidates["progress"] = (f"{prog} RP", points_pat)
    accepted = {key: text for key, (text, pat) in candidates.items() if re.match(pat, text)}
    diag.note_accepted(len(accepted))
    if out_crops is not None:
        for field_name, roi_names in _XP_FIELD_ROIS.items():
            if len(roi_names) == 1 and roi_names[0] in roi_crops:
                out_crops[field_name] = roi_crops[roi_names[0]]
    if out_valid_probs is not None:
        for field_name, roi_names in _XP_FIELD_ROIS.items():
            vps = [roi_vprobs[r] for r in roi_names if r in roi_vprobs]
            if vps:
                out_valid_probs[field_name] = min(vps)
    if out_confs is not None:
        for key in accepted:
            confs = [roi_confs[r] for r in _XP_FIELD_ROIS[key] if r in roi_confs]
            if confs:
                out_confs[key] = min(confs)
    return accepted
