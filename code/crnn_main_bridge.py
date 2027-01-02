"""主链路轻量识别桥接模块 顶层仅依赖标准库 保持冷启动轻量"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

XP_NUMERIC_ROIS: dict[str, tuple[tuple[int, int, int, int], str]] = {
    "xp_rp_shown": ((830, 214, 170, 50), "top"),
    "xp_combat_total": ((486, 570, 116, 40), "bottom"),
    "xp_bonus_total": ((1126, 570, 116, 40), "bottom"),
    "xp_placement_total": ((1766, 570, 116, 40), "bottom"),
}

_TOP_FIELDS = ("squads_left", "rp_delta", "damage", "kills", "assists", "participation")
_KP_ANCHORS = ("skull", "handshake", "participation")
_INT_RE = re.compile(r"^[+-]?\d+$")

_AB_LOG_LOCK = threading.Lock()
_AB_DEDUP: dict[tuple[int, str, str, str, str, str], int] = {}
_AB_CARRIED_SUPPRESSED: dict[tuple[int, str, str], int] = {}
_AB_CROPS_ENABLED = True


def set_ab_crops_enabled(enabled: bool) -> None:
    """设置默认是否保存纯数字差异微裁片"""
    global _AB_CROPS_ENABLED
    _AB_CROPS_ENABLED = bool(enabled)


def is_production_engine(engine: Any) -> bool:
    """仅当传入真实 LazyEngine 实例时返回真 避开单测假函数"""
    if engine is None:
        return False
    ocr_mod = sys.modules.get("ocr")
    if ocr_mod is None:
        if type(engine).__name__ != "LazyEngine":
            return False
        import ocr as ocr_mod
    lazy_cls = getattr(ocr_mod, "LazyEngine", None)
    return lazy_cls is not None and isinstance(engine, lazy_cls)


def effective_main_crnn_mode() -> str:
    """返回主链路原始配置模式"""
    import crnn_runtime

    return crnn_runtime.main_crnn_mode()


def resolve_main_crnn(engine: Any, *, crnn: Any = None) -> tuple[str, Any]:
    """解析主链路模式与共享推理器实例"""
    if crnn is False:
        return ("off", None)
    if crnn is not None:
        import crnn_runtime

        mode = crnn_runtime.main_crnn_mode()
        if mode == "off":
            return ("off", None)
        return ("primary" if mode == "primary_audit" else mode, crnn)
    if not is_production_engine(engine):
        return ("off", None)
    import crnn_runtime

    mode = crnn_runtime.main_crnn_mode()
    if mode == "off":
        return ("off", None)
    inf = crnn_runtime.get_shared_crnn_inferencer()
    if inf is None:
        return ("off", None)
    return ("primary" if mode == "primary_audit" else mode, inf)


def reset_ab_dedup(match_seq: int | None = None) -> None:
    """清空差异日志值对去重状态"""
    with _AB_LOG_LOCK:
        if match_seq is None:
            _AB_DEDUP.clear()
            _AB_CARRIED_SUPPRESSED.clear()
            return
        seq = int(match_seq)
        for key in [k for k in _AB_DEDUP if k[0] == seq]:
            del _AB_DEDUP[key]
        for fkey in [k for k in _AB_CARRIED_SUPPRESSED if k[0] == seq]:
            del _AB_CARRIED_SUPPRESSED[fkey]


def _json_safe(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    return str(value)


def _round_prob(value: float | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return round(num, 4) if math.isfinite(num) else None


def log_crnn_ab_diff(
    scope: str,
    field: str,
    crnn_val: Any,
    crnn_conf: float | None,
    ocr_val: Any,
    ocr_conf: float | None,
    *,
    kind: str | None = None,
    valid_prob: float | None = None,
    reason: str = "",
    bars: str | None = None,
    res: str | None = None,
    lang: str | None = None,
    match_seq: int | None = None,
    crop_bgr: Any = None,
    crop_field: str | None = None,
    crops_dir: Path | None = None,
    ab_crops_enabled: bool | None = None,
) -> bool:
    """按局内值对去重并以单行紧凑格式记录双向差异"""
    import crnn_diagnostics

    diag = crnn_diagnostics.current_diagnostics()
    eff_seq = diag.match_seq if match_seq is None else max(0, int(match_seq))
    s_scope = str(scope)
    s_field = str(field)
    s_reason = str(reason or "")
    key = (eff_seq, s_scope, s_field, repr(crnn_val), repr(ocr_val), s_reason)
    field_key = (eff_seq, s_scope, s_field)
    with _AB_LOG_LOCK:
        if key in _AB_DEDUP:
            _AB_DEDUP[key] += 1
            _AB_CARRIED_SUPPRESSED[field_key] = _AB_DEDUP[key]
            return False
        carried = _AB_CARRIED_SUPPRESSED.get(field_key, 0)

    if kind is None:
        if crnn_val is not None and ocr_val is None:
            eff_kind = "CRNN_ONLY"
        elif crnn_val is None and ocr_val is not None:
            eff_kind = "OCR_ONLY"
        else:
            eff_kind = "DIFF_VAL"
    else:
        eff_kind = str(kind)

    crop_id: str | None = None
    eff_crops_enabled = _AB_CROPS_ENABLED if ab_crops_enabled is None else bool(ab_crops_enabled)
    if crop_bgr is not None and eff_crops_enabled:
        crop_id = crnn_diagnostics.save_ab_crop(
            crop_field or s_field,
            crop_bgr,
            match_seq=eff_seq,
            kind=eff_kind,
            crops_dir=crops_dir,
            enabled=True,
        )

    payload = {
        "kind": eff_kind,
        "scope": s_scope,
        "field": s_field,
        "crnn_val": _json_safe(crnn_val),
        "crnn_conf": _round_prob(crnn_conf),
        "valid_prob": _round_prob(valid_prob),
        "ocr_val": _json_safe(ocr_val),
        "ocr_conf": _round_prob(ocr_conf),
        "reason": s_reason,
        "bars": bars,
        "res": res,
        "lang": lang,
        "match_seq": eff_seq,
        "suppressed": carried,
        "crop_id": crop_id,
    }
    try:
        from evo_log import EVO_LOGI

        EVO_LOGI("crnn_ab", json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    except Exception:
        return False

    with _AB_LOG_LOCK:
        _AB_DEDUP[key] = 0
        if _AB_CARRIED_SUPPRESSED.get(field_key) == carried:
            _AB_CARRIED_SUPPRESSED[field_key] = 0
    diag.note_ab_diff(eff_kind)
    return True


def _parse_int(text: str | None) -> int | None:
    if not text:
        return None
    s = str(text).strip()
    if not _INT_RE.fullmatch(s):
        return None
    return int(s)


def _bounds_for_field(top: dict[str, Any], name: str) -> tuple[int, int]:
    if name in top["fields"]:
        lo, hi = top["fields"][name]["range"]
        return int(lo), int(hi)
    if name == "damage":
        lo, hi = top["damage"]["range"]
        return int(lo), int(hi)
    lo, hi = top["kp_row"]["range"]
    return int(lo), int(hi)


def _crop_custom_hud_fields(
    hud_inst: Any,
    snip: Any,
    top: dict[str, Any],
) -> tuple[dict[str, Any], bool, bool]:
    import hud as hud_mod

    crops: dict[str, Any] = {}
    for name, spec in top["fields"].items():
        if name == "rp_delta":
            continue
        piece = snip.region(spec["roi"]).crop(spec["roi"], upscale=1, gray=False, pad=0)
        if piece.size:
            crops[name] = piece

    dmg_shown = False
    if hud_inst._icon_outline is not None:
        d = top["damage"]
        cell = d["cell"]
        d_snip = snip.region(cell)
        score, x, _ = hud_mod._best_match_region(d_snip.gray(cell), hud_inst._icon_outline)
        if score >= d["min_similarity"]:
            dmg_shown = True
            left = cell[0] + x + d["template_box"][2] + 1
            right = cell[0] + cell[2]
            if right - left >= hud_mod.MIN_DIGIT_WIDTH:
                piece = d_snip.crop([left, cell[1], right - left, cell[3]], upscale=1, gray=False, pad=0)
                if piece.size:
                    crops["damage"] = piece

    row = top["kp_row"]
    icons = hud_inst._kp_icons(snip, row)
    row_shown = any(k in icons for k in hud_mod.KP_ROW)
    if row_shown:
        y, h = row["digits"]
        area_right = row["area"][0] + row["area"][2]
        r_snip = snip.region(row["area"])
        for idx, name in enumerate(hud_mod.KP_ROW):
            if name not in icons:
                continue
            left = icons[name][1] + 1
            right = min(left + row["digit_width"], area_right)
            later = [icons[k][0] for k in hud_mod.KP_ROW[idx + 1 :] if k in icons]
            if later:
                right = min(right, later[0] - row["gap_before_next"])
            if right - left >= hud_mod.MIN_DIGIT_WIDTH:
                piece = r_snip.crop([left, y, right - left, h], upscale=1, gray=False, pad=0)
                if piece.size:
                    crops[name] = piece
    return crops, row_shown, dmg_shown


def read_top_via_crnn(
    hud_inst: Any,
    snip: Any,
    inferencer: Any,
    *,
    out_crops: dict[str, Any] | None = None,
    out_valid_probs: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], set[str], set[str]] | None:
    """用共享推理器批量读取右上角数字 返回数值 置信度 可见集与回退字段集"""
    import crnn_diagnostics

    diag = crnn_diagnostics.current_diagnostics()
    top = hud_inst.cfg["top_right"]
    is_custom = bool(getattr(snip, "custom", False))
    if getattr(snip, "custom_roi", False) or getattr(snip, "regions", None):
        return None
    anchors_hit: dict[str, tuple[int, int, float]] = {}

    if not is_custom:
        import crnn_runtime

        cropper = crnn_runtime.get_canonical_hud_cropper()
        if cropper is None:
            return None
        crops, anchors_hit = cropper.crop_strip_with_anchors(snip.img)
        row_shown = any(a in anchors_hit for a in _KP_ANCHORS)
        dmg_shown = "damage" in anchors_hit
    else:
        crops, row_shown, dmg_shown = _crop_custom_hud_fields(hud_inst, snip, top)

    values: dict[str, Any] = {k: None for k in _TOP_FIELDS}
    scores: dict[str, Any] = {k: None for k in _TOP_FIELDS}
    fallback_fields: set[str] = set()

    batch_fields: list[str] = []
    batch_crops: list[Any] = []
    for name in _TOP_FIELDS:
        if is_custom and name == "rp_delta":
            continue
        piece = crops.get(name)
        if piece is not None and getattr(piece, "size", 0):
            batch_fields.append(name)
            batch_crops.append(piece)

    # 仅在已有锚点命中的局内帧补回退 避免靶场全空帧唤醒旧引擎
    if anchors_hit or (is_custom and crops):
        if "squads_left" not in crops or not getattr(crops.get("squads_left"), "size", 0):
            fallback_fields.add("squads_left")
        if row_shown or dmg_shown:
            for name in ("kills", "assists", "participation", "damage"):
                piece = crops.get(name)
                if piece is None or not getattr(piece, "size", 0):
                    fallback_fields.add(name)

    if batch_crops:
        t0 = time.perf_counter()
        decs = inferencer.infer_crops(batch_crops, fields=batch_fields, width="auto")
        diag.note_attempt(len(batch_crops))
        diag.note_infer_ms((time.perf_counter() - t0) * 1000.0)
        if len(decs) != len(batch_crops):
            fallback_fields.update(batch_fields)
            diag.note_ocr_fallback(len(batch_fields))
        else:
            for name, piece, dec in zip(batch_fields, batch_crops, decs):
                if out_crops is not None:
                    out_crops[name] = piece
                if out_valid_probs is not None:
                    out_valid_probs[name] = float(dec.valid_prob)
                if dec.rejected:
                    diag.note_low_conf()
                    fallback_fields.add(name)
                    diag.note_ocr_fallback()
                    continue
                val = _parse_int(dec.text)
                lo, hi = _bounds_for_field(top, name)
                if val is not None and lo <= val <= hi:
                    values[name] = val
                    scores[name] = dec.confidence
                    diag.note_accepted()
                    if name == "rp_delta" and "rp" in anchors_hit:
                        scores["ranked_rp"] = dec.confidence
                else:
                    fallback_fields.add(name)
                    diag.note_ocr_fallback()

    shown = {k for k in _TOP_FIELDS if values[k] is not None}
    if row_shown:
        shown |= {"kills", "assists", "participation"}
    if dmg_shown:
        shown.add("damage")
    return values, scores, shown, fallback_fields


def read_rp_via_crnn(
    img: Any,
    cfg: dict[str, Any],
    inferencer: Any,
    *,
    out_confs: dict[str, float] | None = None,
    out_crops: dict[str, Any] | None = None,
    out_valid_probs: dict[str, float] | None = None,
) -> tuple[int | None, dict[str, str] | None]:
    """用共享推理器批量读取经验值页四个合计框 并校验代数恒等式"""
    if img is None or getattr(img, "size", 0) == 0:
        return None, None
    import crnn_diagnostics
    import layout
    from replay_vision import summary_gate

    diag = crnn_diagnostics.current_diagnostics()
    fh, fw = img.shape[:2]
    base = cfg["base_resolution"]
    aspect = layout.game_aspect()
    resolved_bars = summary_gate.resolve_effective_bars(img, aspect=aspect, bars=layout.bars() or "auto")
    field_names = list(XP_NUMERIC_ROIS.keys())
    crops: list[Any] = []
    for name in field_names:
        roi, anchor = XP_NUMERIC_ROIS[name]
        x0, y0, x1, y1 = summary_gate.make_safe_mapping(
            img.shape, base, anchor, aspect=aspect, bars=resolved_bars
        ).box(roi)
        x0 = max(0, min(fw, x0))
        y0 = max(0, min(fh, y0))
        x1 = max(x0, min(fw, x1))
        y1 = max(y0, min(fh, y1))
        piece = img[y0:y1, x0:x1]
        if piece.size == 0:
            return None, None
        crops.append(piece)

    t0 = time.perf_counter()
    decs = inferencer.infer_crops(crops, fields=field_names, width="auto")
    diag.note_attempt(len(crops))
    diag.note_infer_ms((time.perf_counter() - t0) * 1000.0)
    if len(decs) != len(field_names):
        diag.note_ocr_fallback(len(field_names))
        return None, None

    if out_crops is not None:
        out_crops["rp_delta"] = crops[0]
    if out_valid_probs is not None:
        out_valid_probs["rp_delta"] = min(float(dec.valid_prob) for dec in decs)

    parsed: dict[str, int] = {}
    for name, dec in zip(field_names, decs):
        if dec.rejected:
            diag.note_low_conf()
            diag.note_ocr_fallback()
            return None, None
        val = _parse_int(dec.text)
        if val is None:
            diag.note_ocr_fallback()
            return None, None
        parsed[name] = val

    rp_shown = parsed["xp_rp_shown"]
    combat = parsed["xp_combat_total"]
    bonus = parsed["xp_bonus_total"]
    placement = parsed["xp_placement_total"]
    if not (-500 <= rp_shown <= 5000) or (combat + bonus + placement != rp_shown):
        diag.note_algebra_fail()
        diag.note_ocr_fallback()
        return None, None

    diag.note_accepted(len(field_names))
    if out_confs is not None:
        conf_map = {name: float(dec.confidence) for name, dec in zip(field_names, decs)}
        out_confs["rp_shown"] = conf_map["xp_rp_shown"]
        out_confs["combat_total"] = conf_map["xp_combat_total"]
        out_confs["bonus_total"] = conf_map["xp_bonus_total"]
        out_confs["placement_total"] = conf_map["xp_placement_total"]
        out_confs["rp_delta"] = min(conf_map.values())

    raw = {
        "rp_shown": "0" if rp_shown == 0 else f"{rp_shown:+d}",
        "combat_total": f"{combat} RP",
        "bonus_total": f"{bonus} RP",
        "placement_total": f"{placement} RP",
    }
    return rp_shown, raw
