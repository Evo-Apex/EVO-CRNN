"""主链路轻量识别桥接模块 顶层仅依赖标准库 保持冷启动轻量"""

from __future__ import annotations

import re
import sys
import threading
import time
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

_AB_LOG_INTERVAL_SEC = 5.0
_AB_LOG_LOCK = threading.Lock()
_AB_LOG_LAST: dict[tuple[str, str], float] = {}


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


def resolve_main_crnn(engine: Any, *, crnn: Any = None) -> tuple[str, Any]:
    """解析主链路模式与共享推理器实例"""
    if crnn is False:
        return ("off", None)
    if crnn is not None:
        import crnn_runtime

        mode = crnn_runtime.main_crnn_mode()
        return (mode if mode != "off" else "primary", crnn)
    if not is_production_engine(engine):
        return ("off", None)
    import crnn_runtime

    mode = crnn_runtime.main_crnn_mode()
    if mode == "off":
        return ("off", None)
    inf = crnn_runtime.get_shared_crnn_inferencer()
    if inf is None:
        return ("off", None)
    return (mode, inf)


def log_crnn_ab_diff(
    scope: str,
    field: str,
    crnn_val: Any,
    crnn_conf: float | None,
    ocr_val: Any,
    ocr_conf: float | None,
) -> None:
    """按作用域与字段五秒节流记录差异日志"""
    now = time.monotonic()
    key = (str(scope), str(field))
    with _AB_LOG_LOCK:
        prev = _AB_LOG_LAST.get(key)
        if prev is not None and now - prev < _AB_LOG_INTERVAL_SEC:
            return
        _AB_LOG_LAST[key] = now
    try:
        from evo_log import EVO_LOGI

        c_conf = "-" if crnn_conf is None else f"{crnn_conf:.3f}"
        o_conf = "-" if ocr_conf is None else f"{ocr_conf:.3f}"
        EVO_LOGI(
            "crnn_ab",
            f"{scope} {field} crnn={crnn_val}({c_conf}) ocr={ocr_val}({o_conf})",
        )
    except Exception:
        pass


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
) -> tuple[dict[str, Any], dict[str, Any], set[str], set[str]] | None:
    """用共享推理器批量读取右上角数字 返回数值 置信度 可见集与回退字段集"""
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
        decs = inferencer.infer_crops(batch_crops, fields=batch_fields, width=96)
        for name, dec in zip(batch_fields, decs):
            val = None if dec.rejected else _parse_int(dec.text)
            lo, hi = _bounds_for_field(top, name)
            if val is not None and lo <= val <= hi:
                values[name] = val
                scores[name] = dec.confidence
                if name == "rp_delta" and "rp" in anchors_hit:
                    scores["ranked_rp"] = dec.confidence
            else:
                fallback_fields.add(name)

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
) -> tuple[int | None, dict[str, str] | None]:
    """用共享推理器批量读取经验值页四个合计框 并校验代数恒等式"""
    if img is None or getattr(img, "size", 0) == 0:
        return None, None
    import layout
    from replay_vision import summary_gate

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

    decs = inferencer.infer_crops(crops, fields=field_names, width="auto")
    if len(decs) != len(field_names):
        return None, None

    parsed: dict[str, int] = {}
    for name, dec in zip(field_names, decs):
        if dec.rejected:
            return None, None
        val = _parse_int(dec.text)
        if val is None:
            return None, None
        parsed[name] = val

    rp_shown = parsed["xp_rp_shown"]
    combat = parsed["xp_combat_total"]
    bonus = parsed["xp_bonus_total"]
    placement = parsed["xp_placement_total"]
    if not (-500 <= rp_shown <= 5000) or (combat + bonus + placement != rp_shown):
        return None, None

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
