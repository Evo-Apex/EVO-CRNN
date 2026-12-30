"""Deterministic lightweight summary-page gating and dynamic top-banner anchoring.

Zero PyTorch dependency, colorblind-safe (gradient outlines + 3D BGR physical contrast),
and sub-millisecond on single-core CPU:
  1. SummaryTopAnchor: dual-template '#' / '第' outline matcher with physical BGR span
     floor and right-edge 2-digit clearance guard (eliminates pure CJK labels, champion
     gold watermarks, and mid-slide #10 -> #1 edge truncation).
  2. has_foreground_signal: pre-batch physical color-distance short-circuit.
  3. teammate_slot_present: 3-band empty teammate slot detector.
  4. TopBannerStillnessGate: live-frame top-banner stillness detector separating instant
     center-card reads from sliding top-banner reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from model.preprocess_crop import _bg_color_dist_plane

from .screen_cropper import (
    SUMMARY_SELF_ROIS,
    TEAMMATE_BASE_FIELDS,
    TEAMMATE_OFFSETS,
    ScreenMapping,
    detect_letterbox_bars,
    parse_aspect,
)

ASSETS_SUMMARY_TEMPLATES_DIR = Path(__file__).resolve().parent / "assets" / "summary_templates"

# 顶栏名次搜索宽带 覆盖静止与右向滑入全路径并容忍轻度纵轴漂移
TOP_BANNER_SEARCH_ROI: tuple[int, int, int, int] = (1350, 110, 560, 154)
TOP_STILL_ROI: tuple[int, int, int, int] = (1360, 120, 540, 120)

# 静止区与滑入安全区基准横坐标边界
STATIONARY_MAX_X: float = 1555.0
MID_SLIDE_MAX_X: float = 1765.0
RIGHT_SAFE_LIMIT_X: float = 1912.0


def _highpass_outline(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 2.0)


def inner_bg_color_span(crop_bgr: np.ndarray) -> float:
    """Compute inner-band 2%-98% RMS color-distance span ignoring top/bottom border stripes."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 4 or crop_bgr.shape[1] < 4:
        return 0.0
    dist = _bg_color_dist_plane(crop_bgr)
    h = dist.shape[0]
    y0 = max(1, h // 5)
    y1 = max(y0 + 1, h - h // 5)
    inner = dist[y0:y1, :]
    return float(np.percentile(inner, 98) - np.percentile(inner, 2))


def has_foreground_signal(crop_bgr: np.ndarray, min_inner_span: float = 26.0) -> bool:
    """Pre-batch physical contrast short-circuit rejecting blank/watermark bars before DNN."""
    return inner_bg_color_span(crop_bgr) >= float(min_inner_span)


def teammate_slot_present(
    img_bgr: np.ndarray,
    slot: str,
    *,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
    min_span: float = 30.0,
) -> bool:
    """Detect whether left/right teammate card has numeric stats via 3-band color span."""
    if slot not in TEAMMATE_OFFSETS:
        return False
    asp = parse_aspect(aspect)
    rbars = detect_letterbox_bars(img_bgr, game_aspect=asp) if bars == "auto" else bars
    m_center = ScreenMapping.create(img_bgr.shape, "center", asp, rbars)
    dx = TEAMMATE_OFFSETS[slot]
    hits = 0
    for base_name in ("summary_kda", "summary_damage", "summary_survival_time"):
        (x, y, rw, rh), _ = SUMMARY_SELF_ROIS[base_name]
        piece = m_center.cut(img_bgr, (x + dx, y, rw, rh))
        if piece.size > 0 and inner_bg_color_span(piece) >= float(min_span):
            hits += 1
    return hits >= 1


@dataclass(frozen=True)
class PlacementAnchorResult:
    status: str
    prefix_kind: str | None
    score: float
    bgr_span: float
    x_base: float
    y_base: float
    crop_bgr: np.ndarray | None
    squad_kills_allowed: bool


class SummaryTopAnchor:
    """Dual-template '#' and '第' outline matcher for colorblind-safe placement anchoring."""

    def __init__(
        self,
        templates_dir: Path | None = None,
        *,
        shrink: float = 0.4,
        min_score: float = 0.56,
        min_bgr_span: float = 48.0,
    ) -> None:
        self.templates_dir = Path(templates_dir or ASSETS_SUMMARY_TEMPLATES_DIR)
        self.shrink = float(shrink)
        self.min_score = float(min_score)
        self.min_bgr_span = float(min_bgr_span)
        self._templates: dict[str, list[tuple[float, np.ndarray, float, float]]] = {}
        for kind in ("hash", "di"):
            p = self.templates_dir / f"prefix_{kind}.png"
            if not p.is_file():
                continue
            gray = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if gray is None or gray.size == 0:
                continue
            variants: list[tuple[float, np.ndarray, float, float]] = []
            for sc in (1.0, 0.85):
                f = self.shrink * sc
                sg = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                variants.append((sc, _highpass_outline(sg), gray.shape[1] * sc, gray.shape[0] * sc))
            self._templates[kind] = variants

    @property
    def available(self) -> bool:
        return bool(self._templates)

    def locate_placement(
        self,
        img_bgr: np.ndarray,
        *,
        aspect: str | float | None = None,
        bars: tuple[float, float, float, float] | str | None = "auto",
        allow_mid_slide: bool = True,
    ) -> PlacementAnchorResult:
        if not self._templates or img_bgr is None or img_bgr.size == 0:
            return PlacementAnchorResult("no_prefix", None, 0.0, 0.0, 0.0, 0.0, None, True)

        asp = parse_aspect(aspect)
        rbars = detect_letterbox_bars(img_bgr, game_aspect=asp) if bars == "auto" else bars
        m_top = ScreenMapping.create(img_bgr.shape, "top", asp, rbars)
        band_raw = m_top.cut(img_bgr, TOP_BANNER_SEARCH_ROI)
        if band_raw.size == 0 or band_raw.shape[0] < 16 or band_raw.shape[1] < 32:
            return PlacementAnchorResult("no_prefix", None, 0.0, 0.0, 0.0, 0.0, None, True)

        bw = max(16, int(round(TOP_BANNER_SEARCH_ROI[2] * self.shrink)))
        bh = max(16, int(round(TOP_BANNER_SEARCH_ROI[3] * self.shrink)))
        small_bgr = cv2.resize(band_raw, (bw, bh), interpolation=cv2.INTER_AREA)
        reg_out = _highpass_outline(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY))

        best: dict | None = None
        # 首轮仅扫基准尺度 命中高分直接早停节省耗时
        for pass_idx in (0, 1):
            if pass_idx == 1 and best is not None and best["score"] >= 0.68:
                break
            for kind, variants in self._templates.items():
                if pass_idx >= len(variants):
                    continue
                sc, tpl_out, tw_full, th_full = variants[pass_idx]
                th, tw = tpl_out.shape[:2]
                if th > reg_out.shape[0] or tw > reg_out.shape[1]:
                    continue
                res = cv2.matchTemplate(reg_out, tpl_out, cv2.TM_CCOEFF_NORMED)
                _, score, _, (mx, my) = cv2.minMaxLoc(res)
                if best is None or float(score) > best["score"]:
                    patch = small_bgr[my : my + th, mx : mx + tw]
                    if patch.size > 0:
                        flat = patch.reshape(-1, 3)
                        bgr_span = float(np.max(np.percentile(flat, 95, axis=0) - np.percentile(flat, 10, axis=0)))
                    else:
                        bgr_span = 0.0
                    best = {
                        "kind": kind,
                        "score": float(score),
                        "bgr_span": bgr_span,
                        "x": TOP_BANNER_SEARCH_ROI[0] + mx / self.shrink,
                        "y": TOP_BANNER_SEARCH_ROI[1] + my / self.shrink,
                        "tw": tw_full,
                        "th": th_full,
                    }

        if best is None or best["score"] < self.min_score or best["bgr_span"] < self.min_bgr_span:
            sc_val = best["score"] if best else 0.0
            sp_val = best["bgr_span"] if best else 0.0
            return PlacementAnchorResult("no_prefix", None, round(sc_val, 4), round(sp_val, 1), 0.0, 0.0, None, True)

        bx, by, tw, th = best["x"], best["y"], best["tw"], best["th"]

        # 右缘截断禁区 防止两位数名次如 10 在右边界被截半误读为冠军 1
        if bx > MID_SLIDE_MAX_X:
            return PlacementAnchorResult(
                "edge_clipped", best["kind"], round(best["score"], 4), round(best["bgr_span"], 1),
                round(bx, 1), round(by, 1), None, False,
            )

        is_mid_slide = bx > STATIONARY_MAX_X
        if is_mid_slide and not allow_mid_slide:
            return PlacementAnchorResult(
                "sliding", best["kind"], round(best["score"], 4), round(best["bgr_span"], 1),
                round(bx, 1), round(by, 1), None, False,
            )

        crop_x = max(0, int(round(bx - 4)))
        crop_y = max(0, int(round(by - 6)))
        # 前缀宽加 92 像素恰好覆盖两位名次并避开右侧小队总击杀纯文字标签
        crop_w = int(round(tw + (88 if best["kind"] == "hash" else 96)))
        crop_h = max(64, int(round(th + 14)))
        if crop_x + crop_w > int(RIGHT_SAFE_LIMIT_X):
            crop_w = max(40, int(RIGHT_SAFE_LIMIT_X) - crop_x)

        if is_mid_slide:
            # 半路救援必须确保前缀右侧留足两位数字安全边距 绝不冒右缘截半风险
            if bx + tw + 86.0 > RIGHT_SAFE_LIMIT_X:
                return PlacementAnchorResult(
                    "edge_clipped", best["kind"], round(best["score"], 4), round(best["bgr_span"], 1),
                    round(bx, 1), round(by, 1), None, False,
                )

        piece = m_top.cut(img_bgr, (crop_x, crop_y, crop_w, crop_h))
        if piece.size == 0 or not has_foreground_signal(piece, min_inner_span=26.0):
            return PlacementAnchorResult(
                "no_prefix", best["kind"], round(best["score"], 4), round(best["bgr_span"], 1),
                round(bx, 1), round(by, 1), None, not is_mid_slide,
            )

        if is_mid_slide and (crop_x + crop_w >= int(RIGHT_SAFE_LIMIT_X) - 10) and piece.shape[1] >= 24:
            # 仅当裁片贴近画面右缘时校验尾列亮度回落 防止第二位数字贴屏幕边界被切半
            digit_span = inner_bg_color_span(piece)
            tail_w = max(4, piece.shape[1] // 14)
            tail_span = inner_bg_color_span(piece[:, -tail_w:])
            if digit_span > 1.0 and tail_span > 0.55 * digit_span:
                return PlacementAnchorResult(
                    "edge_clipped", best["kind"], round(best["score"], 4), round(best["bgr_span"], 1),
                    round(bx, 1), round(by, 1), None, False,
                )

        return PlacementAnchorResult(
            "ok_mid_slide" if is_mid_slide else "ok_stationary",
            best["kind"],
            round(best["score"], 4),
            round(best["bgr_span"], 1),
            round(bx, 1),
            round(by, 1),
            piece,
            squad_kills_allowed=(not is_mid_slide),
        )


class TopBannerStillnessGate:
    """Sub-0.05ms top-banner frame-diff gate separating instant card reads from sliding top fields."""

    def __init__(self, mean_thresh: float = 2.5, p99_thresh: float = 18.0) -> None:
        self.mean_thresh = float(mean_thresh)
        self.p99_thresh = float(p99_thresh)
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None

    def is_still(
        self,
        img_bgr: np.ndarray,
        *,
        aspect: str | float | None = None,
        bars: tuple[float, float, float, float] | str | None = "auto",
    ) -> bool:
        asp = parse_aspect(aspect)
        rbars = detect_letterbox_bars(img_bgr, game_aspect=asp) if bars == "auto" else bars
        m_top = ScreenMapping.create(img_bgr.shape, "top", asp, rbars)
        band = m_top.cut(img_bgr, TOP_STILL_ROI)
        if band.size == 0:
            return False
        small = cv2.resize(band, (135, 30), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return False
        diff = np.abs(gray - self._prev_gray)
        self._prev_gray = gray
        return float(diff.mean()) <= self.mean_thresh and float(np.percentile(diff, 99)) <= self.p99_thresh


def crop_summary_gated(
    img_bgr: np.ndarray,
    *,
    aspect: str | float | None = None,
    bars: tuple[float, float, float, float] | str | None = "auto",
    include_teammates: bool = True,
    skip_fields: Iterable[str] = (),
    allow_mid_slide: bool = True,
    min_inner_span: float = 26.0,
    anchor: SummaryTopAnchor | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Crop summary numeric fields with universal bars, dynamic '#'/'第' anchoring, and blank skipping."""
    asp = parse_aspect(aspect)
    rbars = detect_letterbox_bars(img_bgr, game_aspect=asp) if bars == "auto" else bars
    m_top = ScreenMapping.create(img_bgr.shape, "top", asp, rbars)
    m_center = ScreenMapping.create(img_bgr.shape, "center", asp, rbars)
    skip_set = set(skip_fields)

    crops: dict[str, np.ndarray] = {}
    skipped: dict[str, str] = {}

    # 1. 顶栏名次采用动态前缀模板锚定 同步判定小队总击杀是否处于滑入串框期
    top_anchor = anchor if anchor is not None else SummaryTopAnchor()
    squad_kills_allowed = True
    if "summary_placement" not in skip_set and "placement" not in skip_set:
        if top_anchor.available:
            res = top_anchor.locate_placement(img_bgr, aspect=asp, bars=rbars, allow_mid_slide=allow_mid_slide)
            squad_kills_allowed = res.squad_kills_allowed
            if res.crop_bgr is not None:
                crops["summary_placement"] = res.crop_bgr
            else:
                skipped["summary_placement"] = res.status
        else:
            roi, _ = SUMMARY_SELF_ROIS["summary_placement"]
            piece = m_top.cut(img_bgr, roi)
            if piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
                crops["summary_placement"] = piece
            else:
                skipped["summary_placement"] = "low_contrast"

    # 2. 小队总击杀 仅在顶栏未处于滑入串框期且具备物理前景跨度时放行
    if "summary_squad_kills" not in skip_set and "squad_kills" not in skip_set:
        if not squad_kills_allowed:
            skipped["summary_squad_kills"] = "placement_sliding"
        else:
            roi, _ = SUMMARY_SELF_ROIS["summary_squad_kills"]
            piece = m_top.cut(img_bgr, roi)
            if piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
                crops["summary_squad_kills"] = piece
            else:
                skipped["summary_squad_kills"] = "low_contrast"

    # 3. 自己卡片 5 项数值
    for name in TEAMMATE_BASE_FIELDS:
        short = name.removeprefix("summary_")
        if name in skip_set or short in skip_set:
            skipped[name] = "mode_skipped"
            continue
        roi, _ = SUMMARY_SELF_ROIS[name]
        piece = m_center.cut(img_bgr, roi)
        if piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
            crops[name] = piece
        else:
            skipped[name] = "low_contrast"

    # 4. 左右队友卡片 先以 3 带跨度跳过单双排空槽
    if include_teammates:
        for slot, dx in TEAMMATE_OFFSETS.items():
            if not teammate_slot_present(img_bgr, slot, aspect=asp, bars=rbars):
                for base_name in TEAMMATE_BASE_FIELDS:
                    short = base_name.removeprefix("summary_")
                    skipped[f"summary_{slot}_{short}"] = "empty_teammate_slot"
                continue
            for base_name in TEAMMATE_BASE_FIELDS:
                short = base_name.removeprefix("summary_")
                full_name = f"summary_{slot}_{short}"
                if full_name in skip_set or base_name in skip_set or short in skip_set:
                    skipped[full_name] = "mode_skipped"
                    continue
                (x, y, rw, rh), _ = SUMMARY_SELF_ROIS[base_name]
                piece = m_center.cut(img_bgr, (x + dx, y, rw, rh))
                if piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
                    crops[full_name] = piece
                else:
                    skipped[full_name] = "low_contrast"

    return crops, skipped
