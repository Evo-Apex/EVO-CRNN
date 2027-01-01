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


DEFAULT_MIN_INNER_SPAN: float = 18.0


def _highpass_outline(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 2.0)


def _match_template_guarded(
    reg_out: np.ndarray,
    tpl_out: np.ndarray,
    *,
    min_var: float = 1.5 ** 2,
) -> np.ndarray:
    """Normalized template matching with local variance guard suppressing flat regions."""
    res = cv2.matchTemplate(reg_out, tpl_out, cv2.TM_CCOEFF_NORMED)
    th, tw = tpl_out.shape[:2]
    rh, rw = res.shape[:2]
    reg_f = reg_out.astype(np.float64, copy=False)
    m1 = cv2.boxFilter(
        reg_f, cv2.CV_64F, (tw, th), anchor=(0, 0), normalize=True, borderType=cv2.BORDER_CONSTANT
    )
    m2 = cv2.boxFilter(
        reg_f * reg_f,
        cv2.CV_64F,
        (tw, th),
        anchor=(0, 0),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )
    var = m2[:rh, :rw] - m1[:rh, :rw] ** 2
    res[var < float(min_var)] = -1.0
    return res


def _neutralize_banner_border_stripes(piece_bgr: np.ndarray) -> np.ndarray:
    """Replace bright red outer border stripes on placement banner crops with adjacent inner medians."""
    out = piece_bgr.copy()
    h = out.shape[0]
    if h < 18:
        return out
    m = max(3, h // 7)
    if m + 3 > h - m:
        return out
    top_inner = out[m : m + 3]
    if float(np.median(out[:m, :, 2])) - float(np.median(top_inner[:, :, 2])) >= 16.0:
        out[:m] = np.clip(np.rint(np.median(top_inner, axis=0)), 0, 255).astype(np.uint8)
    bot_inner = out[h - m - 3 : h - m]
    if float(np.median(out[h - m :, :, 2])) - float(np.median(bot_inner[:, :, 2])) >= 16.0:
        out[h - m :] = np.clip(np.rint(np.median(bot_inner, axis=0)), 0, 255).astype(np.uint8)
    return out


def has_banner_toast_occlusion(crop_bgr: np.ndarray) -> bool:
    """Detect Outplayed neon-magenta corner badge or dark flat toast bar invading top banner crops."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 12 or crop_bgr.shape[1] < 16:
        return False
    b = crop_bgr[:, :, 0]
    g = crop_bgr[:, :, 1]
    r = crop_bgr[:, :, 2]
    # 霓虹洋红角标与暖红金横幅在蓝绿通道差值上正交 先用红通道阈值快筛降低开销
    if int(r.max()) >= 190:
        b16 = b.astype(np.int16)
        g16 = g.astype(np.int16)
        r16 = r.astype(np.int16)
        magenta_frac = float(((r16 >= 190) & (b16 >= g16 + 25) & ((r16 - g16) >= 130)).mean())
        if magenta_frac >= 0.025:
            return True

    h, w = crop_bgr.shape[:2]
    if h < 20 or w < 24:
        return False
    # 弹窗深灰平坦横带 先用采样列快筛再校验全宽颜色阶跃与上方高对比白字
    band_h = max(4, min(6, h // 10))
    y_lo = max(band_h + 4, int(h * 0.25))
    y_hi = min(h - 5, int(h * 0.65))
    if y_lo >= y_hi:
        return False
    step_x = max(1, w // 48)
    sub = crop_bgr[:y_hi, ::step_x, :]
    sub_max = sub.max(axis=2)
    sub_min = sub.min(axis=2)
    sub_flat = ((sub_min >= 24) & (sub_max <= 62) & ((sub_max - sub_min) <= 8)).mean(axis=1)
    if int((sub_flat[y_lo - band_h : y_hi] >= 0.65).sum()) < band_h:
        return False

    c_f = crop_bgr.astype(np.float32)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    for y in range(y_lo, y_hi):
        if float(sub_flat[y - band_h : y].mean()) < 0.75:
            continue
        above = c_f[y - band_h : y]
        ab_luma = above.mean(axis=2)
        ab_chroma = above.max(axis=2) - above.min(axis=2)
        flat_frac = float(((ab_luma >= 28.0) & (ab_luma <= 58.0) & (ab_chroma <= 8.0)).mean())
        if flat_frac < 0.85:
            continue
        below = c_f[y + 1 : min(h, y + 5)]
        ab_med = np.median(above, axis=0)
        bl_med = np.median(below, axis=0)
        jump_frac = float((np.abs(ab_med - bl_med).max(axis=1) >= 12.0).mean())
        if jump_frac < 0.70:
            continue
        upper = gray[: y - band_h]
        if upper.shape[0] >= 4 and float(np.max(upper.std(axis=1))) >= 20.0:
            return True
    return False


def has_card_hover_occlusion(crop_bgr: np.ndarray) -> bool:
    """Detect gray-brown hover tooltip box invading bottom-left corner of dark summary stat cards."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 18 or crop_bgr.shape[1] < 32:
        return False
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    bg = float(np.percentile(gray[: h // 2, w // 2 :], 30))
    if bg > 28.0:
        return False
    bright = (gray >= 100).astype(np.int32)
    # 水平前缀和与垂直后缀和联合定位左缘到转角再到下缘的亮灰直角边框
    h_pref = np.cumsum(bright, axis=1)
    v_suff = np.cumsum(bright[::-1, :], axis=0)[::-1, :]
    x_min = max(14, w // 8)
    x_max = max(x_min + 1, int(w * 0.72))
    y_min = max(2, int(h * 0.15))
    y_max = min(h - max(10, h // 4), int(h * 0.85))
    if y_min >= y_max:
        return False
    xs = np.arange(x_min, x_max, dtype=np.float32)
    ys = np.arange(y_min, y_max, dtype=np.float32)
    h_frac = h_pref[y_min:y_max, x_min:x_max].astype(np.float32) / (xs[None, :] + 1.0)
    v_frac = v_suff[y_min:y_max, x_min:x_max].astype(np.float32) / (float(h) - ys[:, None])
    hit_ys, hit_xs = np.where((h_frac >= 0.70) & (v_frac >= 0.85))
    if hit_ys.size == 0:
        return False
    for idx in range(min(hit_ys.size, 32)):
        cy = y_min + int(hit_ys[idx])
        cx = x_min + int(hit_xs[idx])
        if cy + 2 >= h or cx < 4:
            continue
        box = gray[cy + 2 : h, : max(1, cx - 1)]
        if box.size > 0 and (float(np.median(box)) - bg) >= 24.0:
            return True
    return False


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


def has_foreground_signal(
    crop_bgr: np.ndarray,
    min_inner_span: float = DEFAULT_MIN_INNER_SPAN,
) -> bool:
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
            variants: list[tuple[tuple[float, float], np.ndarray, float, float]] = []
            for sx, sy in ((1.0, 1.0), (0.85, 0.85), (1.0, 0.75)):
                sg = cv2.resize(
                    gray,
                    None,
                    fx=self.shrink * sx,
                    fy=self.shrink * sy,
                    interpolation=cv2.INTER_AREA,
                )
                variants.append(
                    ((sx, sy), _highpass_outline(sg), gray.shape[1] * sx, gray.shape[0] * sy)
                )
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
        min_inner_span: float = DEFAULT_MIN_INNER_SPAN,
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

        best_valid: dict | None = None
        best_any: dict | None = None
        # 依次扫描基准 缩小与扁尺度 仅在色差达标且命中高分时早停
        for pass_idx in (0, 1, 2):
            if pass_idx > 0 and best_valid is not None and best_valid["score"] >= 0.68:
                break
            for kind, variants in self._templates.items():
                if pass_idx >= len(variants):
                    continue
                _, tpl_out, tw_full, th_full = variants[pass_idx]
                th, tw = tpl_out.shape[:2]
                if th > reg_out.shape[0] or tw > reg_out.shape[1]:
                    continue
                res = _match_template_guarded(reg_out, tpl_out)
                _, score, _, (mx, my) = cv2.minMaxLoc(res)
                score_f = float(score)
                if score_f < 0.0:
                    continue
                patch = small_bgr[my : my + th, mx : mx + tw]
                if patch.size > 0:
                    flat = patch.reshape(-1, 3)
                    bgr_span = float(
                        np.max(np.percentile(flat, 95, axis=0) - np.percentile(flat, 10, axis=0))
                    )
                else:
                    bgr_span = 0.0
                cand = {
                    "kind": kind,
                    "score": score_f,
                    "bgr_span": bgr_span,
                    "x": TOP_BANNER_SEARCH_ROI[0] + mx / self.shrink,
                    "y": TOP_BANNER_SEARCH_ROI[1] + my / self.shrink,
                    "tw": tw_full,
                    "th": th_full,
                }
                if best_any is None or score_f > best_any["score"]:
                    best_any = cand
                if bgr_span >= self.min_bgr_span and (
                    best_valid is None or score_f > best_valid["score"]
                ):
                    best_valid = cand

        if best_valid is None or best_valid["score"] < self.min_score:
            ref = best_valid or best_any
            sc_val = ref["score"] if ref else 0.0
            sp_val = ref["bgr_span"] if ref else 0.0
            return PlacementAnchorResult(
                "no_prefix", None, round(sc_val, 4), round(sp_val, 1), 0.0, 0.0, None, True
            )

        best = best_valid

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
        if piece.size == 0:
            return PlacementAnchorResult(
                "no_prefix", best["kind"], round(best["score"], 4), round(best["bgr_span"], 1),
                round(bx, 1), round(by, 1), None, not is_mid_slide,
            )
        piece = _neutralize_banner_border_stripes(piece)
        if not has_foreground_signal(piece, min_inner_span=min_inner_span):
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
    min_inner_span: float = DEFAULT_MIN_INNER_SPAN,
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

    # 1 顶栏名次采用动态前缀模板锚定 同步判定小队总击杀是否处于滑入串框期
    top_anchor = anchor if anchor is not None else SummaryTopAnchor()
    squad_kills_allowed = True
    placement_status: str | None = None
    aligned_sk_y: int | None = None
    if "summary_placement" not in skip_set and "placement" not in skip_set:
        if top_anchor.available:
            res = top_anchor.locate_placement(
                img_bgr,
                aspect=asp,
                bars=rbars,
                allow_mid_slide=allow_mid_slide,
                min_inner_span=min_inner_span,
            )
            placement_status = res.status
            squad_kills_allowed = res.squad_kills_allowed
            if res.crop_bgr is not None and has_banner_toast_occlusion(res.crop_bgr):
                skipped["summary_placement"] = "occluded_overlay"
            elif res.crop_bgr is not None:
                crops["summary_placement"] = res.crop_bgr
                if res.squad_kills_allowed:
                    aligned_sk_y = max(95, min(190, int(round(res.y_base - 4))))
            else:
                skipped["summary_placement"] = res.status
        else:
            roi, _ = SUMMARY_SELF_ROIS["summary_placement"]
            piece = m_top.cut(img_bgr, roi)
            if piece.size > 0 and has_banner_toast_occlusion(piece):
                skipped["summary_placement"] = "occluded_overlay"
            elif piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
                crops["summary_placement"] = piece
            else:
                skipped["summary_placement"] = "low_contrast"

    # 2 小队总击杀 未命中前缀时禁止送模 命中静止前缀时动态对齐纵坐标
    if "summary_squad_kills" not in skip_set and "squad_kills" not in skip_set:
        roi, _ = SUMMARY_SELF_ROIS["summary_squad_kills"]
        if aligned_sk_y is not None:
            roi = (roi[0], aligned_sk_y, roi[2], roi[3])
        if placement_status == "no_prefix":
            piece = m_top.cut(img_bgr, roi)
            if piece.size > 0 and inner_bg_color_span(piece) >= float(min_inner_span):
                skipped["summary_squad_kills"] = "no_prefix"
            else:
                skipped["summary_squad_kills"] = "low_contrast"
        elif not squad_kills_allowed:
            skipped["summary_squad_kills"] = "placement_sliding"
        else:
            piece = m_top.cut(img_bgr, roi)
            if piece.size > 0 and has_banner_toast_occlusion(piece):
                skipped["summary_squad_kills"] = "occluded_overlay"
            elif piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
                crops["summary_squad_kills"] = piece
            else:
                skipped["summary_squad_kills"] = "low_contrast"

    # 3 自己卡片 5 项数值 增加左下角悬停弹窗遮挡检测
    for name in TEAMMATE_BASE_FIELDS:
        short = name.removeprefix("summary_")
        if name in skip_set or short in skip_set:
            skipped[name] = "mode_skipped"
            continue
        roi, _ = SUMMARY_SELF_ROIS[name]
        piece = m_center.cut(img_bgr, roi)
        if piece.size > 0 and has_card_hover_occlusion(piece):
            skipped[name] = "occluded_overlay"
        elif piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
            crops[name] = piece
        else:
            skipped[name] = "low_contrast"

    # 4 左右队友卡片 先以 3 带跨度跳过单双排空槽 并检测悬停弹窗遮挡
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
                if piece.size > 0 and has_card_hover_occlusion(piece):
                    skipped[full_name] = "occluded_overlay"
                elif piece.size > 0 and has_foreground_signal(piece, min_inner_span=min_inner_span):
                    crops[full_name] = piece
                else:
                    skipped[full_name] = "low_contrast"

    return crops, skipped
