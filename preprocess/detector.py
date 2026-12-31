from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .layout import AnchorSpec, LayoutConfig, load_layout_config


@dataclass
class AnchorDetection:
    """Result of matching one fixed HUD anchor."""

    name: str
    bbox: tuple[int, int, int, int]
    score: float
    template: str
    accepted: bool
    threshold: float

    def to_dict(self) -> dict[str, object]:
        x, y, w, h = self.bbox
        return {
            "present": self.accepted,
            "score": round(float(self.score), 4),
            "threshold": round(float(self.threshold), 4),
            "bbox": [x, y, x + w, y + h],
            "template": self.template,
        }


@dataclass
class DetectionFrame:
    status: str
    canonical: np.ndarray | None
    feature: np.ndarray | None
    anchors: dict[str, AnchorDetection]
    skip_reason: str | None = None


# 零方差纯色窗口防线 拦截模板匹配在纯黑或实心区域返回虚假高分
_MIN_PATCH_STD = 0.5
# 击杀行相邻图标中心最小水平间距 避免重影或跨图标误吸附
_KP_MIN_SPACING = 24
_KP_ORDER = ("skull", "handshake", "participation")
# 排位分灰度锚点低于该分值时启用小区域三通道色差梯度兜底 防止红粉字压蓝底在灰度下消隐
_RP_COLOR_FALLBACK_THRESHOLD = 0.70


def _match_template_guarded(
    search: np.ndarray,
    template: np.ndarray,
    min_std: float = _MIN_PATCH_STD,
) -> tuple[float, tuple[int, int]]:
    """带局部方差门控的归一化互相关匹配 防止零方差纯色块产出虚假高分"""
    th, tw = template.shape[:2]
    if th > search.shape[0] or tw > search.shape[1]:
        return -1.0, (0, 0)
    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    s64 = search.astype(np.float64)
    ii = cv2.integral(s64)
    ii2 = cv2.integral(s64 * s64)
    h_out, w_out = result.shape
    area = float(th * tw)
    win_sum = (
        ii[th : th + h_out, tw : tw + w_out]
        - ii[:h_out, tw : tw + w_out]
        - ii[th : th + h_out, :w_out]
        + ii[:h_out, :w_out]
    )
    win_sq = (
        ii2[th : th + h_out, tw : tw + w_out]
        - ii2[:h_out, tw : tw + w_out]
        - ii2[th : th + h_out, :w_out]
        + ii2[:h_out, :w_out]
    )
    var = np.maximum(0.0, win_sq / area - (win_sum / area) ** 2)
    valid = var >= (min_std * min_std)
    if not np.any(valid):
        return -1.0, (0, 0)
    masked = np.where(valid, result, -1.0)
    _, max_score, _, max_loc = cv2.minMaxLoc(masked)
    return float(max_score), (int(max_loc[0]), int(max_loc[1]))


class HudDetector:
    """Fast fixed-icon detector using gradient-magnitude template matching."""

    def __init__(
        self,
        config: LayoutConfig | str | Path | None = None,
        fast_early_exit: bool = False,
        early_exit_threshold: float = 0.85,
    ) -> None:
        self.config = (
            config if isinstance(config, LayoutConfig) else load_layout_config(config)
        )
        self.fast_early_exit = bool(fast_early_exit)
        self.early_exit_threshold = float(early_exit_threshold)
        if self.config.matcher.blur_ksize < 3 or self.config.matcher.blur_ksize % 2 == 0:
            raise ValueError("matcher.blur_ksize must be an odd integer >= 3")
        if self.config.matcher.sobel_ksize not in (1, 3, 5, 7):
            raise ValueError("matcher.sobel_ksize must be one of 1, 3, 5, 7")

        self._templates: dict[str, tuple[np.ndarray, ...]] = {}
        for anchor in self.config.anchors:
            loaded: list[np.ndarray] = []
            for template_path in anchor.templates:
                image = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise FileNotFoundError(f"Unable to read template: {template_path}")
                height, width = image.shape[:2]
                sx1, sy1, sx2, sy2 = anchor.search_box
                if width > sx2 - sx1 or height > sy2 - sy1:
                    raise ValueError(
                        f"Template {template_path.name} is larger than the "
                        f"search box for anchor {anchor.name}"
                    )
                loaded.append(image.astype(np.float32))
            self._templates[anchor.name] = tuple(loaded)

    def canonicalize(self, image: np.ndarray) -> tuple[str, np.ndarray | None, str | None]:
        """Convert an arbitrary HUD crop into the canonical canvas."""
        bgr = self._to_bgr(image)
        height, width = bgr.shape[:2]
        if not self.config.canvas.accepts_aspect(width, height):
            return (
                "skipped_aspect",
                None,
                f"aspect {width / height:.3f} is outside "
                f"[{self.config.canvas.min_aspect_ratio:.2f}, "
                f"{self.config.canvas.max_aspect_ratio:.2f}]",
            )
        target = (self.config.canvas.width, self.config.canvas.height)
        if (width, height) != target:
            interp = (
                cv2.INTER_AREA
                if (width >= target[0] and height >= target[1])
                else cv2.INTER_LINEAR
            )
            bgr = cv2.resize(bgr, target, interpolation=interp)
        return "ok", bgr, None

    @staticmethod
    def _to_bgr(image: np.ndarray) -> np.ndarray:
        if image is None or not isinstance(image, np.ndarray):
            raise TypeError("image must be a numpy array")
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim != 3:
            raise ValueError(f"Unsupported image shape: {image.shape}")
        channels = image.shape[2]
        if channels == 3:
            return image
        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if channels == 1:
            return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        raise ValueError(f"Unsupported channel count: {channels}")

    def feature_map(self, canonical_bgr: np.ndarray) -> np.ndarray:
        """Polarity-invariant edge strength map used by all anchor templates."""
        gray = cv2.cvtColor(canonical_bgr, cv2.COLOR_BGR2GRAY)
        k = self.config.matcher.blur_ksize
        gray = cv2.GaussianBlur(gray, (k, k), 0)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=self.config.matcher.sobel_ksize)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=self.config.matcher.sobel_ksize)
        return cv2.magnitude(dx, dy)

    def _color_feature_roi(self, bgr_roi: np.ndarray) -> np.ndarray:
        """计算小区域三通道最大梯度幅值 捕获等亮度红蓝色彩边界"""
        k = self.config.matcher.blur_ksize
        sk = self.config.matcher.sobel_ksize
        mags = []
        for ch in range(3):
            plane = cv2.GaussianBlur(bgr_roi[:, :, ch], (k, k), 0)
            dx = cv2.Sobel(plane, cv2.CV_32F, 1, 0, ksize=sk)
            dy = cv2.Sobel(plane, cv2.CV_32F, 0, 1, ksize=sk)
            mags.append(cv2.magnitude(dx, dy))
        return np.maximum(np.maximum(mags[0], mags[1]), mags[2])

    def detect(self, image: np.ndarray) -> DetectionFrame:
        status, canonical, reason = self.canonicalize(image)
        if status != "ok" or canonical is None:
            return DetectionFrame(
                status=status,
                canonical=None,
                feature=None,
                anchors={},
                skip_reason=reason,
            )

        feature = self.feature_map(canonical)
        anchors = self._detect_anchors(feature, canonical_bgr=canonical)
        return DetectionFrame(
            status="ok",
            canonical=canonical,
            feature=feature,
            anchors=anchors,
        )

    def _detect_anchors(
        self,
        feature: np.ndarray,
        canonical_bgr: np.ndarray | None = None,
    ) -> dict[str, AnchorDetection]:
        canvas_h, canvas_w = feature.shape[:2]
        detections: dict[str, AnchorDetection] = {}
        anchor_map = self.config.anchor_map()
        standard_hud = canvas_w >= 400 and "player" in anchor_map

        # 先定位基准行与伤害锚点 再用它们的水平坐标约束击杀行右界 兼容排位 匹配与自定义模式
        priority_names = ("player", "rp", "damage")
        ordered: list[AnchorSpec] = [
            anchor_map[name] for name in priority_names if name in anchor_map
        ]
        ordered.extend(
            anchor for anchor in self.config.anchors if anchor.name not in priority_names
        )

        preferred_variant: str | None = None
        for anchor in ordered:
            box_override: tuple[int, int, int, int] | None = None
            if standard_hud:
                sx1, sy1, sx2, sy2 = anchor.search_box
                player_det = detections.get("player")
                px = player_det.bbox[0] if (player_det is not None and player_det.accepted) else None
                damage_det = detections.get("damage")
                dx = damage_det.bbox[0] if (damage_det is not None and damage_det.accepted) else None
                if anchor.name == "damage" and px is not None:
                    box_override = (max(sx1, px - 135), sy1, min(sx2, px + 45), sy2)
                elif anchor.name in _KP_ORDER:
                    right_cap = sx2
                    if dx is not None:
                        right_cap = min(right_cap, dx - 6)
                    elif px is not None:
                        right_cap = min(right_cap, px - 45)
                    box_override = (sx1, sy1, right_cap, sy2)

            detection = self._match_anchor(
                anchor,
                feature,
                canvas_w,
                canvas_h,
                preferred_variant=preferred_variant,
                search_box_override=box_override,
            )
            # 仅对排位分小区域在灰度匹配偏弱时启用三通道色差梯度兜底 零额外全图开销
            if (
                anchor.name == "rp"
                and canonical_bgr is not None
                and canonical_bgr.ndim == 3
                and canonical_bgr.shape[2] >= 3
                and detection.score < _RP_COLOR_FALLBACK_THRESHOLD
            ):
                rx1, ry1, rx2, ry2 = (
                    box_override if box_override is not None else anchor.search_box
                )
                rx1 = max(0, min(rx1, canvas_w - 1))
                ry1 = max(0, min(ry1, canvas_h - 1))
                rx2 = max(rx1 + 1, min(rx2, canvas_w))
                ry2 = max(ry1 + 1, min(ry2, canvas_h))
                color_roi = self._color_feature_roi(canonical_bgr[ry1:ry2, rx1:rx2])
                color_det = self._match_search_roi(
                    anchor,
                    color_roi,
                    rx1,
                    ry1,
                    preferred_variant=preferred_variant,
                )
                if color_det.score > detection.score:
                    detection = color_det
            detections[anchor.name] = detection
            if (
                self.fast_early_exit
                and preferred_variant is None
                and detection.accepted
                and detection.template
            ):
                if "_red." in detection.template:
                    preferred_variant = "_red."
                elif "_light." in detection.template:
                    preferred_variant = "_light."

        # 仅当辅助锚点全部命中且满足自左向右排布时才放宽参与图标阈值
        for anchor in self.config.anchors:
            detection = detections[anchor.name]
            if detection.accepted or anchor.assisted_min_score is None:
                continue
            if detection.score < anchor.assisted_min_score:
                continue
            if not anchor.assisted_by:
                continue
            if all(detections[name].accepted for name in anchor.assisted_by):
                if anchor.name == "participation" and standard_hud:
                    if any(
                        detections[name].bbox[0] + _KP_MIN_SPACING > detection.bbox[0]
                        for name in anchor.assisted_by
                    ):
                        continue
                detection.accepted = True
                detection.threshold = anchor.assisted_min_score

        # 击杀行图标严格按从左到右排列 冲突或重叠时保留置信度更高者
        if standard_hud:
            for i in range(len(_KP_ORDER)):
                na = _KP_ORDER[i]
                da = detections.get(na)
                if da is None or not da.accepted:
                    continue
                for j in range(i + 1, len(_KP_ORDER)):
                    nb = _KP_ORDER[j]
                    db = detections.get(nb)
                    if db is None or not db.accepted:
                        continue
                    if da.bbox[0] + _KP_MIN_SPACING > db.bbox[0]:
                        if da.score >= db.score:
                            db.accepted = False
                        else:
                            da.accepted = False
                            break

        return {anchor.name: detections[anchor.name] for anchor in self.config.anchors}

    def _match_anchor(
        self,
        anchor: AnchorSpec,
        feature: np.ndarray,
        canvas_w: int,
        canvas_h: int,
        preferred_variant: str | None = None,
        search_box_override: tuple[int, int, int, int] | None = None,
    ) -> AnchorDetection:
        sx1, sy1, sx2, sy2 = (
            search_box_override if search_box_override is not None else anchor.search_box
        )
        sx1 = max(0, min(sx1, canvas_w - 1))
        sy1 = max(0, min(sy1, canvas_h - 1))
        sx2 = max(sx1 + 1, min(sx2, canvas_w))
        sy2 = max(sy1 + 1, min(sy2, canvas_h))
        search = feature[sy1:sy2, sx1:sx2]
        return self._match_search_roi(
            anchor,
            search,
            sx1,
            sy1,
            preferred_variant=preferred_variant,
        )

    def _match_search_roi(
        self,
        anchor: AnchorSpec,
        search: np.ndarray,
        sx1: int,
        sy1: int,
        preferred_variant: str | None = None,
    ) -> AnchorDetection:
        best_score = -1.0
        best_xy = (sx1, sy1)
        best_template = ""
        best_size = (0, 0)

        pairs = list(zip(anchor.templates, self._templates[anchor.name]))
        if preferred_variant is not None and len(pairs) > 1:
            pairs.sort(key=lambda pair: 0 if preferred_variant in pair[0].name else 1)

        for template_path, template in pairs:
            th, tw = template.shape[:2]
            if th > search.shape[0] or tw > search.shape[1]:
                continue
            if float(template.std()) < 1e-6:
                continue
            max_score, max_loc = _match_template_guarded(search, template)
            if max_score > best_score:
                best_score = float(max_score)
                best_xy = (sx1 + int(max_loc[0]), sy1 + int(max_loc[1]))
                best_template = template_path.name
                best_size = (tw, th)
                if self.fast_early_exit and best_score >= max(
                    self.early_exit_threshold, anchor.min_score
                ):
                    break

        accepted = best_score >= anchor.min_score
        return AnchorDetection(
            name=anchor.name,
            bbox=(best_xy[0], best_xy[1], best_size[0], best_size[1]),
            score=best_score,
            template=best_template,
            accepted=accepted,
            threshold=anchor.min_score,
        )
