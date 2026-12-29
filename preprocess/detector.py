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
        anchors = self._detect_anchors(feature)
        return DetectionFrame(
            status="ok",
            canonical=canonical,
            feature=feature,
            anchors=anchors,
        )

    def _detect_anchors(self, feature: np.ndarray) -> dict[str, AnchorDetection]:
        canvas_h, canvas_w = feature.shape[:2]
        detections: dict[str, AnchorDetection] = {}

        preferred_variant: str | None = None
        for anchor in self.config.anchors:
            detection = self._match_anchor(
                anchor,
                feature,
                canvas_w,
                canvas_h,
                preferred_variant=preferred_variant,
            )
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

        # A lower-confidence anchor can be accepted when trusted helper anchors
        # are present. This recovers translucent HUD states without weakening
        # the standalone threshold.
        for anchor in self.config.anchors:
            detection = detections[anchor.name]
            if detection.accepted or anchor.assisted_min_score is None:
                continue
            if detection.score < anchor.assisted_min_score:
                continue
            if not anchor.assisted_by:
                continue
            if all(detections[name].accepted for name in anchor.assisted_by):
                detection.accepted = True
                detection.threshold = anchor.assisted_min_score

        return detections

    def _match_anchor(
        self,
        anchor: AnchorSpec,
        feature: np.ndarray,
        canvas_w: int,
        canvas_h: int,
        preferred_variant: str | None = None,
    ) -> AnchorDetection:
        sx1, sy1, sx2, sy2 = anchor.search_box
        sx1 = max(0, min(sx1, canvas_w - 1))
        sy1 = max(0, min(sy1, canvas_h - 1))
        sx2 = max(sx1 + 1, min(sx2, canvas_w))
        sy2 = max(sy1 + 1, min(sy2, canvas_h))
        search = feature[sy1:sy2, sx1:sx2]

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
            result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, max_score, _, max_loc = cv2.minMaxLoc(result)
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
