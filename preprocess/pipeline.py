from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .damage_locator import locate_damage_bbox
from .detector import AnchorDetection, HudDetector
from .layout import LayoutConfig, load_layout_config
from .squads_locator import locate_remaining_squads_bbox


@dataclass
class FieldCrop:
    name: str
    anchor: str
    present: bool
    anchor_score: float
    bbox: tuple[int, int, int, int] | None = None
    image: np.ndarray | None = field(default=None, repr=False)
    mean: float | None = None
    std: float | None = None

    def to_dict(self, crop_path: str | None = None) -> dict[str, object]:
        result: dict[str, object] = {
            "present": self.present,
            "anchor": self.anchor,
            "anchor_score": round(float(self.anchor_score), 4),
        }
        if self.present and self.bbox is not None:
            x1, y1, x2, y2 = self.bbox
            result.update(
                {
                    "bbox": [x1, y1, x2, y2],
                    "mean": round(float(self.mean), 3) if self.mean is not None else None,
                    "std": round(float(self.std), 3) if self.std is not None else None,
                }
            )
            if crop_path is not None:
                result["crop"] = crop_path
        return result


@dataclass
class PreprocessResult:
    status: str
    anchors: dict[str, AnchorDetection]
    fields: dict[str, FieldCrop]
    canonical_image: np.ndarray | None = field(default=None, repr=False)
    skip_reason: str | None = None
    elapsed_ms: float = 0.0

    def to_record(
        self,
        asset_id: str,
        source_file: str | None = None,
        source: str | None = None,
        crop_paths: dict[str, str] | None = None,
    ) -> dict[str, object]:
        crop_paths = crop_paths or {}
        record: dict[str, object] = {
            "id": asset_id,
            "status": self.status,
            "elapsed_ms": round(float(self.elapsed_ms), 4),
            "anchors": {
                name: detection.to_dict()
                for name, detection in self.anchors.items()
            },
            "fields": {
                name: crop.to_dict(crop_paths.get(name))
                for name, crop in self.fields.items()
            },
        }
        if source_file is not None:
            record["file"] = source_file
        if source is not None:
            record["source"] = source
        if self.skip_reason is not None:
            record["skip_reason"] = self.skip_reason
        if self.canonical_image is not None:
            record["canonical_size"] = [
                int(self.canonical_image.shape[1]),
                int(self.canonical_image.shape[0]),
            ]
        return record


class HudPreprocessor:
    """Anchor localization followed by geometry-based field cropping."""

    def __init__(
        self,
        config: LayoutConfig | str | Path | None = None,
        fast_early_exit: bool = False,
        dynamic_remaining_squads: bool = True,
        dynamic_damage_bbox: bool = True,
    ) -> None:
        self.config = (
            config if isinstance(config, LayoutConfig) else load_layout_config(config)
        )
        self.detector = HudDetector(self.config, fast_early_exit=fast_early_exit)
        self.dynamic_remaining_squads = bool(dynamic_remaining_squads)
        self.dynamic_damage_bbox = bool(dynamic_damage_bbox)

    def process(self, image: np.ndarray) -> PreprocessResult:
        started = time.perf_counter()
        frame = self.detector.detect(image)
        if frame.status != "ok" or frame.canonical is None:
            return PreprocessResult(
                status=frame.status,
                anchors=frame.anchors,
                fields={},
                skip_reason=frame.skip_reason,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )

        canvas = frame.canonical
        height, width = canvas.shape[:2]
        fields: dict[str, FieldCrop] = {}

        for spec in self.config.fields:
            anchor = frame.anchors[spec.anchor]
            if not anchor.accepted:
                fields[spec.name] = FieldCrop(
                    name=spec.name,
                    anchor=spec.anchor,
                    present=False,
                    anchor_score=anchor.score,
                )
                continue

            ax, ay = anchor.bbox[:2]
            if spec.name == "remaining_squads" and self.dynamic_remaining_squads:
                x1, y1, x2, y2 = locate_remaining_squads_bbox(
                    canvas,
                    ax,
                    ay,
                    default_bbox=spec.bbox,
                )
            elif spec.name == "damage" and self.dynamic_damage_bbox:
                x1, y1, x2, y2 = locate_damage_bbox(
                    canvas,
                    ax,
                    ay,
                    default_bbox=spec.bbox,
                )
            else:
                dx1, dy1, dx2, dy2 = spec.bbox
                x1 = max(0, min(width, ax + dx1))
                y1 = max(0, min(height, ay + dy1))
                x2 = max(0, min(width, ax + dx2))
                y2 = max(0, min(height, ay + dy2))
            if x2 - x1 < 4 or y2 - y1 < 4:
                fields[spec.name] = FieldCrop(
                    name=spec.name,
                    anchor=spec.anchor,
                    present=False,
                    anchor_score=anchor.score,
                )
                continue

            crop = canvas[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            fields[spec.name] = FieldCrop(
                name=spec.name,
                anchor=spec.anchor,
                present=True,
                anchor_score=anchor.score,
                bbox=(x1, y1, x2, y2),
                image=crop.copy(),
                mean=float(gray.mean()),
                std=float(gray.std()),
            )

        return PreprocessResult(
            status="ok",
            anchors=frame.anchors,
            fields=fields,
            canonical_image=canvas,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def process_file(self, path: str | Path) -> PreprocessResult:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {path}")
        return self.process(image)
