from __future__ import annotations

import cv2
import numpy as np

from .pipeline import PreprocessResult


def draw_overlay(
    result: PreprocessResult,
    upscale: int = 2,
    header: str | None = None,
) -> np.ndarray:
    """Render anchors and field ROIs for quick visual QA."""
    if result.canonical_image is None:
        canvas = np.zeros((120, 585, 3), dtype=np.uint8)
    else:
        canvas = result.canonical_image.copy()

    scale = max(1, int(upscale))
    if scale != 1:
        canvas = cv2.resize(
            canvas,
            (canvas.shape[1] * scale, canvas.shape[0] * scale),
            interpolation=cv2.INTER_NEAREST,
        )

    for name, detection in result.anchors.items():
        x, y, w, h = detection.bbox
        x1, y1 = x * scale, y * scale
        x2, y2 = (x + w) * scale, (y + h) * scale
        color = (0, 220, 0) if detection.accepted else (0, 140, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        label_y = y1 - 3 if y1 >= 12 else y2 + 11
        cv2.putText(
            canvas,
            f"{name}:{detection.score:.2f}",
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            color,
            1,
            cv2.LINE_AA,
        )

    for name, crop in result.fields.items():
        if not crop.present or crop.bbox is None:
            continue
        x1, y1, x2, y2 = (v * scale for v in crop.bbox)
        color = (255, 220, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        cv2.putText(
            canvas,
            name,
            (x1, max(9, y1 - 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.28,
            color,
            1,
            cv2.LINE_AA,
        )

    header_text = header
    if header_text is None:
        accepted_anchors = sum(a.accepted for a in result.anchors.values())
        present_fields = sum(f.present for f in result.fields.values())
        header_text = (
            f"status={result.status} anchors={accepted_anchors}/{len(result.anchors)} "
            f"fields={present_fields}/{len(result.fields)}"
        )

    bar = np.full((24, canvas.shape[1], 3), 28, dtype=np.uint8)
    cv2.putText(
        bar,
        header_text,
        (6, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([bar, canvas])
