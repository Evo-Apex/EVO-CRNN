from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Box = tuple[int, int, int, int]


def _box(value: Any, name: str) -> Box:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be [x1, y1, x2, y2]")
    box = tuple(int(v) for v in value)
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"{name} has invalid bounds: {box}")
    return box  # type: ignore[return-value]


@dataclass(frozen=True)
class CanvasSpec:
    width: int = 585
    height: int = 120
    min_aspect_ratio: float = 4.0
    max_aspect_ratio: float = 5.5

    def accepts_aspect(self, width: int, height: int) -> bool:
        if width <= 0 or height <= 0:
            return False
        aspect = width / height
        return self.min_aspect_ratio <= aspect <= self.max_aspect_ratio


@dataclass(frozen=True)
class MatcherSpec:
    blur_ksize: int = 7
    sobel_ksize: int = 3


@dataclass(frozen=True)
class AnchorSpec:
    name: str
    templates: tuple[Path, ...]
    search_box: Box
    min_score: float
    assisted_min_score: float | None = None
    assisted_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class FieldSpec:
    name: str
    anchor: str
    bbox: Box


@dataclass(frozen=True)
class LayoutConfig:
    canvas: CanvasSpec
    matcher: MatcherSpec
    anchors: tuple[AnchorSpec, ...]
    fields: tuple[FieldSpec, ...]
    config_path: Path

    def anchor_map(self) -> dict[str, AnchorSpec]:
        return {anchor.name: anchor for anchor in self.anchors}


def load_layout_config(path: str | Path | None = None) -> LayoutConfig:
    """Load the HUD layout configuration.

    A ``None`` path resolves to the bundled configuration. Template paths in the
    JSON file are resolved relative to the configuration file directory.
    """
    config_path = (
        Path(path).expanduser().resolve()
        if path is not None
        else Path(__file__).resolve().parent / "assets" / "hud_layout.json"
    )
    raw = json.loads(config_path.read_text(encoding="utf-8"))

    canvas_raw = raw.get("canvas", {})
    canvas = CanvasSpec(
        width=int(canvas_raw.get("width", 585)),
        height=int(canvas_raw.get("height", 120)),
        min_aspect_ratio=float(canvas_raw.get("min_aspect_ratio", 4.0)),
        max_aspect_ratio=float(canvas_raw.get("max_aspect_ratio", 5.5)),
    )

    matcher_raw = raw.get("matcher", {})
    matcher = MatcherSpec(
        blur_ksize=int(matcher_raw.get("blur_ksize", 7)),
        sobel_ksize=int(matcher_raw.get("sobel_ksize", 3)),
    )

    anchors: list[AnchorSpec] = []
    for item in raw.get("anchors", []):
        templates = tuple(
            (config_path.parent / rel).resolve() for rel in item["templates"]
        )
        for template_path in templates:
            if not template_path.is_file():
                raise FileNotFoundError(f"Missing anchor template: {template_path}")
        anchors.append(
            AnchorSpec(
                name=str(item["name"]),
                templates=templates,
                search_box=_box(item["search_box"], f"anchor {item['name']} search_box"),
                min_score=float(item["min_score"]),
                assisted_min_score=(
                    float(item["assisted_min_score"])
                    if item.get("assisted_min_score") is not None
                    else None
                ),
                assisted_by=tuple(str(v) for v in item.get("assisted_by", ())),
            )
        )

    anchor_names = {anchor.name for anchor in anchors}
    if len(anchor_names) != len(anchors):
        raise ValueError("Duplicate anchor names in layout config")

    fields: list[FieldSpec] = []
    for item in raw.get("fields", []):
        anchor_name = str(item["anchor"])
        if anchor_name not in anchor_names:
            raise ValueError(
                f"Field {item['name']} references unknown anchor {anchor_name}"
            )
        fields.append(
            FieldSpec(
                name=str(item["name"]),
                anchor=anchor_name,
                bbox=_box(item["bbox"], f"field {item['name']} bbox"),
            )
        )

    return LayoutConfig(
        canvas=canvas,
        matcher=matcher,
        anchors=tuple(anchors),
        fields=tuple(fields),
        config_path=config_path,
    )
