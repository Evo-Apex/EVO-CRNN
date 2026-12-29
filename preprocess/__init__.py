"""Lightweight anchor-based HUD preprocessing."""

from .layout import LayoutConfig, load_layout_config
from .pipeline import FieldCrop, HudPreprocessor, PreprocessResult
from .detector import AnchorDetection, HudDetector

__all__ = [
    "AnchorDetection",
    "FieldCrop",
    "HudDetector",
    "HudPreprocessor",
    "LayoutConfig",
    "PreprocessResult",
    "load_layout_config",
]
