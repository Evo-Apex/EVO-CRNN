"""Lightweight anchor-based HUD and summary preprocessing."""

from .layout import LayoutConfig, load_layout_config
from .pipeline import FieldCrop, HudPreprocessor, PreprocessResult
from .detector import AnchorDetection, HudDetector
from .screen_cropper import detect_bars_universal, detect_letterbox_bars
from .summary_gate import (
    PlacementAnchorResult,
    SummaryTopAnchor,
    TopBannerStillnessGate,
    crop_summary_gated,
    has_foreground_signal,
    teammate_slot_present,
)

__all__ = [
    "AnchorDetection",
    "FieldCrop",
    "HudDetector",
    "HudPreprocessor",
    "LayoutConfig",
    "PlacementAnchorResult",
    "PreprocessResult",
    "SummaryTopAnchor",
    "TopBannerStillnessGate",
    "crop_summary_gated",
    "detect_bars_universal",
    "detect_letterbox_bars",
    "has_foreground_signal",
    "load_layout_config",
    "teammate_slot_present",
]
