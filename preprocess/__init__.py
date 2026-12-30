"""Lightweight anchor-based HUD and summary preprocessing."""

from .compass_reader import (
    CompassReading,
    bridge_compass_sequence,
    circular_diff_deg,
    detect_minimap_rotation_mode,
    estimate_compass_strip_shift_px,
    read_compass_heading_frame,
)
from .detector import AnchorDetection, HudDetector
from .inmatch_cropper import (
    InMatchCrops,
    RingClockSample,
    SolvedRingClock,
    crop_inmatch_regions,
    detect_ring_closing_bar,
    has_minimap_frame,
    solve_ring_clock_timeline,
)
from .layout import LayoutConfig, load_layout_config
from .minimap_vo import (
    VoStep,
    decode_minimap_frame_96,
    derotate_minimap_96,
    estimate_trajectory_odometry,
    estimate_vo_step_fft,
    estimate_vo_step_lk_ransac,
    estimate_vo_step_rigid_lk,
)
from .pipeline import FieldCrop, HudPreprocessor, PreprocessResult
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
    "CompassReading",
    "FieldCrop",
    "HudDetector",
    "HudPreprocessor",
    "InMatchCrops",
    "LayoutConfig",
    "PlacementAnchorResult",
    "PreprocessResult",
    "RingClockSample",
    "SolvedRingClock",
    "SummaryTopAnchor",
    "TopBannerStillnessGate",
    "VoStep",
    "bridge_compass_sequence",
    "circular_diff_deg",
    "crop_inmatch_regions",
    "crop_summary_gated",
    "decode_minimap_frame_96",
    "derotate_minimap_96",
    "detect_bars_universal",
    "detect_letterbox_bars",
    "detect_minimap_rotation_mode",
    "detect_ring_closing_bar",
    "estimate_compass_strip_shift_px",
    "estimate_trajectory_odometry",
    "estimate_vo_step_fft",
    "estimate_vo_step_lk_ransac",
    "estimate_vo_step_rigid_lk",
    "has_foreground_signal",
    "has_minimap_frame",
    "load_layout_config",
    "read_compass_heading_frame",
    "solve_ring_clock_timeline",
    "teammate_slot_present",
]
