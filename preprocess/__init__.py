"""轻量级锚点与总结页预处理入口 复盘符号按需延迟转发至 replay 包"""

from __future__ import annotations

from .damage_locator import locate_damage_bbox
from .detector import AnchorDetection, HudDetector
from .layout import LayoutConfig, load_layout_config
from .pipeline import FieldCrop, HudPreprocessor, PreprocessResult
from .screen_cropper import detect_bars_universal, detect_letterbox_bars
from .squads_locator import locate_remaining_squads_bbox
from .summary_gate import (
    PlacementAnchorResult,
    SummaryTopAnchor,
    TopBannerStillnessGate,
    crop_summary_gated,
    has_foreground_signal,
    teammate_slot_present,
)

# 兼容原 preprocess 顶层导入的复盘符号 采用延迟导入避免与 replay 产生循环依赖
_LAZY_REPLAY_EXPORTS: dict[str, str] = {
    "CompassReading": "replay.compass",
    "bridge_compass_sequence": "replay.compass",
    "circular_diff_deg": "replay.compass",
    "detect_minimap_rotation_mode": "replay.compass",
    "estimate_compass_strip_shift_px": "replay.compass",
    "read_compass_heading_frame": "replay.compass",
    "InMatchCrops": "replay.inmatch_hud",
    "crop_inmatch_regions": "replay.inmatch_hud",
    "detect_ring_closing_bar": "replay.inmatch_hud",
    "has_minimap_frame": "replay.inmatch_hud",
    "RingClockSample": "replay.ring_clock",
    "SolvedRingClock": "replay.ring_clock",
    "solve_ring_clock_timeline": "replay.ring_clock",
    "VoStep": "replay.minimap_vo",
    "decode_minimap_frame_96": "replay.minimap_vo",
    "derotate_minimap_96": "replay.minimap_vo",
    "estimate_trajectory_odometry": "replay.minimap_vo",
    "estimate_vo_step_fft": "replay.minimap_vo",
    "estimate_vo_step_lk_ransac": "replay.minimap_vo",
    "estimate_vo_step_rigid_lk": "replay.minimap_vo",
}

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
    "locate_damage_bbox",
    "locate_remaining_squads_bbox",
    "read_compass_heading_frame",
    "solve_ring_clock_timeline",
    "teammate_slot_present",
]


def __getattr__(name: str):
    mod_name = _LAZY_REPLAY_EXPORTS.get(name)
    if mod_name is not None:
        import importlib

        mod = importlib.import_module(mod_name)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
