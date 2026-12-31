"""兼容转发层 实际实现已迁至 replay 包内 compass"""

from __future__ import annotations

from replay.compass import (
    CompassReading,
    _strip_to_1d_profile,
    bridge_compass_sequence,
    circular_diff_deg,
    detect_minimap_rotation_mode,
    estimate_compass_strip_shift_px,
    read_compass_heading_frame,
    wrap_deg,
)

__all__ = [
    "CompassReading",
    "bridge_compass_sequence",
    "circular_diff_deg",
    "detect_minimap_rotation_mode",
    "estimate_compass_strip_shift_px",
    "read_compass_heading_frame",
    "wrap_deg",
]
