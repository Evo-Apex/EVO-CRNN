"""纯视觉地图配准与安全区重建包（同步自 EVO-CRNN replay/ 零 PyTorch 模块）。"""

from __future__ import annotations

from .atlas import (
    DEFAULT_CALIB_PATH,
    FULLMAP_CROP_SIZE,
    FullMapAnchor,
    MapAnchor,
    MapAtlasPyramid,
    MapTrackPoint,
    ReconstructedSafeZone,
    RingWindow,
    align_minimap_and_atlas_96,
    load_map_calibration,
    resolve_map_calib,
    sample_atlas_patch_96,
)
from .fullmap_anchor import crop_fullmap_512, extract_fullmap_anchor, is_fullmap_open
from .map_identifier import identify_map_from_minimap
from .minimap_register import is_minimap_steady_96, register_vo_mosaic_to_map
from .safe_zone_solver import (
    attach_safe_zones_to_track,
    detect_minimap_guide_ray,
    infer_ring_windows_from_clock,
    reconstruct_safe_zones_from_minimap,
)
from .track_fusion import fuse_vo_and_anchors

__all__ = [
    "DEFAULT_CALIB_PATH",
    "FULLMAP_CROP_SIZE",
    "FullMapAnchor",
    "MapAnchor",
    "MapAtlasPyramid",
    "MapTrackPoint",
    "ReconstructedSafeZone",
    "RingWindow",
    "align_minimap_and_atlas_96",
    "attach_safe_zones_to_track",
    "crop_fullmap_512",
    "detect_minimap_guide_ray",
    "extract_fullmap_anchor",
    "fuse_vo_and_anchors",
    "identify_map_from_minimap",
    "infer_ring_windows_from_clock",
    "is_fullmap_open",
    "is_minimap_steady_96",
    "load_map_calibration",
    "reconstruct_safe_zones_from_minimap",
    "register_vo_mosaic_to_map",
    "resolve_map_calib",
    "sample_atlas_patch_96",
]
