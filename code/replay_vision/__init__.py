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
    clear_atlas_pyramid_cache,
    load_map_calibration,
    resolve_map_calib,
    sample_atlas_patch_96,
)
from .damage_locator import locate_damage_bbox
from .fullmap_anchor import crop_fullmap_512, extract_fullmap_anchor, is_fullmap_open
from .map_identifier import identify_map_from_minimap
from .minimap_register import is_minimap_steady_96, register_vo_mosaic_to_map
from .safe_zone_solver import (
    attach_safe_zones_to_track,
    detect_minimap_guide_ray,
    infer_ring_windows_from_clock,
    reconstruct_safe_zones_from_minimap,
)
from .teammate_dart160 import (
    DART160_WEIGHT_FILENAMES,
    DEFAULT_DART160_THRESHOLDS,
    TeammateDart160Inferencer,
    build_dart160_input_6ch,
    crop_minimap_160,
    decode_dart160_peaks,
    hue_deg_to_crcb_unit,
    screen_offset_to_north,
)
from .teammate_heatmap import (
    DEFAULT_HEATMAP_THRESHOLDS,
    TeammateHeatmapInferencer,
    build_teammate_heatmap_input_5ch,
    decode_teammate_heatmap_peaks,
)
from .track_fusion import fuse_vo_and_anchors

__all__ = [
    "DART160_WEIGHT_FILENAMES",
    "DEFAULT_CALIB_PATH",
    "DEFAULT_DART160_THRESHOLDS",
    "DEFAULT_HEATMAP_THRESHOLDS",
    "FULLMAP_CROP_SIZE",
    "FullMapAnchor",
    "MapAnchor",
    "MapAtlasPyramid",
    "MapTrackPoint",
    "ReconstructedSafeZone",
    "RingWindow",
    "TeammateDart160Inferencer",
    "TeammateHeatmapInferencer",
    "align_minimap_and_atlas_96",
    "attach_safe_zones_to_track",
    "build_dart160_input_6ch",
    "build_teammate_heatmap_input_5ch",
    "clear_atlas_pyramid_cache",
    "crop_fullmap_512",
    "crop_minimap_160",
    "decode_dart160_peaks",
    "decode_teammate_heatmap_peaks",
    "detect_minimap_guide_ray",
    "extract_fullmap_anchor",
    "fuse_vo_and_anchors",
    "hue_deg_to_crcb_unit",
    "identify_map_from_minimap",
    "infer_ring_windows_from_clock",
    "is_fullmap_open",
    "is_minimap_steady_96",
    "load_map_calibration",
    "locate_damage_bbox",
    "reconstruct_safe_zones_from_minimap",
    "register_vo_mosaic_to_map",
    "resolve_map_calib",
    "sample_atlas_patch_96",
    "screen_offset_to_north",
]
