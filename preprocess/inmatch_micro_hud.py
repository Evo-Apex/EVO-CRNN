"""兼容转发层 实际实现已拆分为 replay 包内 vitals teammate_spread 与 diagnosis"""

from __future__ import annotations

from replay.diagnosis import DeathDiagnosisTag, build_death_diagnosis_tags
from replay.teammate_spread import (
    MinimapBlob,
    SquadSpreadPoint,
    extract_minimap_teammate_blobs_96,
    solve_teammate_spread_timeline,
)
from replay.vitals import (
    SELF_VITALS_ROI,
    TEAMMATES_HP_ROI,
    TEAMMATES_SWATCH_ROI,
    TEAMMATES_VITALS_ROI,
    VITALS_ANCHOR,
    FightVitalsSummary,
    SolvedVitalsTick,
    SquadVitalsTick,
    _bgr_to_hue_deg,
    _circular_hue_median_deg,
    _extract_bar_fill_1d,
    _hue_dist_deg,
    _median_filter_opt,
    extract_squad_vitals_1d,
    solve_vitals_timeline,
)

__all__ = [
    "DeathDiagnosisTag",
    "FightVitalsSummary",
    "MinimapBlob",
    "SELF_VITALS_ROI",
    "SolvedVitalsTick",
    "SquadSpreadPoint",
    "SquadVitalsTick",
    "TEAMMATES_HP_ROI",
    "TEAMMATES_SWATCH_ROI",
    "TEAMMATES_VITALS_ROI",
    "VITALS_ANCHOR",
    "build_death_diagnosis_tags",
    "extract_minimap_teammate_blobs_96",
    "extract_squad_vitals_1d",
    "solve_teammate_spread_timeline",
    "solve_vitals_timeline",
]
