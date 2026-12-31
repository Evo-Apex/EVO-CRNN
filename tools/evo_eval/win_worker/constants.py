"""Single source of truth for canonical schema version, field lists, ROIs, and dataset exclusions.

Kept inside `win_worker/` with zero non-stdlib dependencies so both the merge-ready
`EVO-CRNN` core and synced Windows worker scripts import the exact same definitions.
"""

from __future__ import annotations

from dataclasses import dataclass

RAW_SCHEMA_VERSION = "2.0"

HUD_KEYS: tuple[str, ...] = (
    "squads_left",
    "kills",
    "assists",
    "participation",
    "damage",
    "rp_delta",
)

XP_FIELDS: tuple[str, ...] = (
    "rp_shown",
    "progress",
    "combat_total",
    "bonus_total",
    "placement_total",
    "kills",
    "assists",
    "placement",
    "entry_fee",
)

SUMMARY_FIELD_KEYS: tuple[str, ...] = (
    "team.placement",
    "team.squad_kills",
    "self.kda",
    "self.damage",
    "self.survival_time",
    "self.revives",
    "self.respawns",
    "left.kda",
    "left.damage",
    "left.survival_time",
    "left.revives",
    "left.respawns",
    "right.kda",
    "right.damage",
    "right.survival_time",
    "right.revives",
    "right.respawns",
)

SUMMARY_V2_ROIS: dict[str, tuple[int, int, int, int]] = {
    "placement": (1428, 152, 160, 66),
    "squad_kills": (1716, 152, 136, 66),
    "kda": (748, 407, 136, 37),
    "damage": (748, 479, 138, 37),
    "survival_time": (748, 549, 136, 37),
    "revives": (748, 619, 100, 35),
    "respawns": (748, 689, 100, 35),
}

XP_V2_ROIS: dict[str, tuple[tuple[int, int, int, int], str]] = {
    "xp_rp_shown": ((830, 214, 170, 50), "top"),
    "xp_progress": ((838, 322, 125, 26), "top"),
    "xp_combat_total": ((486, 570, 116, 40), "bottom"),
    "xp_bonus_total": ((1126, 570, 116, 40), "bottom"),
    "xp_placement_total": ((1766, 570, 116, 40), "bottom"),
    "xp_kills_count": ((420, 624, 72, 38), "bottom"),
    "xp_kills_pts": ((492, 624, 110, 38), "bottom"),
    "xp_assists_count": ((420, 667, 72, 36), "bottom"),
    "xp_assists_pts": ((492, 667, 110, 36), "bottom"),
    "xp_placement_rank": ((1665, 624, 96, 38), "bottom"),
    "xp_placement_pts": ((1761, 624, 120, 38), "bottom"),
    "xp_entry_fee": ((1766, 667, 116, 36), "bottom"),
}

XP_RP_KEYS_4: tuple[str, ...] = (
    "xp_rp_shown",
    "xp_combat_total",
    "xp_bonus_total",
    "xp_placement_total",
)


@dataclass(frozen=True)
class SummaryDatasetExclusions:
    """Dataset-version-bound frame exclusions and verified fade-in GT tuples."""

    version: str
    excluded_frame_ids: frozenset[int]
    fadein_exclusions: frozenset[tuple[int, str, int]]


DEFAULT_SUMMARY_DATASET_VERSION = "summary_v3_20261228"

SUMMARY_DATASET_EXCLUSIONS: dict[str, SummaryDatasetExclusions] = {
    DEFAULT_SUMMARY_DATASET_VERSION: SummaryDatasetExclusions(
        version=DEFAULT_SUMMARY_DATASET_VERSION,
        excluded_frame_ids=frozenset({131}),
        fadein_exclusions=frozenset(
            {
                (4, "team.placement", 5),
                (4, "team.squad_kills", 4),
                (154, "team.placement", 5),
                (154, "team.squad_kills", 7),
                (166, "team.squad_kills", 26),
            }
        ),
    ),
    "none": SummaryDatasetExclusions(
        version="none",
        excluded_frame_ids=frozenset(),
        fadein_exclusions=frozenset(),
    ),
}

# Kept as an explicit alias bound to the V3 20261228 dataset only.
VERIFIED_SUMMARY_FADEIN_EXCLUSIONS: frozenset[tuple[int, str, int]] = (
    SUMMARY_DATASET_EXCLUSIONS[DEFAULT_SUMMARY_DATASET_VERSION].fadein_exclusions
)


def get_summary_exclusions(dataset_version: str | None) -> SummaryDatasetExclusions:
    """Return exclusions for a known summary dataset version, or empty exclusions for unknown versions."""
    key = (dataset_version or "").strip()
    if not key:
        return SUMMARY_DATASET_EXCLUSIONS[DEFAULT_SUMMARY_DATASET_VERSION]
    return SUMMARY_DATASET_EXCLUSIONS.get(
        key,
        SummaryDatasetExclusions(
            version=key,
            excluded_frame_ids=frozenset(),
            fadein_exclusions=frozenset(),
        ),
    )
