"""基于实测数据的三秒顶栏客观死因速诊标签合成"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .atlas import MapTrackPoint, resolve_map_calib
from .teammate_spread import SquadSpreadPoint
from .vitals import FightVitalsSummary


@dataclass(frozen=True)
class DeathDiagnosisTag:
    kind: str
    label: str
    detail: str
    severity: str = "info"

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "label": self.label,
            "detail": self.detail,
            "severity": self.severity,
        }


def build_death_diagnosis_tags(
    *,
    fights: Sequence[Mapping[str, Any]] | None = None,
    fight_vitals: Sequence[FightVitalsSummary] | None = None,
    spread_points: Sequence[SquadSpreadPoint] | None = None,
    track_points: Sequence[MapTrackPoint] | None = None,
    map_calib: dict[str, Any] | None = None,
    death_t: float | None = None,
    window_sec: float = 25.0,
) -> list[DeathDiagnosisTag]:
    """严格基于已观测交火 血甲 队友距离与安全区数据合成三秒客观死因速诊标签"""
    tags: list[DeathDiagnosisTag] = []
    entry = resolve_map_calib(map_calib)
    span_m = float(entry.get("span_meters") or 2288.84)

    eff_t = death_t
    if eff_t is None:
        if fights:
            eff_t = float(fights[-1].get("t_last", 0.0))
        elif track_points:
            eff_t = float(track_points[-1].t)
        elif spread_points:
            eff_t = float(spread_points[-1].t)
    if eff_t is None:
        return tags

    # 1 终波双向换血比与接战残甲诊断
    if fights and fight_vitals:
        fv_map = {fv.fight_id: fv for fv in fight_vitals}
        last_f = fights[-1]
        if abs(eff_t - float(last_f.get("t_last", -1e9))) <= window_sec + 10.0:
            fv = fv_map.get(int(last_f.get("fight_id", 0)))
            dealt = int(last_f.get("total_damage") or 0)
            if fv is not None and fv.damage_taken >= 25:
                sev = "critical" if dealt < fv.damage_taken * 0.65 else ("info" if dealt >= fv.damage_taken * 1.25 else "warn")
                tags.append(
                    DeathDiagnosisTag(
                        kind="final_trade",
                        label=f"终波换血 {dealt}:{fv.damage_taken}",
                        detail=f"最终交火打出 {dealt} 伤害 承受约 {fv.damage_taken} 伤害",
                        severity=sev,
                    )
                )
            if fv is not None and fv.entry_shield is not None and fv.entry_shield <= 35:
                tags.append(
                    DeathDiagnosisTag(
                        kind="low_entry_shield",
                        label=f"残甲 {fv.entry_shield} 盾接战",
                        detail=f"最终交火起手护甲仅 {fv.entry_shield}",
                        severity="warn",
                    )
                )

    # 2 终局阵型脱节距离诊断
    if spread_points:
        near_pts = [p for p in spread_points if (eff_t - window_sec) <= p.t <= (eff_t + 3.0)]
        dists = [p.nearest_mate_m for p in near_pts if p.nearest_mate_m is not None]
        oor_frames = sum(1 for p in near_pts if p.out_of_range_count > 0 and p.tracked_mates == 0)
        if dists:
            med_d = float(np.median(dists))
            if med_d >= 65.0:
                tags.append(
                    DeathDiagnosisTag(
                        kind="squad_spread",
                        label=f"倒地距队友 {med_d:.0f}m",
                        detail=f"终局前最近队友中位距离 {med_d:.0f} 米",
                        severity="critical" if med_d >= 100.0 else "warn",
                    )
                )
        elif oor_frames >= 3:
            tags.append(
                DeathDiagnosisTag(
                    kind="squad_spread_oor",
                    label="队友超出 200m 脱节",
                    detail="终局前队友箭头持续贴靠小地图外框",
                    severity="critical",
                )
            )

    # 3 终局圈外抗毒倒地诊断 仅在存在已验证安全区坐标时触发
    if track_points:
        near_trk = [
            p
            for p in track_points
            if (eff_t - window_sec) <= p.t <= (eff_t + 3.0)
            and p.minimap_xy is not None
            and p.safe_zone is not None
            and p.minimap_state == "locked"
        ]
        if near_trk:
            last_p = near_trk[-1]
            sz = last_p.safe_zone
            assert last_p.minimap_xy is not None and sz is not None
            dist_c = math.hypot(last_p.minimap_xy[0] - float(sz["cx"]), last_p.minimap_xy[1] - float(sz["cy"]))
            outside_m = (dist_c - float(sz["r"])) * span_m
            if outside_m >= 15.0:
                tags.append(
                    DeathDiagnosisTag(
                        kind="outside_safe_zone",
                        label=f"圈外倒地 距圈边 {outside_m:.0f}m",
                        detail=f"终局锁定轨迹位于安全区外约 {outside_m:.0f} 米",
                        severity="critical",
                    )
                )

    return tags
