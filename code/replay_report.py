"""多局赛后复盘聚合报告引擎 纯读取已封存复盘文件 零重型依赖 不改动数据库"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import statistics
from typing import Any, Sequence
from urllib.parse import quote

import replay_io
from replay_report_render import (
    DEFENSE_LABELS,
    _render_trend_svgs,
    render_report_html,
    render_report_markdown,
)

__all__ = [
    "collect_sealed_replays",
    "build_multi_match_report",
    "render_report_markdown",
    "render_report_html",
]

_RING_STRATEGY_ORDER: tuple[tuple[str, str], ...] = (
    ("early_hold", "提前占位"),
    ("wait_rotate", "等待期进圈"),
    ("edge_rotate", "缩圈贴边"),
    ("outside_play", "圈外拉扯"),
)
_RING_STRATEGY_LABELS: dict[str, str] = dict(_RING_STRATEGY_ORDER)

_FORMATION_ORDER: tuple[tuple[str, str], ...] = (
    ("tight", "紧密抱团"),
    ("flank", "侧翼展开"),
    ("inline", "前后纵深"),
    ("spread", "阵型分散"),
)

_DURATION_BUCKETS: tuple[tuple[str, str], ...] = (
    ("fast", "速决 ≤15s"),
    ("standard", "标准 15–30s"),
    ("prolonged", "拖延 >30s"),
)

_TACTIC_LABELS: tuple[str, ...] = (
    "poke_pressure",
    "crack_pressure",
    "knock_push",
    "counter_relief",
)

_SOURCE_LABELS: dict[str, str] = {
    "offline_video": "录像离线分析",
    "inmatch_buffer": "局内自动封存",
    "liveapi": "自定义赛日志",
}

_PRINCIPLE4_NOTE = (
    "本报告仅基于第一视角轨迹、安全区几何与已观测交战事件生成；"
    "不包含未露面敌队布防、控制台扫描次数、物资库存、队友独立单杀与队内语音信息。"
)


def _median_or_none(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    return round(float(statistics.median(vals)), 2)


def _mean_or_none(vals: Sequence[float], digits: int = 1) -> float | None:
    if not vals:
        return None
    return round(float(sum(vals) / len(vals)), digits)


def _rate_or_none(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(float(num) / float(den), 3)


def _fmt_pct(rate: float | None) -> str:
    if rate is None:
        return "—"
    return f"{round(float(rate) * 100)}%"


def _fmt_clock(sec: float | int | None) -> str:
    s = max(0, int(round(float(sec or 0.0))))
    m, r = divmod(s, 60)
    return f"{m}:{r:02d}"


def _entry_legend_label(replay: dict[str, Any], fallback: str = "") -> str:
    match = replay.get("match") if isinstance(replay.get("match"), dict) else {}
    for key in ("legend_zh", "legend", "legend_en"):
        val = str(match.get(key) or "").strip()
        if val:
            return val
    return str(fallback or "").strip() or "未知传奇"


def _entry_placement(replay: dict[str, Any]) -> int | None:
    match = replay.get("match") if isinstance(replay.get("match"), dict) else {}
    val = match.get("placement")
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        iv = int(val)
        return iv if 1 <= iv <= 30 else None
    if isinstance(val, str) and val.strip().isdigit():
        iv = int(val.strip())
        return iv if 1 <= iv <= 30 else None
    return None


def _entry_sort_ts(replay: dict[str, Any], fallback: str = "") -> str:
    ended = str(replay.get("ended_at") or "").strip()
    if ended:
        return ended
    return str(fallback or "").strip()


def _entry_when_label(sort_ts: str, fallback: str = "") -> str:
    if fallback:
        return fallback
    if len(sort_ts) >= 16 and "T" in sort_ts:
        return sort_ts[5:16].replace("T", " ")
    if len(sort_ts) >= 16:
        return sort_ts[5:16]
    return sort_ts or "—"


def _entry_quality_score(entry: dict[str, Any]) -> tuple[int, int, int]:
    is_3p = 1 if entry.get("vitals_scope") == "full_3p_shields" else 0
    has_traj = 1 if entry.get("has_trajectory") else 0
    is_video = 1 if entry.get("source_kind") == "video" else 0
    return (is_3p, has_traj, is_video)


def _jump_url_for(video_id: str | None, match_id: int | None, t_start: float | None = None) -> str:
    t_part = f"&t={max(0, int(t_start))}" if t_start is not None else ""
    if video_id:
        return f"/recordings/replay/view?v={quote(str(video_id), safe='/')}{t_part}"
    if match_id:
        return f"/recordings/replay/view?match_id={int(match_id)}{t_part}"
    return "/recordings/replay/view"


def _episode_has_counter(ep: dict[str, Any]) -> bool:
    if ep.get("linked_counter_id") is not None:
        return True
    if ep.get("counter_fire") is True:
        return True
    cd = ep.get("counter_damage")
    return isinstance(cd, (int, float)) and float(cd) > 0


def _match_has_respawn(replay: dict[str, Any]) -> bool:
    segs = replay.get("segments") if isinstance(replay.get("segments"), list) else []
    if len(segs) > 1:
        return True
    evs = replay.get("events") if isinstance(replay.get("events"), list) else []
    return any(isinstance(ev, dict) and str(ev.get("type") or ev.get("kind") or "") == "respawned" for ev in evs)


def _primary_weapon_of_fight(fw: dict[str, Any], replay: dict[str, Any]) -> str:
    lbl = str(fw.get("primary_weapon_label") or fw.get("primary_weapon") or "").strip()
    if lbl:
        return lbl
    holds = fw.get("weapon_holds") if isinstance(fw.get("weapon_holds"), list) else None
    if holds is None:
        holds = replay.get("weapon_holds") if isinstance(replay.get("weapon_holds"), list) else []
    if not holds:
        return ""
    ft0 = float(fw.get("t_start") or 0.0)
    ft1 = max(ft0, float(fw.get("t_last") or ft0))
    best_name = ""
    best_ov = 0.0
    for item in holds:
        if not isinstance(item, dict):
            continue
        name = str(item.get("label") or item.get("weapon_zh") or item.get("weapon") or "").strip()
        if not name:
            continue
        hs = item.get("t_start")
        he = item.get("t_end")
        if isinstance(hs, (int, float)) and isinstance(he, (int, float)):
            ov = min(ft1, float(he)) - max(ft0, float(hs))
            if ov > best_ov:
                best_ov = ov
                best_name = name
        elif not best_name and fw.get("weapon_holds") is not None:
            best_name = name
    return best_name


def _summarize_pressure_pure(
    def_episodes: Sequence[dict[str, Any]],
    off_episodes: Sequence[dict[str, Any]],
    armor_swaps: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """纯标准库汇总攻防压力分层表 保证多局报告冷启动零 numpy 依赖"""
    defense_by_level: dict[str, dict[str, Any]] = {}
    for lvl in ("L1", "L2", "L3", "L4"):
        grp = [e for e in def_episodes if e.get("peak_level") == lvl]
        if not grp:
            continue
        non_cens = [e for e in grp if e.get("outcome") != "censored"]
        den = len(non_cens)
        resets = [e for e in non_cens if e.get("outcome") == "reset_success"]
        cas = [e for e in non_cens if e.get("outcome") == "casualty"]
        cw = [e for e in non_cens if e.get("outcome") == "counter_win"]
        s15 = [e["survive_15s"] for e in grp if e.get("survive_15s") is not None]
        s30 = [e["survive_30s"] for e in grp if e.get("survive_30s") is not None]
        rev = [e for e in non_cens if e.get("reversed_to_offense")]
        in_ring_flags = [e["inside_ring"] for e in grp if isinstance(e.get("inside_ring"), bool)]
        row: dict[str, Any] = {
            "count": len(grp),
            "reset_rate": _rate_or_none(len(resets), den),
            "casualty_rate": _rate_or_none(len(cas), den),
            "counter_win_rate": _rate_or_none(len(cw), den),
            "median_reset_sec": _median_or_none(
                [float(e["reset_sec"]) for e in resets if e.get("reset_sec") is not None]
            ),
            "median_ttc_sec": _median_or_none(
                [float(e["ttc_sec"]) for e in cas if e.get("ttc_sec") is not None]
            ),
            "survive_15s_rate": _rate_or_none(sum(1 for x in s15 if x), len(s15)),
            "survive_30s_rate": _rate_or_none(sum(1 for x in s30 if x), len(s30)),
            "reversal_rate": _rate_or_none(len(rev), den),
            "counter_rate": _rate_or_none(sum(1 for e in grp if _episode_has_counter(e)), len(grp)),
            "outside_ring_rate": _rate_or_none(sum(1 for x in in_ring_flags if not x), len(in_ring_flags)),
            "unanswered_rate": None,
        }
        if lvl == "L4":
            unans = sum(1 for e in grp if e.get("l4_subtype") == "L4_unanswered")
            row["unanswered"] = unans
            row["traded"] = sum(1 for e in grp if e.get("l4_subtype") == "L4_trade")
            row["unanswered_rate"] = _rate_or_none(unans, len(grp))
        defense_by_level[lvl] = row

    def _off_bucket(cls_name: str) -> dict[str, Any]:
        grp = [e for e in off_episodes if e.get("engagement_class") == cls_name]
        o1 = [e for e in grp if e.get("peak_level") == "O1"]
        o2 = [e for e in grp if e.get("peak_level") == "O2"]
        o3 = [e for e in grp if e.get("peak_level") == "O3"]
        cracked_eps = [e for e in grp if int(e.get("cracks_audio") or 0) > 0]
        cracked_to_knock = [
            e for e in cracked_eps if e.get("peak_level") == "O3" or e.get("outcome") in ("converted", "finished")
        ]
        o3_fin = [e for e in o3 if e.get("outcome") == "finished"]
        return {
            "O1_count": len(o1),
            "O2_count": len(o2),
            "O3_count": len(o3),
            "crack_to_knock_rate": _rate_or_none(len(cracked_to_knock), len(cracked_eps)),
            "knock_to_finish_rate": _rate_or_none(len(o3_fin), len(o3)),
            "median_knock_to_finish_sec": _median_or_none(
                [float(e["knock_to_finish_sec"]) for e in o3_fin if e.get("knock_to_finish_sec") is not None]
            ),
            "median_push_sync": _median_or_none(
                [float(e["push_sync"]) for e in grp if e.get("push_sync") is not None]
            ),
            "median_push_latency_sec": _median_or_none(
                [float(e["push_latency_sec"]) for e in grp if e.get("push_latency_sec") is not None]
            ),
        }

    l2plus_alive = [
        e for e in def_episodes if e.get("peak_level") in ("L2", "L3", "L4") and e.get("self_alive_at_onset")
    ]
    counters = [e for e in off_episodes if e.get("tactic_type") == "counter_relief"]
    counters_valid = [e for e in counters if e.get("outcome") != "censored"]
    c_succ = [
        e for e in counters_valid if e.get("outcome") in ("counter_reversal", "relief_and_reset", "relief_stalled")
    ]
    c_rev = [e for e in counters_valid if e.get("outcome") == "counter_reversal"]

    l23_with = [
        e for e in def_episodes
        if e.get("peak_level") in ("L2", "L3") and e.get("outcome") != "censored" and e.get("linked_counter_id") is not None
    ]
    l23_without = [
        e for e in def_episodes
        if e.get("peak_level") in ("L2", "L3") and e.get("outcome") != "censored" and e.get("linked_counter_id") is None
    ]
    s15_with = [e["survive_15s"] for e in l23_with if e.get("survive_15s") is not None]
    s15_without = [e["survive_15s"] for e in l23_without if e.get("survive_15s") is not None]

    return {
        "defense_by_level": defense_by_level,
        "offense_commit": _off_bucket("commit"),
        "offense_poke": _off_bucket("poke"),
        "tactic_counts": {k: sum(1 for e in off_episodes if e.get("tactic_type") == k) for k in _TACTIC_LABELS},
        "counter_relief": {
            "l2plus_alive_episodes": len(l2plus_alive),
            "counter_count": len(counters),
            "counter_fire_rate": _rate_or_none(len(counters), len(l2plus_alive)),
            "success_count": len(c_succ),
            "success_rate": _rate_or_none(len(c_succ), len(counters_valid)),
            "reversal_count": len(c_rev),
            "reversal_rate": _rate_or_none(len(c_rev), len(counters_valid)),
            "reset_rate_with_counter": _rate_or_none(sum(1 for e in l23_with if e.get("outcome") == "reset_success"), len(l23_with)),
            "reset_rate_without_counter": _rate_or_none(sum(1 for e in l23_without if e.get("outcome") == "reset_success"), len(l23_without)),
            "survive_15s_with_counter": _rate_or_none(sum(1 for x in s15_with if x), len(s15_with)),
            "survive_15s_without_counter": _rate_or_none(sum(1 for x in s15_without if x), len(s15_without)),
        },
        "armor_swaps": len(armor_swaps),
    }


def collect_sealed_replays(
    recording_items: Sequence[dict[str, Any]] = (),
    *,
    base_dir: Path | None = None,
    include_by_match: bool = True,
) -> list[dict[str, Any]]:
    """收集录像侧车与局内封存目录的已封存复盘并按对局去重"""
    collected: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    rec_candidates: list[tuple[dict[str, Any], Path, dict[str, Any] | None]] = []
    match_candidates: list[tuple[dict[str, Any], Path]] = []
    paths_to_load: list[Path] = []

    for rec in recording_items or ():
        vpath = rec.get("path")
        if not isinstance(vpath, Path):
            continue
        sidecar = replay_io.replay_path_for_video(vpath)
        if not sidecar.is_file():
            continue
        try:
            r_sidecar = sidecar.resolve()
        except OSError:
            continue
        if r_sidecar in seen_paths:
            continue
        seen_paths.add(r_sidecar)
        preloaded = rec.get("replay_summary") if isinstance(rec.get("replay_summary"), dict) else None
        if preloaded is None:
            paths_to_load.append(r_sidecar)
        rec_candidates.append((rec, r_sidecar, preloaded))

    if include_by_match:
        idx_dir = replay_io.by_match_dir(base_dir)
        root_dir = replay_io.replays_root(base_dir)
        if idx_dir.is_dir():
            root_resolved = root_dir.resolve()
            for idx_file in sorted(idx_dir.glob("*.json"), reverse=True):
                try:
                    idx = json.loads(idx_file.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(idx, dict) or not idx.get("sealed"):
                    continue
                rel = idx.get("file")
                if not isinstance(rel, str) or not rel or "/" in rel or "\\" in rel or ".." in rel:
                    continue
                target = (root_dir / rel).resolve()
                if target.parent != root_resolved or target in seen_paths or not target.is_file():
                    continue
                seen_paths.add(target)
                paths_to_load.append(target)
                match_candidates.append((idx, target))

    # 一次性批量读取全部轻量摘要 避免循环内反复读取并重写汇总索引
    summaries = replay_io.load_replay_summaries(paths_to_load, base_dir=base_dir) if paths_to_load else {}

    for rec, r_sidecar, preloaded in rec_candidates:
        data = preloaded if preloaded is not None else summaries.get(str(r_sidecar))
        if not isinstance(data, dict):
            continue
        vpath = rec["path"]
        summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
        pressure = data.get("pressure") if isinstance(data.get("pressure"), dict) else {}
        sort_ts = _entry_sort_ts(data, str(rec.get("sort_ts") or ""))
        collected.append({
            "key": f"video:{rec.get('id') or vpath.stem}",
            "source_kind": "video",
            "video_id": str(rec.get("id") or ""),
            "match_id": rec.get("match_id"),
            "title": str(rec.get("title") or _entry_legend_label(data)),
            "when": _entry_when_label(sort_ts, str(rec.get("when") or "")),
            "sort_ts": sort_ts,
            "map_slug": str(data.get("map_slug") or "").split("__", 1)[0] or None,
            "map_label": str(data.get("map_label") or rec.get("map") or "未知地图"),
            "legend": _entry_legend_label(data, str(rec.get("legend") or rec.get("title") or "")),
            "duration": float(data.get("duration") or rec.get("duration") or 0.0),
            "source": str(data.get("source") or "offline_video"),
            "analysis_revision": int(data.get("analysis_revision") or 1),
            "vitals_scope": str(pressure.get("squad_vitals_scope") or "no_vitals"),
            "has_trajectory": bool(summary.get("has_trajectory")),
            "replay": data,
        })

    for idx, target in match_candidates:
        data = summaries.get(str(target))
        if not isinstance(data, dict):
            continue
        mid = idx.get("match_id")
        summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
        pressure = data.get("pressure") if isinstance(data.get("pressure"), dict) else {}
        sort_ts = _entry_sort_ts(data, str(idx.get("linked_at") or ""))
        collected.append({
            "key": f"match:{mid}" if mid else f"file:{target.stem}",
            "source_kind": "match",
            "video_id": None,
            "match_id": int(mid) if isinstance(mid, int) else None,
            "title": _entry_legend_label(data),
            "when": _entry_when_label(sort_ts),
            "sort_ts": sort_ts,
            "map_slug": str(data.get("map_slug") or "").split("__", 1)[0] or None,
            "map_label": str(data.get("map_label") or "未知地图"),
            "legend": _entry_legend_label(data),
            "duration": float(data.get("duration") or 0.0),
            "source": str(data.get("source") or "inmatch_buffer"),
            "analysis_revision": int(data.get("analysis_revision") or 1),
            "vitals_scope": str(pressure.get("squad_vitals_scope") or "no_vitals"),
            "has_trajectory": bool(summary.get("has_trajectory")),
            "replay": data,
        })

    # 对录像侧车与局内自动封存的同一局按时间戳 地图与伤害去重 优先保留更完整记录
    deduped: list[dict[str, Any]] = []
    by_sig: dict[tuple[str, str, int | None], int] = {}
    for entry in collected:
        r = entry["replay"]
        s = r.get("summary") if isinstance(r.get("summary"), dict) else {}
        ts_min = entry["sort_ts"][:15] if len(entry["sort_ts"]) >= 15 else entry["key"]
        sig = (ts_min, str(entry.get("map_slug") or ""), s.get("final_damage"))
        if sig in by_sig:
            pos = by_sig[sig]
            if _entry_quality_score(entry) > _entry_quality_score(deduped[pos]):
                deduped[pos] = entry
        else:
            by_sig[sig] = len(deduped)
            deduped.append(entry)

    deduped.sort(key=lambda e: (e["sort_ts"], e["key"]), reverse=True)
    return deduped


def _aggregate_ring_records(
    records: Sequence[dict[str, Any]],
    *,
    spectate_rounds: int,
    is_macro: bool,
) -> dict[str, Any]:
    total = len(records)
    rows: list[dict[str, Any]] = []
    for key, label in _RING_STRATEGY_ORDER:
        grp = [r for r in records if r["rd"].get("enter_timing_key") == key]
        if not grp:
            continue
        in_ratios = [float(r["rd"]["inside_ratio"]) for r in grp if isinstance(r["rd"].get("inside_ratio"), (int, float))]
        edge_ms = [float(r["rd"]["median_edge_m"]) for r in grp if isinstance(r["rd"].get("median_edge_m"), (int, float))]
        f_in = sum(int(r["rd"].get("fights_inside") or 0) for r in grp)
        f_out = sum(int(r["rd"].get("fights_outside") or 0) for r in grp)

        # 观战圈次绝不混入个人交战伤害 换血比与减员统计
        combat_grp = [r for r in grp if not r["is_spectate"]]
        f_dmgs: list[float] = []
        tr_dealt = 0
        tr_taken = 0
        l2_non_cens = 0
        l2_cas = 0
        l2_rst = 0
        for r in combat_grp:
            for fw in r["fights"]:
                d_val = int(fw.get("total_damage") or 0)
                f_dmgs.append(float(d_val))
                tk = fw.get("damage_taken")
                if isinstance(tk, (int, float)) and tk >= 0:
                    tr_dealt += d_val
                    tr_taken += int(tk)
            for ep in r["def_eps"]:
                if ep.get("peak_level") in ("L2", "L3", "L4") and ep.get("outcome") != "censored":
                    l2_non_cens += 1
                    if ep.get("outcome") == "casualty":
                        l2_cas += 1
                    elif ep.get("outcome") == "reset_success":
                        l2_rst += 1

        row: dict[str, Any] = {
            "key": key,
            "label": label,
            "count": len(grp),
            "share": _rate_or_none(len(grp), total),
            "avg_inside_ratio": _mean_or_none(in_ratios, digits=3),
            "avg_edge_m": _mean_or_none(edge_ms, digits=1),
            "fights_inside": f_in,
            "fights_outside": f_out,
            "combat_rounds": len(combat_grp),
            "avg_fight_damage": _mean_or_none(f_dmgs, digits=0),
            "trade_ratio": round(tr_dealt / tr_taken, 2) if tr_taken > 0 else None,
            "l2plus_casualty_rate": _rate_or_none(l2_cas, l2_non_cens),
            "l2plus_reset_rate": _rate_or_none(l2_rst, l2_non_cens),
        }
        if is_macro:
            uniq_matches: dict[str, dict[str, Any]] = {r["match_key"]: r for r in grp}
            m_vals = list(uniq_matches.values())
            row["reach_r3_rate"] = _rate_or_none(sum(1 for m in m_vals if m["reached_r3"]), len(m_vals))
            row["respawn_rate"] = _rate_or_none(sum(1 for m in m_vals if m["has_respawn"]), len(m_vals))
        rows.append(row)

    return {
        "total_rounds": total,
        "spectate_rounds": spectate_rounds,
        "strategies": rows,
    }


def _build_macro_to_micro(match_ring_meta: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {"early_hold": [], "late_or_edge": []}
    for mm in match_ring_meta:
        dom = mm.get("macro_dominant")
        if dom == "early_hold":
            buckets["early_hold"].append(mm)
        elif dom in ("wait_rotate", "edge_rotate", "outside_play"):
            buckets["late_or_edge"].append(mm)

    labels = {"early_hold": "大圈提前占位", "late_or_edge": "大圈晚进或贴边"}
    out: list[dict[str, Any]] = []
    for key in ("early_hold", "late_or_edge"):
        grp = buckets[key]
        if not grp:
            continue
        micro_total = sum(m["micro_total"] for m in grp)
        micro_early = sum(m["micro_early"] for m in grp)
        m_dealt = sum(m["micro_dealt"] for m in grp)
        m_taken = sum(m["micro_taken"] for m in grp)
        places = [int(m["placement"]) for m in grp if isinstance(m.get("placement"), int)]
        out.append({
            "key": key,
            "label": labels[key],
            "matches": len(grp),
            "reach_r3_rate": _rate_or_none(sum(1 for m in grp if m["reached_r3"]), len(grp)),
            "micro_early_hold_rate": _rate_or_none(micro_early, micro_total),
            "micro_trade_ratio": round(m_dealt / m_taken, 2) if m_taken > 0 else None,
            "top5_rate": _rate_or_none(sum(1 for p in places if p <= 5), len(places)),
            "placement_samples": len(places),
            "avg_placement": _mean_or_none([float(p) for p in places], digits=1),
        })
    return out


def _aggregate_dim_rows(match_dim_records: Sequence[dict[str, Any]], key_field: str, label_field: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in match_dim_records:
        k = str(rec.get(key_field) or "").strip()
        if not k or k in ("未知地图", "未知传奇"):
            continue
        grouped.setdefault(k, []).append(rec)

    rows: list[dict[str, Any]] = []
    for k, grp in grouped.items():
        dmgs = [float(r["damage"]) for r in grp if isinstance(r.get("damage"), (int, float))]
        kills = [float(r["kills"]) for r in grp if isinstance(r.get("kills"), (int, float))]
        dealt = sum(int(r["trade_dealt"]) for r in grp)
        taken = sum(int(r["trade_taken"]) for r in grp)
        fights = sum(int(r["fights_count"]) for r in grp)
        prod = sum(int(r["prod_fights"]) for r in grp)
        l2_den = sum(int(r["l2_non_cens"]) for r in grp)
        l2_cas = sum(int(r["l2_cas"]) for r in grp)
        micro_t = sum(int(r["micro_total"]) for r in grp)
        micro_e = sum(int(r["micro_early"]) for r in grp)
        rows.append({
            "key": k,
            "label": str(grp[0].get(label_field) or k),
            "matches": len(grp),
            "small_sample": len(grp) < 2,
            "avg_damage": _mean_or_none(dmgs, digits=0),
            "avg_kills": _mean_or_none(kills, digits=1),
            "trade_ratio": round(dealt / taken, 2) if taken > 0 else None,
            "productive_rate": _rate_or_none(prod, fights),
            "l2plus_casualty_rate": _rate_or_none(l2_cas, l2_den),
            "micro_early_hold_rate": _rate_or_none(micro_e, micro_t),
        })
    rows.sort(key=lambda r: (-r["matches"], r["label"]))
    return rows


def _prior_ring_context(t_start: float, observed_rings: Sequence[dict[str, Any]]) -> str:
    best: dict[str, Any] | None = None
    for rd in observed_rings:
        if rd.get("scope") == "spectating_no_pos":
            continue
        rt0 = float(rd.get("t_start") or 0.0)
        rt1 = float(rd.get("t_end") or rt0)
        if rt0 - 2.0 <= t_start <= rt1 + 2.0:
            best = rd
            break
        if rt0 <= t_start:
            best = rd
    if not best:
        return "无安全区观测"
    rnum = int(best.get("round") or 0)
    t_key = str(best.get("enter_timing_key") or "")
    t_lbl = str(best.get("enter_timing") or _RING_STRATEGY_LABELS.get(t_key) or "已观测")
    return f"R{rnum} {t_lbl}" if rnum > 0 else t_lbl


def _build_insights(
    *,
    match_count: int,
    overview: dict[str, Any],
    defense: dict[str, Any],
    offense: dict[str, Any],
    rings: dict[str, Any],
    formations: Sequence[dict[str, Any]],
    fight_durations: Sequence[dict[str, Any]],
    match_rows: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if match_count <= 0:
        return out

    # 1 抗压反打化解与纯躲拉电对照
    cr = offense.get("counter_relief") or {}
    r_with = cr.get("reset_rate_with_counter")
    r_without = cr.get("reset_rate_without_counter")
    if r_with is not None and r_without is not None and (cr.get("counter_count") or 0) >= 2:
        diff_pp = round((float(r_with) - float(r_without)) * 100)
        if diff_pp >= 10:
            out.append({
                "tone": "good",
                "title": f"L2–L3 承压反打重整率高出 {diff_pp}%",
                "detail": f"同等碎甲承压下，有反打牵制时重整成功率 {_fmt_pct(r_with)}，纯躲避拉电为 {_fmt_pct(r_without)}。",
            })
        elif diff_pp <= -10:
            out.append({
                "tone": "warn",
                "title": f"碎甲强行反打拉低重整率 {abs(diff_pp)}%",
                "detail": f"L2–L3 承压时反打重整率 {_fmt_pct(r_with)}，低于优先躲避拉电的 {_fmt_pct(r_without)}，可优先找掩体稳住血甲。",
            })

    # 2 L2 以上防守减员与重整节奏
    l2_cnt = int(defense.get("total_l2plus") or 0)
    l2_cas = defense.get("l2plus_casualty_rate")
    l2_rst = defense.get("l2plus_median_reset_sec")
    if l2_cnt >= 3 and l2_cas is not None:
        if float(l2_cas) >= 0.45:
            out.append({
                "tone": "warn",
                "title": f"碎甲后减员率偏高（{_fmt_pct(l2_cas)}）",
                "detail": f"共 {l2_cnt} 次 L2 以上承压，15 秒零减员率 {_fmt_pct(defense.get('l2plus_survive_15s_rate'))}"
                + (f"，成功重整中位耗时 {l2_rst} 秒。" if l2_rst is not None else "。"),
            })
        elif float(l2_cas) <= 0.25:
            out.append({
                "tone": "good",
                "title": f"团队承压韧性稳健（减员率仅 {_fmt_pct(l2_cas)}）",
                "detail": f"共 {l2_cnt} 次 L2 以上承压，重整成功率 {_fmt_pct(defense.get('l2plus_reset_rate'))}"
                + (f"，中位重整 {l2_rst} 秒。" if l2_rst is not None else "。"),
            })

    # 3 前后半程伤害与换血走势对比
    if match_count >= 6:
        chrono = list(reversed(match_rows))
        mid = len(chrono) // 2
        early_half, late_half = chrono[:mid], chrono[mid:]
        e_dmgs = [float(r["damage"]) for r in early_half if isinstance(r.get("damage"), (int, float))]
        l_dmgs = [float(r["damage"]) for r in late_half if isinstance(r.get("damage"), (int, float))]
        if len(e_dmgs) >= 2 and len(l_dmgs) >= 2:
            e_avg, l_avg = sum(e_dmgs) / len(e_dmgs), sum(l_dmgs) / len(l_dmgs)
            delta = int(round(l_avg - e_avg))
            if abs(delta) >= 120:
                tone = "good" if delta > 0 else "warn"
                direction = "上升" if delta > 0 else "回落"
                e_tr = sum(r["trade_dealt"] for r in early_half) / max(1, sum(r["trade_taken"] for r in early_half))
                l_tr = sum(r["trade_dealt"] for r in late_half) / max(1, sum(r["trade_taken"] for r in late_half))
                tr_note = (
                    f"，换血比由 {e_tr:.2f}× 变为 {l_tr:.2f}×。"
                    if sum(r["trade_taken"] for r in early_half) > 0 and sum(r["trade_taken"] for r in late_half) > 0
                    else "。"
                )
                out.append({
                    "tone": tone,
                    "title": f"后半程场均伤害{direction} {abs(delta)}",
                    "detail": f"前 {len(early_half)} 局场均 {int(round(e_avg))}，后 {len(late_half)} 局场均 {int(round(l_avg))}{tr_note}",
                })

    # 4 3v3 拖延交火减员风险
    fd_map = {b["key"]: b for b in fight_durations}
    fd_fast = fd_map.get("fast")
    fd_slow = fd_map.get("prolonged")
    if fd_slow and fd_slow["fights"] >= 3 and fd_slow.get("l2plus_casualty_rate") is not None:
        sc = float(fd_slow["l2plus_casualty_rate"])
        fc = float(fd_fast["l2plus_casualty_rate"]) if fd_fast and fd_fast.get("l2plus_casualty_rate") is not None else None
        if (fc is not None and sc >= fc + 0.15) or (fc is None and sc >= 0.45):
            cmp_txt = f"，高于速决（≤15s）的 {_fmt_pct(fc)}" if fc is not None else ""
            out.append({
                "tone": "warn",
                "title": f"超过 30 秒交火减员率偏高（{_fmt_pct(sc)}）",
                "detail": f"拖延战共 {fd_slow['fights']} 波{cmp_txt}，若 20–30 秒内无法形成人数差可评估拉脱重整。",
            })

    # 5 大圈向小圈传导效应
    m2m = {r["key"]: r for r in (rings.get("macro_to_micro") or [])}
    me = m2m.get("early_hold")
    ml = m2m.get("late_or_edge")
    if me and ml and me["matches"] >= 2 and ml["matches"] >= 2:
        er, lr = me.get("micro_early_hold_rate"), ml.get("micro_early_hold_rate")
        if er is not None and lr is not None and (float(er) - float(lr)) >= 0.15:
            out.append({
                "tone": "good",
                "title": "大圈提前占位带动小圈站位",
                "detail": f"大圈提前占位组小圈提前占位率 {_fmt_pct(er)}，高于晚进或贴边组的 {_fmt_pct(lr)}。",
            })

    # 6 交火阵型对比 紧密协同 vs 阵型脱节
    by_form = {f["key"]: f for f in formations}
    f_tight, f_spread = by_form.get("tight"), by_form.get("spread")
    if f_tight and f_spread and f_tight["fights"] >= 2 and f_spread["fights"] >= 2:
        tr_t, tr_s = f_tight.get("trade_ratio"), f_spread.get("trade_ratio")
        if tr_t is not None and tr_s is not None and tr_t >= tr_s + 0.35:
            out.append({
                "tone": "warn",
                "title": f"阵型脱节换血明显吃亏（{tr_s:.2f}× vs {tr_t:.2f}×）",
                "detail": f"紧密协同 {f_tight['fights']} 波换血比 {tr_t:.2f}×，阵型脱节 {f_spread['fights']} 波仅 {tr_s:.2f}×。",
            })

    # 7 样本不足或兜底摘要
    if match_count < 3:
        out.append({
            "tone": "info",
            "title": f"当前仅纳入 {match_count} 局，统计趋势仅供参考",
            "detail": "批量分析更多本机录像后，走势图、大圈传导与阵型换血对比会更稳定。",
        })
    elif not out and overview.get("overall_trade_ratio") is not None:
        out.append({
            "tone": "info",
            "title": f"近 {match_count} 局整体换血比 {overview['overall_trade_ratio']:.2f}×",
            "detail": f"场均伤害 {overview['avg_damage']}，场均 {overview['avg_fights']} 波交火，有效交火率 {_fmt_pct(overview.get('productive_fight_rate'))}。",
        })

    return out[:5]


def build_multi_match_report(
    entries: Sequence[dict[str, Any]],
    *,
    limit: int = 20,
    map_filter: str = "",
    legend_filter: str = "",
    source_filter: str = "",
) -> dict[str, Any]:
    """按筛选条件聚合多局已封存复盘 生成完整结构化诊断报告"""
    all_entries = list(entries or ())

    maps_seen: dict[str, str] = {}
    legends_seen: set[str] = set()
    for e in all_entries:
        ms = e.get("map_slug")
        ml = str(e.get("map_label") or "").strip()
        if ms and ml and ml != "未知地图":
            maps_seen.setdefault(str(ms), ml)
        lg = str(e.get("legend") or "").strip()
        if lg and lg != "未知传奇":
            legends_seen.add(lg)

    clean_map = (map_filter or "").strip().lower()
    clean_legend = (legend_filter or "").strip()
    clean_source = (source_filter or "").strip().lower()

    filtered: list[dict[str, Any]] = []
    for e in all_entries:
        if clean_map and str(e.get("map_slug") or "").lower() != clean_map:
            continue
        if clean_legend and str(e.get("legend") or "") != clean_legend:
            continue
        if clean_source == "video" and e.get("source_kind") != "video":
            continue
        if clean_source == "inmatch" and e.get("source_kind") == "video":
            continue
        filtered.append(e)

    eff_limit = int(limit) if isinstance(limit, int) and limit > 0 else 0
    picked = filtered[:eff_limit] if eff_limit > 0 else filtered

    dmgs: list[float] = []
    kills_list: list[float] = []
    fight_counts: list[float] = []
    fight_dmgs: list[float] = []
    tot_dealt_for_trade = 0
    tot_taken_for_trade = 0
    tot_fights = 0
    tot_prod_fights = 0
    tot_knocks = 0
    tot_enemy_cracks = 0
    tot_self_breaks = 0
    tot_dur = 0.0

    all_def_eps: list[dict[str, Any]] = []
    all_off_eps: list[dict[str, Any]] = []
    all_armor_swaps: list[dict[str, Any]] = []
    macro_records: list[dict[str, Any]] = []
    micro_records: list[dict[str, Any]] = []
    macro_spectate_cnt = 0
    micro_spectate_cnt = 0
    match_ring_meta: list[dict[str, Any]] = []
    match_dim_records: list[dict[str, Any]] = []
    weapon_buckets: dict[str, list[dict[str, Any]]] = {}
    dur_buckets: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in _DURATION_BUCKETS}
    form_buckets: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in _FORMATION_ORDER}
    highlight_cands: list[tuple[float, dict[str, Any]]] = []
    casualty_cands: list[tuple[tuple[int, float, float], dict[str, Any]]] = []

    full_3p_count = 0
    traj_count = 0
    ring_match_count = 0
    form_match_count = 0
    match_rows: list[dict[str, Any]] = []

    for e in picked:
        data = e["replay"]
        summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
        fights = [fw for fw in (data.get("fights") or []) if isinstance(fw, dict)]
        events = [ev for ev in (data.get("events") or []) if isinstance(ev, dict)]
        rings_list = [rd for rd in (data.get("ring_decisions") or []) if isinstance(rd, dict)]
        pressure = data.get("pressure") if isinstance(data.get("pressure"), dict) else {}
        eps = [ep for ep in (pressure.get("episodes") or []) if isinstance(ep, dict)]
        swaps = [sw for sw in (pressure.get("armor_swap_events") or []) if isinstance(sw, dict)]
        def_m = [ep for ep in eps if ep.get("side") == "defense"]
        off_m = [ep for ep in eps if ep.get("side") == "offense"]

        dur = float(e.get("duration") or 0.0)
        tot_dur += dur
        if e.get("vitals_scope") == "full_3p_shields":
            full_3p_count += 1
        if e.get("has_trajectory"):
            traj_count += 1

        fdmg = summary.get("final_damage")
        if isinstance(fdmg, (int, float)):
            dmgs.append(float(fdmg))
        fkills = summary.get("final_kills")
        if isinstance(fkills, (int, float)):
            kills_list.append(float(fkills))
        fight_counts.append(float(len(fights)))
        tot_fights += len(fights)
        tot_knocks += int(summary.get("knocks_count") or 0)
        tot_enemy_cracks += int(summary.get("enemy_shield_cracks") or 0)
        if isinstance(summary.get("self_shield_breaks"), (int, float)):
            tot_self_breaks += int(summary["self_shield_breaks"])

        observed_rings = [rd for rd in rings_list if rd.get("observed")]
        has_respawn = _match_has_respawn(data)
        max_r2_end = max(
            (float(rd.get("t_end") or 0.0) for rd in observed_rings if int(rd.get("round") or 0) in (1, 2)),
            default=0.0,
        )
        reached_r3 = any(int(rd.get("round") or 0) >= 3 for rd in observed_rings) or (
            max_r2_end > 0 and dur >= max_r2_end + 15.0
        )

        # 大圈与小圈决策聚合 严格区分观战队友圈次
        m_macro_strats: list[str] = []
        m_micro_total = 0
        m_micro_early = 0
        m_micro_dealt = 0
        m_micro_taken = 0
        if observed_rings:
            ring_match_count += 1
            for rd in observed_rings:
                rnum = int(rd.get("round") or 0)
                scope = str(rd.get("scope") or "self")
                if scope == "spectating_no_pos":
                    if 1 <= rnum <= 2:
                        macro_spectate_cnt += 1
                    elif rnum >= 3:
                        micro_spectate_cnt += 1
                    continue
                is_spec = scope == "squad_spectate"
                rt0 = float(rd.get("t_start") or 0.0)
                rt1 = float(rd.get("t_end") or rt0)
                r_fights = [fw for fw in fights if rt0 - 2.0 <= float(fw.get("t_start") or 0.0) <= rt1 + 2.0]
                r_defs = [ep for ep in def_m if rt0 - 2.0 <= float(ep.get("t_onset") or 0.0) <= rt1 + 2.0]
                rec = {
                    "match_key": e["key"],
                    "rd": rd,
                    "is_spectate": is_spec,
                    "fights": r_fights,
                    "def_eps": r_defs,
                    "reached_r3": reached_r3,
                    "has_respawn": has_respawn,
                }
                if 1 <= rnum <= 2:
                    if is_spec:
                        macro_spectate_cnt += 1
                    macro_records.append(rec)
                    tk_key = str(rd.get("enter_timing_key") or "")
                    if tk_key:
                        m_macro_strats.append(tk_key)
                elif rnum >= 3:
                    if is_spec:
                        micro_spectate_cnt += 1
                    micro_records.append(rec)
                    m_micro_total += 1
                    if rd.get("enter_timing_key") == "early_hold":
                        m_micro_early += 1
                    if not is_spec:
                        for fw in r_fights:
                            tk = fw.get("damage_taken")
                            if isinstance(tk, (int, float)) and tk >= 0:
                                m_micro_dealt += int(fw.get("total_damage") or 0)
                                m_micro_taken += int(tk)

        macro_dom = None
        if m_macro_strats:
            counts: dict[str, int] = {}
            for sk in m_macro_strats:
                counts[sk] = counts.get(sk, 0) + 1
            best_cnt = max(counts.values())
            for sk in reversed(m_macro_strats):
                if counts[sk] == best_cnt:
                    macro_dom = sk
                    break
        placement = _entry_placement(data)
        if macro_dom:
            match_ring_meta.append({
                "macro_dominant": macro_dom,
                "reached_r3": reached_r3,
                "micro_total": m_micro_total,
                "micro_early": m_micro_early,
                "micro_dealt": m_micro_dealt,
                "micro_taken": m_micro_taken,
                "placement": placement,
            })

        # 按对局聚合交火 阵型 武器 时长 高光与关键减员
        has_form_in_match = False
        knocks_ev = [ev for ev in events if ev.get("type") == "knock"]
        m_dealt = 0
        m_taken = 0
        m_prod_fights = 0
        for fw in fights:
            d_val = int(fw.get("total_damage") or 0)
            k_gain = int(fw.get("kills_gained") or 0)
            t0 = float(fw.get("t_start") or 0.0)
            t1 = max(t0, float(fw.get("t_last") or t0))
            f_dur = max(0.0, t1 - t0)
            fight_dmgs.append(float(d_val))
            tk_val = fw.get("damage_taken")
            has_tk = isinstance(tk_val, (int, float)) and tk_val >= 0
            f_tr = round(d_val / float(tk_val), 2) if has_tk and float(tk_val) > 0 else None
            if has_tk:
                tot_dealt_for_trade += d_val
                tot_taken_for_trade += int(tk_val)
                m_dealt += d_val
                m_taken += int(tk_val)

            is_prod = k_gain > 0 or bool(fw.get("productive")) or any(
                t0 - 2.0 <= float(ev.get("t", -99)) <= t1 + 3.0 for ev in knocks_ev
            )
            if is_prod:
                m_prod_fights += 1
            dp = fw.get("defense_pressure") if isinstance(fw.get("defense_pressure"), dict) else {}
            dp_lvl = str(dp.get("level") or dp.get("peak_level") or "")
            dp_out = str(dp.get("outcome") or "")
            is_cas = dp_out == "casualty" or dp_lvl == "L4"

            linked_l2 = [
                ep for ep in def_m
                if ep.get("peak_level") in ("L2", "L3", "L4")
                and (
                    (fw.get("fight_id") is not None and ep.get("fight_id") == fw.get("fight_id"))
                    or (t0 - 2.0 <= float(ep.get("t_onset") or -99) <= t1 + 4.0)
                )
            ]
            reset_secs = [
                float(ep["reset_sec"])
                for ep in linked_l2
                if ep.get("outcome") == "reset_success" and ep.get("reset_sec") is not None
            ]
            if not reset_secs and isinstance(dp.get("reset_sec"), (int, float)):
                reset_secs.append(float(dp["reset_sec"]))
            l2_cas_flag = is_cas or any(ep.get("outcome") == "casualty" for ep in linked_l2)

            dur_key = "fast" if f_dur <= 15.0 else ("standard" if f_dur <= 30.0 else "prolonged")
            dur_buckets[dur_key].append({
                "damage": d_val,
                "taken": int(tk_val) if has_tk else None,
                "productive": is_prod,
                "l2_casualty": l2_cas_flag,
                "reset_secs": reset_secs,
            })

            wpn = _primary_weapon_of_fight(fw, data)
            if wpn:
                weapon_buckets.setdefault(wpn, []).append({
                    "damage": d_val,
                    "taken": int(tk_val) if has_tk else None,
                    "productive": is_prod,
                })

            form = fw.get("formation") if isinstance(fw.get("formation"), dict) else None
            f_kind = str(form.get("kind") or "") if form else ""
            if f_kind in form_buckets:
                has_form_in_match = True
                peak3 = fw.get("peak_3s_damage")
                form_buckets[f_kind].append({
                    "damage": d_val,
                    "peak_3s": float(peak3) if isinstance(peak3, (int, float)) else None,
                    "taken": int(tk_val) if has_tk else None,
                    "productive": is_prod,
                    "casualty": is_cas,
                    "nearest_m": float(form["nearest_m"]) if isinstance(form.get("nearest_m"), (int, float)) else None,
                })

            # 高光交火候选
            jurl = _jump_url_for(e.get("video_id"), e.get("match_id"), t0)
            tr_bonus = min(180.0, max(0.0, (f_tr - 1.0) * 80.0)) if f_tr is not None else 0.0
            score = k_gain * 180.0 + float(d_val) + tr_bonus
            if score > 0:
                highlight_cands.append((score, {
                    "when": e["when"],
                    "map_label": e["map_label"],
                    "legend": e["legend"],
                    "clock": _fmt_clock(t0),
                    "t_start": round(t0, 1),
                    "damage": d_val,
                    "kills": k_gain,
                    "trade_ratio": f_tr,
                    "duration_s": round(f_dur, 1),
                    "video_id": e.get("video_id"),
                    "match_id": e.get("match_id"),
                    "jump_url": jurl,
                }))

            # 关键减员倒推候选 L4 无互换优先
            l4_sub = str(dp.get("l4_subtype") or "")
            if not l4_sub:
                for ep in linked_l2:
                    if ep.get("l4_subtype"):
                        l4_sub = str(ep["l4_subtype"])
                        break
            if is_cas or dp_lvl == "L4":
                eff_lvl = dp_lvl or (linked_l2[0].get("peak_level") if linked_l2 else "L4")
                if eff_lvl == "L4" and l4_sub == "L4_unanswered":
                    prio = 0
                elif eff_lvl == "L4":
                    prio = 1
                else:
                    prio = 2
                spread_val = None
                if form and isinstance(form.get("nearest_m"), (int, float)):
                    spread_val = round(float(form["nearest_m"]), 1)
                casualty_cands.append((
                    (prio, -(float(tk_val) if has_tk else 0.0), -f_dur),
                    {
                        "when": e["when"],
                        "map_label": e["map_label"],
                        "legend": e["legend"],
                        "clock": _fmt_clock(t0),
                        "t_start": round(t0, 1),
                        "duration_s": round(f_dur, 1),
                        "pressure_level": f"{eff_lvl} 无互换" if l4_sub == "L4_unanswered" else str(eff_lvl),
                        "l4_subtype": l4_sub or None,
                        "spread_m": spread_val,
                        "prior_ring_context": _prior_ring_context(t0, observed_rings),
                        "video_id": e.get("video_id"),
                        "match_id": e.get("match_id"),
                        "jump_url": jurl,
                    },
                ))

        if has_form_in_match:
            form_match_count += 1

        sum_prod = summary.get("productive_fights")
        m_prod_eff = int(sum_prod) if isinstance(sum_prod, (int, float)) else m_prod_fights
        tot_prod_fights += m_prod_eff

        all_def_eps.extend(def_m)
        all_off_eps.extend(off_m)
        all_armor_swaps.extend(swaps)

        l2p_m = [ep for ep in def_m if ep.get("peak_level") in ("L2", "L3", "L4")]
        l2p_non_cens_m = [ep for ep in l2p_m if ep.get("outcome") != "censored"]
        l2p_cas_m = sum(1 for ep in l2p_non_cens_m if ep.get("outcome") == "casualty")

        match_dim_records.append({
            "map_slug": e.get("map_slug") or "",
            "map_label": e.get("map_label") or "",
            "legend": e.get("legend") or "",
            "damage": fdmg if isinstance(fdmg, (int, float)) else None,
            "kills": fkills if isinstance(fkills, (int, float)) else None,
            "trade_dealt": m_dealt,
            "trade_taken": m_taken,
            "fights_count": len(fights),
            "prod_fights": m_prod_eff,
            "l2_non_cens": len(l2p_non_cens_m),
            "l2_cas": l2p_cas_m,
            "micro_total": m_micro_total,
            "micro_early": m_micro_early,
        })

        match_rows.append({
            "key": e["key"],
            "source_kind": e["source_kind"],
            "video_id": e["video_id"],
            "match_id": e["match_id"],
            "when": e["when"],
            "map_slug": e["map_slug"],
            "map_label": e["map_label"],
            "legend": e["legend"],
            "duration": round(dur, 1),
            "clock": _fmt_clock(dur),
            "source_label": _SOURCE_LABELS.get(e["source"], e["source"]),
            "damage": int(fdmg) if isinstance(fdmg, (int, float)) else None,
            "kills": int(fkills) if isinstance(fkills, (int, float)) else None,
            "placement": placement,
            "fights_count": len(fights),
            "trade_ratio": summary.get("overall_trade_ratio"),
            "trade_dealt": m_dealt,
            "trade_taken": m_taken,
            "productive_fight_rate": _rate_or_none(m_prod_eff, len(fights)),
            "l2plus_count": len(l2p_m),
            "l2plus_casualties": l2p_cas_m,
            "l2plus_casualty_rate": _rate_or_none(l2p_cas_m, len(l2p_non_cens_m)),
            "rings_observed": len(observed_rings),
            "full_3p": e.get("vitals_scope") == "full_3p_shields",
            "has_trajectory": bool(e.get("has_trajectory")),
            "jump_url": _jump_url_for(e.get("video_id"), e.get("match_id")),
        })

    press_sum = _summarize_pressure_pure(all_def_eps, all_off_eps, all_armor_swaps)
    l2p_all = [ep for ep in all_def_eps if ep.get("peak_level") in ("L2", "L3", "L4")]
    l2p_non_cens = [ep for ep in l2p_all if ep.get("outcome") != "censored"]
    l2p_resets = [ep for ep in l2p_non_cens if ep.get("outcome") == "reset_success"]
    l2p_cas = [ep for ep in l2p_non_cens if ep.get("outcome") == "casualty"]
    l2p_s15 = [ep["survive_15s"] for ep in l2p_all if ep.get("survive_15s") is not None]

    defense_block = {
        "total_episodes": len(all_def_eps),
        "total_l2plus": len(l2p_all),
        "l2plus_casualty_rate": _rate_or_none(len(l2p_cas), len(l2p_non_cens)),
        "l2plus_reset_rate": _rate_or_none(len(l2p_resets), len(l2p_non_cens)),
        "l2plus_survive_15s_rate": _rate_or_none(sum(1 for x in l2p_s15 if x), len(l2p_s15)),
        "l2plus_median_reset_sec": _median_or_none(
            [float(ep["reset_sec"]) for ep in l2p_resets if ep.get("reset_sec") is not None]
        ),
        "total_armor_swaps": len(all_armor_swaps),
        "avg_armor_swaps": round(len(all_armor_swaps) / len(picked), 2) if picked else None,
        "by_level": press_sum.get("defense_by_level") or {},
    }

    off_c = press_sum.get("offense_commit") or {}
    off_p = press_sum.get("offense_poke") or {}
    commit_cnt = int(off_c.get("O1_count") or 0) + int(off_c.get("O2_count") or 0) + int(off_c.get("O3_count") or 0)
    poke_cnt = int(off_p.get("O1_count") or 0) + int(off_p.get("O2_count") or 0) + int(off_p.get("O3_count") or 0)
    offense_block = {
        "commit_count": commit_cnt,
        "poke_count": poke_cnt,
        "commit_share": _rate_or_none(commit_cnt, commit_cnt + poke_cnt),
        "offense_commit": off_c,
        "offense_poke": off_p,
        "tactic_counts": press_sum.get("tactic_counts") or {},
        "counter_relief": press_sum.get("counter_relief") or {},
    }

    total_form_fights = sum(len(v) for v in form_buckets.values())
    formations_block: list[dict[str, Any]] = []
    for key, label in _FORMATION_ORDER:
        grp = form_buckets[key]
        if not grp:
            continue
        f_dealt = sum(r["damage"] for r in grp if r["taken"] is not None)
        f_taken = sum(int(r["taken"]) for r in grp if r["taken"] is not None)
        formations_block.append({
            "key": key,
            "label": label,
            "fights": len(grp),
            "share": _rate_or_none(len(grp), total_form_fights),
            "avg_damage": _mean_or_none([float(r["damage"]) for r in grp], digits=0),
            "avg_peak_3s": _mean_or_none([float(r["peak_3s"]) for r in grp if r["peak_3s"] is not None], digits=0),
            "trade_ratio": round(f_dealt / f_taken, 2) if f_taken > 0 else None,
            "productive_rate": _rate_or_none(sum(1 for r in grp if r["productive"]), len(grp)),
            "casualty_rate": _rate_or_none(sum(1 for r in grp if r["casualty"]), len(grp)),
            "median_nearest_m": _median_or_none([float(r["nearest_m"]) for r in grp if r["nearest_m"] is not None]),
        })

    tot_dur_fights = sum(len(v) for v in dur_buckets.values())
    fight_durations_block: list[dict[str, Any]] = []
    for key, label in _DURATION_BUCKETS:
        grp = dur_buckets[key]
        d_dealt = sum(r["damage"] for r in grp if r["taken"] is not None)
        d_taken = sum(int(r["taken"]) for r in grp if r["taken"] is not None)
        all_rsts = [v for r in grp for v in r["reset_secs"]]
        fight_durations_block.append({
            "key": key,
            "label": label,
            "fights": len(grp),
            "share": _rate_or_none(len(grp), tot_dur_fights),
            "avg_damage": _mean_or_none([float(r["damage"]) for r in grp], digits=0),
            "trade_ratio": round(d_dealt / d_taken, 2) if d_taken > 0 else None,
            "productive_rate": _rate_or_none(sum(1 for r in grp if r["productive"]), len(grp)),
            "l2plus_casualty_rate": _rate_or_none(sum(1 for r in grp if r["l2_casualty"]), len(grp)),
            "median_reset_sec": _median_or_none(all_rsts),
        })

    total_tagged_wpn = sum(len(v) for v in weapon_buckets.values())
    by_weapon_block: list[dict[str, Any]] = []
    if total_tagged_wpn >= 3:
        for wpn, grp in weapon_buckets.items():
            w_dealt = sum(r["damage"] for r in grp if r["taken"] is not None)
            w_taken = sum(int(r["taken"]) for r in grp if r["taken"] is not None)
            by_weapon_block.append({
                "weapon": wpn,
                "fights": len(grp),
                "avg_damage": _mean_or_none([float(r["damage"]) for r in grp], digits=0),
                "trade_ratio": round(w_dealt / w_taken, 2) if w_taken > 0 else None,
                "productive_rate": _rate_or_none(sum(1 for r in grp if r["productive"]), len(grp)),
            })
        by_weapon_block.sort(key=lambda r: (-r["fights"], r["weapon"]))

    rings_block = {
        "macro": _aggregate_ring_records(macro_records, spectate_rounds=macro_spectate_cnt, is_macro=True),
        "micro": _aggregate_ring_records(micro_records, spectate_rounds=micro_spectate_cnt, is_macro=False),
        "macro_to_micro": _build_macro_to_micro(match_ring_meta),
    }

    overview_block = {
        "avg_damage": int(round(sum(dmgs) / len(dmgs))) if dmgs else None,
        "total_damage": int(round(sum(dmgs))) if dmgs else 0,
        "total_damage_taken": tot_taken_for_trade if tot_taken_for_trade > 0 else None,
        "overall_trade_ratio": round(tot_dealt_for_trade / tot_taken_for_trade, 2) if tot_taken_for_trade > 0 else None,
        "avg_fights": _mean_or_none(fight_counts, digits=1),
        "total_fights": tot_fights,
        "avg_fight_damage": int(round(sum(fight_dmgs) / len(fight_dmgs))) if fight_dmgs else None,
        "productive_fight_rate": _rate_or_none(tot_prod_fights, tot_fights),
        "total_kills": int(round(sum(kills_list))) if kills_list else 0,
        "avg_kills": _mean_or_none(kills_list, digits=1),
        "total_knocks": tot_knocks,
        "total_enemy_cracks": tot_enemy_cracks,
        "total_self_breaks": tot_self_breaks,
    }

    highlight_cands.sort(key=lambda pair: -pair[0])
    casualty_cands.sort(key=lambda pair: pair[0])

    date_vals = [e["when"] for e in picked if e.get("when") and e["when"] != "—"]
    date_range = [date_vals[-1], date_vals[0]] if date_vals else []
    insights = _build_insights(
        match_count=len(picked),
        overview=overview_block,
        defense=defense_block,
        offense=offense_block,
        rings=rings_block,
        formations=formations_block,
        fight_durations=fight_durations_block,
        match_rows=match_rows,
    )

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "filters": {
            "limit": eff_limit,
            "map": clean_map,
            "legend": clean_legend,
            "source": clean_source,
        },
        "choices": {
            "maps": sorted(maps_seen.items(), key=lambda kv: kv[1]),
            "legends": sorted(legends_seen),
        },
        "meta": {
            "total_available": len(all_entries),
            "filtered_available": len(filtered),
            "match_count": len(picked),
            "full_3p_count": full_3p_count,
            "trajectory_count": traj_count,
            "ring_match_count": ring_match_count,
            "formation_match_count": form_match_count,
            "total_duration_sec": round(tot_dur, 1),
            "date_range": date_range,
            "observability_note": (
                f"第一视角统计（不含队友独立破甲与单杀）；纳入 {len(picked)} 局中有 {full_3p_count} 局为 3 人完整护甲与倒地状态。"
                if picked
                else "暂无已封存的赛后复盘数据。"
            ),
            "principle4_note": _PRINCIPLE4_NOTE,
        },
        "overview": overview_block,
        "trends_svg": _render_trend_svgs(match_rows),
        "defense_pressure": defense_block,
        "offense_and_counter": offense_block,
        "ring_decisions": rings_block,
        "fight_durations": fight_durations_block,
        "formations": formations_block,
        "by_map": _aggregate_dim_rows(match_dim_records, "map_slug", "map_label"),
        "by_legend": _aggregate_dim_rows(match_dim_records, "legend", "legend"),
        "by_weapon": by_weapon_block,
        "highlights_top5": [item for _, item in highlight_cands[:5]],
        "casualties_top5": [item for _, item in casualty_cands[:5]],
        "insights": insights,
        "matches": match_rows,
    }
