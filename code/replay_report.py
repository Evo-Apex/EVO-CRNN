"""多局赛后复盘聚合报告引擎 纯读取已封存复盘文件 不改动数据库"""

from __future__ import annotations

from datetime import datetime
import html as html_lib
import json
from pathlib import Path
import statistics
from typing import Any, Sequence

import replay_io
import replay_pressure

_RING_STRATEGY_ORDER: tuple[tuple[str, str], ...] = (
    ("early_hold", "提前占位"),
    ("wait_rotate", "等待期进圈"),
    ("edge_rotate", "缩圈贴边"),
    ("outside_play", "圈外拉扯"),
)

_FORMATION_ORDER: tuple[tuple[str, str], ...] = (
    ("tight", "紧密抱团"),
    ("flank", "侧翼展开"),
    ("inline", "前后纵深"),
    ("spread", "阵型分散"),
)

_SOURCE_LABELS: dict[str, str] = {
    "offline_video": "录像离线分析",
    "inmatch_buffer": "局内自动封存",
    "liveapi": "自定义赛日志",
}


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


def _fmt_ratio(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{float(val):.2f}×"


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


def collect_sealed_replays(
    recording_items: Sequence[dict[str, Any]] = (),
    *,
    base_dir: Path | None = None,
    include_by_match: bool = True,
) -> list[dict[str, Any]]:
    """收集录像侧车与局内封存目录的已封存复盘并按对局去重"""
    collected: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()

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
        data = replay_io.load_replay_summary(
            sidecar,
            base_dir=base_dir,
        )
        if not isinstance(data, dict):
            continue
        seen_paths.add(r_sidecar)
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

    if include_by_match:
        idx_dir = replay_io.by_match_dir(base_dir)
        root_dir = replay_io.replays_root(base_dir)
        if idx_dir.is_dir():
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
                if target.parent != root_dir.resolve() or target in seen_paths or not target.is_file():
                    continue
                data = replay_io.load_replay_summary(
                    target,
                    base_dir=base_dir,
                )
                if not isinstance(data, dict):
                    continue
                seen_paths.add(target)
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


def _aggregate_ring_bucket(decisions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(decisions)
    rows: list[dict[str, Any]] = []
    for key, label in _RING_STRATEGY_ORDER:
        grp = [d for d in decisions if d.get("enter_timing_key") == key]
        if not grp:
            continue
        in_ratios = [float(d["inside_ratio"]) for d in grp if isinstance(d.get("inside_ratio"), (int, float))]
        edge_ms = [float(d["median_edge_m"]) for d in grp if isinstance(d.get("median_edge_m"), (int, float))]
        f_in = sum(int(d.get("fights_inside") or 0) for d in grp)
        f_out = sum(int(d.get("fights_outside") or 0) for d in grp)
        rows.append({
            "key": key,
            "label": label,
            "count": len(grp),
            "share": _rate_or_none(len(grp), total),
            "avg_inside_ratio": _mean_or_none(in_ratios, digits=3),
            "avg_edge_m": _mean_or_none(edge_ms, digits=1),
            "fights_inside": f_in,
            "fights_outside": f_out,
        })
    return {"total_rounds": total, "strategies": rows}


def _build_insights(
    *,
    match_count: int,
    overview: dict[str, Any],
    defense: dict[str, Any],
    offense: dict[str, Any],
    rings: dict[str, Any],
    formations: Sequence[dict[str, Any]],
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

    # 3 交火阵型对比 紧密协同 vs 阵型脱节
    by_form = {f["key"]: f for f in formations}
    f_tight = by_form.get("tight")
    f_spread = by_form.get("spread")
    if f_tight and f_spread and f_tight["fights"] >= 2 and f_spread["fights"] >= 2:
        tr_t = f_tight.get("trade_ratio")
        tr_s = f_spread.get("trade_ratio")
        if tr_t is not None and tr_s is not None and tr_t >= tr_s + 0.35:
            out.append({
                "tone": "warn",
                "title": f"阵型脱节换血明显吃亏（{tr_s:.2f}× vs {tr_t:.2f}×）",
                "detail": f"紧密协同 {f_tight['fights']} 波换血比 {tr_t:.2f}×，阵型脱节 {f_spread['fights']} 波仅 {tr_s:.2f}×。",
            })
        elif f_spread["casualty_rate"] is not None and f_tight["casualty_rate"] is not None:
            if float(f_spread["casualty_rate"]) >= float(f_tight["casualty_rate"]) + 0.15:
                out.append({
                    "tone": "warn",
                    "title": f"脱节交火减员风险更高（{_fmt_pct(f_spread['casualty_rate'])}）",
                    "detail": f"阵型脱节交火减员率 {_fmt_pct(f_spread['casualty_rate'])}，高于紧密协同的 {_fmt_pct(f_tight['casualty_rate'])}。",
                })

    # 4 进圈决策 大小圈占比特征
    micro = rings.get("micro") or {}
    if int(micro.get("total_rounds") or 0) >= 3:
        st_map = {s["key"]: s for s in (micro.get("strategies") or [])}
        out_r = st_map.get("outside_play")
        early_r = st_map.get("early_hold")
        if out_r and (out_r.get("share") or 0) >= 0.35:
            out.append({
                "tone": "warn",
                "title": f"小圈（R3–R6）圈外滞留偏多（{_fmt_pct(out_r['share'])}）",
                "detail": f"已观测 {micro['total_rounds']} 个小圈中有 {out_r['count']} 圈长期在圈外作战，可适当提前抢点。",
            })
        elif early_r and (early_r.get("share") or 0) >= 0.45:
            out.append({
                "tone": "good",
                "title": f"小圈提前占位执行稳定（{_fmt_pct(early_r['share'])}）",
                "detail": f"已观测 {micro['total_rounds']} 个小圈中有 {early_r['count']} 圈提前进圈站位，平均圈内占比 {_fmt_pct(early_r.get('avg_inside_ratio'))}。",
            })

    # 5 样本提示 防止单局或少量对局被过度解读
    if match_count < 3:
        out.append({
            "tone": "info",
            "title": f"当前仅纳入 {match_count} 局，统计趋势仅供参考",
            "detail": "批量分析更多本机录像后，防守减员曲线与阵型换血对比会更稳定。",
        })
    elif not out and overview.get("overall_trade_ratio") is not None:
        out.append({
            "tone": "info",
            "title": f"近 {match_count} 局整体换血比 {overview['overall_trade_ratio']:.2f}×",
            "detail": f"场均伤害 {overview['avg_damage']}，场均 {overview['avg_fights']} 波交火，有效交火率 {_fmt_pct(overview.get('productive_fight_rate'))}。",
        })

    return out[:4]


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

    # 先从全量已封存复盘里提取可用筛选选项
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

    # 聚合全部核心维度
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
    macro_rings: list[dict[str, Any]] = []
    micro_rings: list[dict[str, Any]] = []
    form_buckets: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in _FORMATION_ORDER}

    full_3p_count = 0
    traj_count = 0
    ring_match_count = 0
    form_match_count = 0
    match_rows: list[dict[str, Any]] = []

    for e in picked:
        data = e["replay"]
        summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
        fights = data.get("fights") if isinstance(data.get("fights"), list) else []
        events = data.get("events") if isinstance(data.get("events"), list) else []
        rings_list = data.get("ring_decisions") if isinstance(data.get("ring_decisions"), list) else []
        pressure = data.get("pressure") if isinstance(data.get("pressure"), dict) else {}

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
        tot_prod_fights += int(summary.get("productive_fights") or 0)
        tot_knocks += int(summary.get("knocks_count") or 0)
        tot_enemy_cracks += int(summary.get("enemy_shield_cracks") or 0)
        if isinstance(summary.get("self_shield_breaks"), (int, float)):
            tot_self_breaks += int(summary["self_shield_breaks"])

        has_form_in_match = False
        knocks_ev = [ev for ev in events if isinstance(ev, dict) and ev.get("type") == "knock"]
        for fw in fights:
            if not isinstance(fw, dict):
                continue
            d_val = int(fw.get("total_damage") or 0)
            fight_dmgs.append(float(d_val))
            tk_val = fw.get("damage_taken")
            if isinstance(tk_val, (int, float)) and tk_val >= 0:
                tot_dealt_for_trade += d_val
                tot_taken_for_trade += int(tk_val)

            form = fw.get("formation") if isinstance(fw.get("formation"), dict) else None
            f_kind = str(form.get("kind") or "") if form else ""
            if f_kind in form_buckets:
                has_form_in_match = True
                t0, t1 = float(fw.get("t_start") or 0.0), float(fw.get("t_last") or 0.0)
                is_prod = int(fw.get("kills_gained") or 0) > 0 or any(
                    t0 - 2.0 <= float(ev.get("t", -99)) <= t1 + 3.0 for ev in knocks_ev
                )
                dp = fw.get("defense_pressure") if isinstance(fw.get("defense_pressure"), dict) else {}
                is_cas = dp.get("outcome") == "casualty" or dp.get("level") == "L4"
                form_buckets[f_kind].append({
                    "damage": d_val,
                    "taken": int(tk_val) if isinstance(tk_val, (int, float)) and tk_val >= 0 else None,
                    "productive": is_prod,
                    "casualty": is_cas,
                    "nearest_m": float(form["nearest_m"]) if isinstance(form.get("nearest_m"), (int, float)) else None,
                })
        if has_form_in_match:
            form_match_count += 1

        observed_rings = [rd for rd in rings_list if isinstance(rd, dict) and rd.get("observed")]
        if observed_rings:
            ring_match_count += 1
            for rd in observed_rings:
                rnum = int(rd.get("round") or 0)
                if 1 <= rnum <= 2:
                    macro_rings.append(rd)
                elif rnum >= 3:
                    micro_rings.append(rd)

        eps = pressure.get("episodes") if isinstance(pressure.get("episodes"), list) else []
        swaps = pressure.get("armor_swap_events") if isinstance(pressure.get("armor_swap_events"), list) else []
        def_m = [ep for ep in eps if isinstance(ep, dict) and ep.get("side") == "defense"]
        off_m = [ep for ep in eps if isinstance(ep, dict) and ep.get("side") == "offense"]
        all_def_eps.extend(def_m)
        all_off_eps.extend(off_m)
        all_armor_swaps.extend([sw for sw in swaps if isinstance(sw, dict)])

        l2p_m = [ep for ep in def_m if ep.get("peak_level") in ("L2", "L3", "L4")]
        l2p_cas_m = sum(1 for ep in l2p_m if ep.get("outcome") == "casualty")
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
            "fights_count": len(fights),
            "trade_ratio": summary.get("overall_trade_ratio"),
            "l2plus_count": len(l2p_m),
            "l2plus_casualties": l2p_cas_m,
            "rings_observed": len(observed_rings),
            "full_3p": e.get("vitals_scope") == "full_3p_shields",
            "has_trajectory": bool(e.get("has_trajectory")),
        })

    # 复用单局压力汇总函数 保证单局与跨局口径逐项完全一致
    press_sum = replay_pressure._summarize_pressure(all_def_eps, all_off_eps, all_armor_swaps)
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
            "trade_ratio": round(f_dealt / f_taken, 2) if f_taken > 0 else None,
            "productive_rate": _rate_or_none(sum(1 for r in grp if r["productive"]), len(grp)),
            "casualty_rate": _rate_or_none(sum(1 for r in grp if r["casualty"]), len(grp)),
            "median_nearest_m": _median_or_none([float(r["nearest_m"]) for r in grp if r["nearest_m"] is not None]),
        })

    rings_block = {
        "macro": _aggregate_ring_bucket(macro_rings),
        "micro": _aggregate_ring_bucket(micro_rings),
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

    date_vals = [e["when"] for e in picked if e.get("when") and e["when"] != "—"]
    date_range = [date_vals[-1], date_vals[0]] if date_vals else []
    insights = _build_insights(
        match_count=len(picked),
        overview=overview_block,
        defense=defense_block,
        offense=offense_block,
        rings=rings_block,
        formations=formations_block,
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
        },
        "overview": overview_block,
        "defense_pressure": defense_block,
        "offense_and_counter": offense_block,
        "ring_decisions": rings_block,
        "formations": formations_block,
        "insights": insights,
        "matches": match_rows,
    }


def render_report_markdown(report: dict[str, Any]) -> str:
    """将多局复盘聚合报告导出为纯文本 Markdown 零本机路径与隐私字段"""
    meta = report.get("meta") or {}
    ov = report.get("overview") or {}
    dp = report.get("defense_pressure") or {}
    oc = report.get("offense_and_counter") or {}
    cr = oc.get("counter_relief") or {}
    off_c = oc.get("offense_commit") or {}
    rings = report.get("ring_decisions") or {}
    forms = report.get("formations") or []
    insights = report.get("insights") or []
    matches = report.get("matches") or []

    lines: list[str] = [
        f"# Evo 多局复盘总览报告（共 {meta.get('match_count', 0)} 局）",
        "",
        f"- 生成时间：{report.get('generated_at', '')}",
        f"- 数据口径：{meta.get('observability_note', '')}",
    ]
    dr = meta.get("date_range") or []
    if len(dr) == 2:
        lines.append(f"- 时间跨度：{dr[0]} ～ {dr[1]}")
    lines.append("")

    if insights:
        lines.append("## 复盘要点")
        for ins in insights:
            lines.append(f"- **{ins.get('title', '')}**：{ins.get('detail', '')}")
        lines.append("")

    lines.extend([
        "## 核心总览",
        "",
        "| 场均伤害 | 整体换血比 | 场均交火 | 单波均伤 | 有效交火率 | 场均击杀 |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {ov.get('avg_damage') if ov.get('avg_damage') is not None else '—'}"
        f" | {_fmt_ratio(ov.get('overall_trade_ratio'))}"
        f" | {ov.get('avg_fights') if ov.get('avg_fights') is not None else '—'}"
        f" | {ov.get('avg_fight_damage') if ov.get('avg_fight_damage') is not None else '—'}"
        f" | {_fmt_pct(ov.get('productive_fight_rate'))}"
        f" | {ov.get('avg_kills') if ov.get('avg_kills') is not None else '—'} |",
        "",
    ])

    by_lvl = dp.get("by_level") or {}
    if by_lvl:
        lines.extend([
            "## 防守抗压分层（L1–L4）",
            "",
            "| 压力等级 | 次数 | 重整成功率 | 减员率 | 15s 零减员 | 30s 零减员 | 中位重整耗时 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for lvl in ("L1", "L2", "L3", "L4"):
            row = by_lvl.get(lvl)
            if not row:
                continue
            lbl = f"{lvl} {replay_pressure.DEFENSE_LABELS.get(lvl, '')}"
            if lvl == "L4" and (row.get("unanswered") or row.get("traded")):
                lbl += f"（无互换 {row.get('unanswered', 0)} / 互换 {row.get('traded', 0)}）"
            rst_s = f"{row['median_reset_sec']}s" if row.get("median_reset_sec") is not None else "—"
            lines.append(
                f"| {lbl} | {row.get('count', 0)} | {_fmt_pct(row.get('reset_rate'))}"
                f" | {_fmt_pct(row.get('casualty_rate'))} | {_fmt_pct(row.get('survive_15s_rate'))}"
                f" | {_fmt_pct(row.get('survive_30s_rate'))} | {rst_s} |"
            )
        lines.append(f"\n> 瞬换甲合计：{dp.get('total_armor_swaps', 0)} 次")
        lines.append("")

    lines.extend([
        "## 进攻施压与抗压化解",
        "",
        f"- 团战推进 {oc.get('commit_count', 0)} 波 / 远程消耗 {oc.get('poke_count', 0)} 波（团战占比 {_fmt_pct(oc.get('commit_share'))}）",
        f"- 团战破甲转击倒率：{_fmt_pct(off_c.get('crack_to_knock_rate'))} · 击倒转收割率：{_fmt_pct(off_c.get('knock_to_finish_rate'))}"
        + (f" · 中位收割 {off_c['median_knock_to_finish_sec']}s" if off_c.get("median_knock_to_finish_sec") is not None else ""),
        f"- L2+ 承压反打 {cr.get('counter_count', 0)}/{cr.get('l2plus_alive_episodes', 0)} 次 · 化解成功率 {_fmt_pct(cr.get('success_rate'))}"
        f" · 同级反打重整 {_fmt_pct(cr.get('reset_rate_with_counter'))} vs 纯躲拉电 {_fmt_pct(cr.get('reset_rate_without_counter'))}",
        "",
    ])

    for title, key in (("大圈进圈决策（R1–R2）", "macro"), ("小圈进圈决策（R3–R6）", "micro")):
        bucket = rings.get(key) or {}
        st_list = bucket.get("strategies") or []
        if not st_list:
            continue
        lines.extend([
            f"## {title}（共观测 {bucket.get('total_rounds', 0)} 圈）",
            "",
            "| 进圈方式 | 圈次 | 占比 | 平均圈内时长占比 | 圈内交火 | 圈外交火 |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for st in st_list:
            lines.append(
                f"| {st['label']} | {st['count']} | {_fmt_pct(st.get('share'))}"
                f" | {_fmt_pct(st.get('avg_inside_ratio'))} | {st.get('fights_inside', 0)} | {st.get('fights_outside', 0)} |"
            )
        lines.append("")

    if forms:
        lines.extend([
            "## 交火阵型对比",
            "",
            "| 阵型 | 波次 | 占比 | 单波均伤 | 整体换血比 | 有效交火率 | 己方减员率 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for fm in forms:
            tr_s = f"{fm['trade_ratio']:.2f}×" if fm.get("trade_ratio") is not None else "—"
            avg_d = int(fm["avg_damage"]) if fm.get("avg_damage") is not None else "—"
            lines.append(
                f"| {fm['label']} | {fm['fights']} | {_fmt_pct(fm.get('share'))}"
                f" | {avg_d} | {tr_s} | {_fmt_pct(fm.get('productive_rate'))} | {_fmt_pct(fm.get('casualty_rate'))} |"
            )
        lines.append("")

    if matches:
        lines.extend([
            "## 纳入对局明细",
            "",
            "| 时间 | 地图 | 传奇 | 时长 | 伤害 | 击杀 | 交火 | 换血比 | L2+ 承压 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for m in matches:
            tr_s = f"{m['trade_ratio']:.2f}×" if m.get("trade_ratio") is not None else "—"
            dmg_s = str(m["damage"]) if m.get("damage") is not None else "—"
            k_s = str(m["kills"]) if m.get("kills") is not None else "—"
            l2_s = f"{m['l2plus_count']}（减员 {m['l2plus_casualties']}）" if m.get("l2plus_count") else "0"
            lines.append(
                f"| {m['when']} | {m['map_label']} | {m['legend']} | {m['clock']}"
                f" | {dmg_s} | {k_s} | {m['fights_count']} | {tr_s} | {l2_s} |"
            )
        lines.append("")

    return "\n".join(lines)


def render_report_html(report: dict[str, Any]) -> str:
    """将多局复盘聚合报告导出为独立自包含 HTML 零外部依赖零本机路径"""
    esc = html_lib.escape
    meta = report.get("meta") or {}
    ov = report.get("overview") or {}
    dp = report.get("defense_pressure") or {}
    oc = report.get("offense_and_counter") or {}
    cr = oc.get("counter_relief") or {}
    off_c = oc.get("offense_commit") or {}
    rings = report.get("ring_decisions") or {}
    forms = report.get("formations") or []
    insights = report.get("insights") or []
    matches = report.get("matches") or []

    insight_html = ""
    if insights:
        items = []
        for ins in insights:
            tone = esc(str(ins.get("tone") or "info"))
            items.append(
                f'<div class="ins is-{tone}"><strong>{esc(str(ins.get("title") or ""))}</strong>'
                f'<span>{esc(str(ins.get("detail") or ""))}</span></div>'
            )
        insight_html = f'<section class="card"><h2>复盘要点</h2><div class="ins-grid">{"".join(items)}</div></section>'

    kpi_cells = [
        ("场均伤害", str(ov["avg_damage"]) if ov.get("avg_damage") is not None else "—", f"累计 {ov.get('total_damage', 0):,}"),
        ("整体换血比", f"{ov['overall_trade_ratio']:.2f}×" if ov.get("overall_trade_ratio") is not None else "—",
         f"总承伤 {ov['total_damage_taken']:,}" if ov.get("total_damage_taken") else "暂无承伤数据"),
        ("场均交火", f"{ov['avg_fights']} 波" if ov.get("avg_fights") is not None else "—", f"共 {ov.get('total_fights', 0)} 波"),
        ("单波均伤", str(ov["avg_fight_damage"]) if ov.get("avg_fight_damage") is not None else "—", f"有效交火率 {_fmt_pct(ov.get('productive_fight_rate'))}"),
        ("场均击杀", str(ov["avg_kills"]) if ov.get("avg_kills") is not None else "—", f"击杀 {ov.get('total_kills', 0)} · 击倒 {ov.get('total_knocks', 0)}"),
        ("破甲 / 碎甲", f"{ov.get('total_enemy_cracks', 0)} / {ov.get('total_self_breaks', 0)}", f"瞬换甲 {dp.get('total_armor_swaps', 0)} 次"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><span class="k">{esc(k)}</span><strong class="v">{esc(v)}</strong><span class="s">{esc(s)}</span></div>'
        for k, v, s in kpi_cells
    )

    def_rows = []
    by_lvl = dp.get("by_level") or {}
    for lvl in ("L1", "L2", "L3", "L4"):
        row = by_lvl.get(lvl)
        if not row:
            continue
        lbl = f"{lvl} {replay_pressure.DEFENSE_LABELS.get(lvl, '')}"
        if lvl == "L4" and (row.get("unanswered") or row.get("traded")):
            lbl += f"（无互换 {row.get('unanswered', 0)} / 互换 {row.get('traded', 0)}）"
        rst_s = f"{row['median_reset_sec']}s" if row.get("median_reset_sec") is not None else "—"
        def_rows.append(
            f"<tr><th>{esc(lbl)}</th><td>{row.get('count', 0)}</td><td>{_fmt_pct(row.get('reset_rate'))}</td>"
            f"<td>{_fmt_pct(row.get('casualty_rate'))}</td><td>{_fmt_pct(row.get('survive_15s_rate'))}</td>"
            f"<td>{_fmt_pct(row.get('survive_30s_rate'))}</td><td>{esc(rst_s)}</td></tr>"
        )
    def_table = (
        '<table><thead><tr><th>压力等级</th><th>次数</th><th>重整率</th><th>减员率</th><th>15s 零减员</th><th>30s 零减员</th><th>中位重整</th></tr></thead>'
        f'<tbody>{"".join(def_rows)}</tbody></table>'
        if def_rows
        else '<p class="note">暂无防守承压采样。</p>'
    )

    ring_sections = []
    for title, key in (("大圈（R1–R2）", "macro"), ("小圈（R3–R6）", "micro")):
        bucket = rings.get(key) or {}
        st_list = bucket.get("strategies") or []
        if not st_list:
            ring_sections.append(f'<div class="sub"><h3>{esc(title)}</h3><p class="note">暂无已观测安全区。</p></div>')
            continue
        r_trs = "".join(
            f"<tr><th>{esc(st['label'])}</th><td>{st['count']}</td><td>{_fmt_pct(st.get('share'))}</td>"
            f"<td>{_fmt_pct(st.get('avg_inside_ratio'))}</td><td>{st.get('fights_inside', 0)} / {st.get('fights_outside', 0)}</td></tr>"
            for st in st_list
        )
        ring_sections.append(
            f'<div class="sub"><h3>{esc(title)} · 共 {bucket.get("total_rounds", 0)} 圈</h3>'
            f'<table><thead><tr><th>策略</th><th>圈次</th><th>占比</th><th>圈内占比</th><th>圈内/外交火</th></tr></thead>'
            f'<tbody>{r_trs}</tbody></table></div>'
        )

    form_rows = "".join(
        f"<tr><th>{esc(fm['label'])}</th><td>{fm['fights']}</td><td>{_fmt_pct(fm.get('share'))}</td>"
        f"<td>{int(fm['avg_damage']) if fm.get('avg_damage') is not None else '—'}</td>"
        f"<td>{_fmt_ratio(fm.get('trade_ratio'))}</td>"
        f"<td>{_fmt_pct(fm.get('productive_rate'))}</td><td>{_fmt_pct(fm.get('casualty_rate'))}</td></tr>"
        for fm in forms
    )
    form_table = (
        '<table><thead><tr><th>阵型</th><th>波次</th><th>占比</th><th>均伤</th><th>换血比</th><th>有效交火率</th><th>己方减员率</th></tr></thead>'
        f'<tbody>{form_rows}</tbody></table>'
        if form_rows
        else '<p class="note">暂无阵型标注交火。</p>'
    )

    m_rows = "".join(
        f"<tr><th>{esc(str(m['when']))}</th><td>{esc(str(m['map_label']))}</td><td>{esc(str(m['legend']))}</td>"
        f"<td>{esc(str(m['clock']))}</td><td>{m['damage'] if m.get('damage') is not None else '—'}</td>"
        f"<td>{m['kills'] if m.get('kills') is not None else '—'}</td><td>{m['fights_count']}</td>"
        f"<td>{_fmt_ratio(m.get('trade_ratio'))}</td>"
        f"<td>{m['l2plus_count']} / 减员 {m['l2plus_casualties']}</td></tr>"
        for m in matches
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Evo 多局复盘总览报告 · {meta.get('match_count', 0)} 局</title>
<style>
:root{{--bg:#0d1016;--card:#141923;--line:rgba(148,163,184,.18);--fg:#e6ebf3;--muted:#8d99ae;--good:#34d399;--warn:#f59e0b;--info:#60a5fa;}}
*{{box-sizing:border-box;}}
body{{margin:0;padding:24px;background:var(--bg);color:var(--fg);font:14px/1.6 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;}}
.wrap{{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:16px;}}
header{{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;padding-bottom:12px;border-bottom:1px solid var(--line);}}
h1{{margin:0;font-size:22px;}} h2{{margin:0 0 12px;font-size:15px;}} h3{{margin:0 0 8px;font-size:14px;}}
.note{{color:var(--muted);font-size:12px;margin:4px 0 0;}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;}}
.kpi{{padding:10px 12px;border:1px solid var(--line);border-radius:8px;display:flex;flex-direction:column;gap:3px;}}
.kpi .k{{color:var(--muted);font-size:12px;}} .kpi .v{{font-size:20px;font-variant-numeric:tabular-nums;}} .kpi .s{{color:var(--muted);font-size:12px;}}
.ins-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;}}
.ins{{padding:10px 12px;border-radius:8px;border:1px solid var(--line);display:flex;flex-direction:column;gap:4px;}}
.ins.is-good{{border-color:rgba(52,211,153,.4);}} .ins.is-warn{{border-color:rgba(245,158,11,.45);}} .ins.is-info{{border-color:rgba(96,165,250,.4);}}
.ins span{{color:var(--muted);font-size:12px;}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px;}}
.sub{{min-width:0;}}
.tbl-wrap{{overflow:auto;}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);white-space:nowrap;}}
thead th{{color:var(--muted);font-size:12px;font-weight:600;}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Evo 多局复盘总览报告（共 {meta.get('match_count', 0)} 局）</h1>
      <p class="note">{esc(str(meta.get('observability_note') or ''))}</p>
    </div>
    <span class="note">生成时间：{esc(str(report.get('generated_at') or ''))}</span>
  </header>
  {insight_html}
  <section class="card"><h2>核心总览</h2><div class="kpis">{kpi_html}</div></section>
  <section class="card"><h2>防守抗压分层（L1–L4）</h2><div class="tbl-wrap">{def_table}</div></section>
  <section class="card">
    <h2>进攻施压与抗压化解</h2>
    <div class="kpis">
      <div class="kpi"><span class="k">团战推进 / 远程消耗</span><strong class="v">{oc.get('commit_count', 0)} / {oc.get('poke_count', 0)}</strong><span class="s">团战占比 {_fmt_pct(oc.get('commit_share'))}</span></div>
      <div class="kpi"><span class="k">破甲转倒 / 击倒收割</span><strong class="v">{_fmt_pct(off_c.get('crack_to_knock_rate'))} / {_fmt_pct(off_c.get('knock_to_finish_rate'))}</strong><span class="s">前压同步 {_fmt_pct(off_c.get('median_push_sync'))}</span></div>
      <div class="kpi"><span class="k">抗压反打化解</span><strong class="v">{cr.get('counter_count', 0)} / {cr.get('l2plus_alive_episodes', 0)}</strong><span class="s">化解成功率 {_fmt_pct(cr.get('success_rate'))} · 翻盘 {_fmt_pct(cr.get('reversal_rate'))}</span></div>
      <div class="kpi"><span class="k">L2–L3 反打 vs 纯躲重整</span><strong class="v">{_fmt_pct(cr.get('reset_rate_with_counter'))} vs {_fmt_pct(cr.get('reset_rate_without_counter'))}</strong><span class="s">15s 零减员 {_fmt_pct(cr.get('survive_15s_with_counter'))} vs {_fmt_pct(cr.get('survive_15s_without_counter'))}</span></div>
    </div>
  </section>
  <section class="card"><h2>大小圈进圈决策</h2><div class="two">{"".join(ring_sections)}</div></section>
  <section class="card"><h2>交火阵型对比</h2><div class="tbl-wrap">{form_table}</div></section>
  <section class="card">
    <h2>纳入对局明细</h2>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>时间</th><th>地图</th><th>传奇</th><th>时长</th><th>伤害</th><th>击杀</th><th>交火</th><th>换血比</th><th>L2+ 承压</th></tr></thead>
        <tbody>{m_rows}</tbody>
      </table>
    </div>
  </section>
</div>
</body>
</html>"""
