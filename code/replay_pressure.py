"""赛后攻防双向压力 重整效率 瞬换甲与前压同步度离线解算器"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

PRESSURE_SCHEMA_VERSION = 1

# 远程消耗与射手武器集合 用于团战推进与远程刷甲分层
POKE_WEAPONS: frozenset[str] = frozenset({
    "sentinel",
    "longbow",
    "charge_rifle",
    "kraber",
    "g7_scout",
    "g7",
    "30_30",
    "3030",
    "repeater",
    "30-30",
    "bocek",
    "triple_take",
})

DEFENSE_LABELS: dict[str, str] = {
    "L1": "轻度消耗",
    "L2": "单人碎甲",
    "L3": "多人碎甲",
    "L4": "己方减员",
}

TACTIC_LABELS: dict[str, str] = {
    "poke_pressure": "消耗施压",
    "crack_pressure": "破甲施压",
    "knock_push": "击倒冲点",
    "counter_relief": "抗压化解",
}

OUTCOME_LABELS: dict[str, str] = {
    "reset_success": "重整成功",
    "casualty": "发生减员",
    "counter_win": "反打止损",
    "disengaged": "脱战结束",
    "censored": "对局结束",
    "counter_reversal": "反打翻盘",
    "relief_and_reset": "化解并重整",
    "relief_stalled": "化解拖住",
    "failed_dying_spray": "反打未化解",
    "finished": "破点收割",
    "converted": "转化击倒",
    "pressured": "打出施压",
    "reversed_to_loss": "破点被翻",
}

_DEF_ORDER = {"L0": 0, "L1": 1, "L2": 2, "L3": 3, "L4": 4}
_OFF_ORDER = {"O0": 0, "O1": 1, "O2": 2, "O3": 3, "O4": 4}


def _fget(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _ceil_to_25(val: float, *, minimum: int = 50, maximum: int = 125) -> int:
    if val <= 0:
        return minimum
    c = int(math.ceil(float(val) / 25.0) * 25)
    return max(minimum, min(maximum, c))


def _median_or_none(vals: Sequence[float]) -> float | None:
    if not vals:
        return None
    return round(float(np.median(np.asarray(vals, dtype=np.float64))), 2)


def _rate_or_none(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(float(num) / float(den), 3)


def _normalize_vitals_ticks(
    vitals_ticks: Sequence[Any],
    events: Sequence[dict[str, Any]],
    samples: Sequence[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], bool]:
    """标准化血甲采样序列 过滤跳伞与无效倒地抖动 并检测是否含队友护甲字段"""
    # 记录跳伞时段 跳过落地前与重跳塔阶段的伪血甲波动
    skydive_ranges: list[tuple[float, float]] = []
    sd_start: float | None = None
    sd_last: float = 0.0
    for s in samples or ():
        if not isinstance(s, dict) or not isinstance(s.get("t"), (int, float)):
            continue
        ts = float(s["t"])
        if s.get("minimap_state") == "skydive":
            if sd_start is None:
                sd_start = ts
            sd_last = ts
        elif sd_start is not None:
            skydive_ranges.append((sd_start - 0.5, sd_last + 0.5))
            sd_start = None
    if sd_start is not None:
        skydive_ranges.append((sd_start - 0.5, sd_last + 0.5))

    def _in_skydive(t_val: float) -> bool:
        return any(a <= t_val <= b for a, b in skydive_ranges)

    raw: list[dict[str, Any]] = []
    has_mate_shields = False
    for vt in vitals_ticks or ():
        valid = _fget(vt, "valid", True)
        if not valid:
            continue
        t_v = _fget(vt, "t")
        if not isinstance(t_v, (int, float)):
            continue
        tf = round(float(t_v), 3)
        if _in_skydive(tf):
            continue
        m1_sh = _fget(vt, "mate1_shield")
        m2_sh = _fget(vt, "mate2_shield")
        if m1_sh is not None or m2_sh is not None:
            has_mate_shields = True
        raw.append({
            "t": round(float(t_v), 3),
            "segment_id": int(_fget(vt, "segment_id", 0) or 0),
            "self_hp": _fget(vt, "self_hp"),
            "self_shield": _fget(vt, "self_shield"),
            "self_state": _fget(vt, "self_state"),
            "mate1_hp": _fget(vt, "mate1_hp"),
            "mate1_shield": m1_sh,
            "mate1_state": _fget(vt, "mate1_state"),
            "mate2_hp": _fget(vt, "mate2_hp"),
            "mate2_shield": m2_sh,
            "mate2_state": _fget(vt, "mate2_state"),
        })
    raw.sort(key=lambda r: r["t"])
    if not raw:
        return [], has_mate_shields

    # 过滤背包或菜单引起的血甲遮挡帧 含全零遮挡 有甲无血遮挡 以及单帧全队骤降后三秒半内弹回
    filtered_raw: list[dict[str, Any]] = []
    n_raw = len(raw)
    for i, r in enumerate(raw):
        sh0 = r.get("self_shield")
        hp0 = r.get("self_hp")
        m1_v = r.get("mate1_hp")
        m2_v = r.get("mate2_hp")
        m1_low = isinstance(m1_v, (int, float)) and m1_v <= 5
        m2_low = isinstance(m2_v, (int, float)) and m2_v <= 5
        if hp0 == 0:
            # 仍有有效护甲时血量为零物理不可能 判定为界面遮挡直接跳过
            if isinstance(sh0, (int, float)) and sh0 >= 15:
                continue
            if (sh0 is None or sh0 == 0) and m1_low and m2_low:
                continue
            bounced = False
            for j in range(i + 1, n_raw):
                if raw[j]["segment_id"] != r["segment_id"] or (raw[j]["t"] - r["t"]) > 3.5:
                    break
                hj = raw[j].get("self_hp")
                if isinstance(hj, (int, float)) and hj >= 60:
                    bounced = True
                    break
            if bounced:
                continue
        elif isinstance(hp0, (int, float)) and hp0 <= 30 and m1_low and m2_low and filtered_raw:
            prev_hp = filtered_raw[-1].get("self_hp")
            if (
                filtered_raw[-1]["segment_id"] == r["segment_id"]
                and (r["t"] - filtered_raw[-1]["t"]) <= 2.5
                and isinstance(prev_hp, (int, float))
                and (prev_hp - hp0) >= 45
            ):
                bounced_dip = False
                for j in range(i + 1, n_raw):
                    if raw[j]["segment_id"] != r["segment_id"] or (raw[j]["t"] - r["t"]) > 3.5:
                        break
                    hj = raw[j].get("self_hp")
                    if isinstance(hj, (int, float)) and hj >= 75:
                        bounced_dip = True
                        break
                if bounced_dip:
                    continue
        filtered_raw.append(r)
    raw = filtered_raw
    if not raw:
        return [], has_mate_shields

    # 过滤物理不可能的倒地扶起抖动 常规扶起需四秒半以上 三秒半内闪回视为识别毛刺
    raw_self_evs = sorted(
        (
            (float(e["t"]), str(e.get("type") or e.get("kind") or ""))
            for e in (events or ())
            if isinstance(e, dict)
            and isinstance(e.get("t"), (int, float))
            and str(e.get("type") or e.get("kind") or "") in ("knocked", "revived", "dead", "respawned")
        ),
        key=lambda x: x[0],
    )
    self_evs: list[tuple[float, str]] = []
    idx_e = 0
    while idx_e < len(raw_self_evs):
        et, ek = raw_self_evs[idx_e]
        if ek == "knocked" and idx_e + 1 < len(raw_self_evs):
            nt, nk = raw_self_evs[idx_e + 1]
            if nk == "revived" and (nt - et) < 3.5:
                idx_e += 2
                continue
        self_evs.append((et, ek))
        idx_e += 1

    def _infer_self_state(t_val: float, hp_val: Any, sh_val: Any, explicit: Any) -> str:
        if isinstance(explicit, str) and explicit in ("alive", "knocked", "dead"):
            return explicit
        st = "alive"
        for et, kind in self_evs:
            if et > t_val + 0.25:
                break
            if kind == "knocked":
                st = "knocked"
            elif kind in ("revived", "respawned"):
                st = "alive"
            elif kind == "dead":
                st = "dead"
        # 血甲物理交叉校验 仍有有效护甲或高白血时不可能处于倒地态
        if st == "knocked":
            if (isinstance(sh_val, (int, float)) and sh_val >= 15) or (isinstance(hp_val, (int, float)) and hp_val >= 55):
                st = "alive"
        if st == "alive" and isinstance(hp_val, (int, float)) and hp_val <= 0:
            if not (isinstance(sh_val, (int, float)) and sh_val >= 15):
                return "knocked"
        return st

    # 对连续短间隔同段采样做三点平滑 保留真实瞬换甲阶跃
    n = len(raw)
    out: list[dict[str, Any]] = []
    for i in range(n):
        cur = dict(raw[i])
        for field in ("self_hp", "self_shield", "mate1_hp", "mate1_shield", "mate2_hp", "mate2_shield"):
            v = cur.get(field)
            if v is None or i == 0 or i == n - 1:
                continue
            prev, nxt = out[i - 1], raw[i + 1]
            if prev["segment_id"] != cur["segment_id"] or nxt["segment_id"] != cur["segment_id"]:
                continue
            if (cur["t"] - prev["t"]) > 2.5 or (nxt["t"] - cur["t"]) > 2.5:
                continue
            pv, nv = prev.get(field), nxt.get(field)
            if pv is None or nv is None:
                continue
            # 压平向上单帧孤立尖刺 并在无白血划伤时压平一至两帧内的护甲归零遮挡闪烁
            if abs(float(pv) - float(nv)) <= 12.0 and (float(v) - float(pv)) >= 20.0:
                cur[field] = int(round(0.5 * (float(pv) + float(nv))))
            elif field.endswith("_shield") and float(v) <= 2.0 and float(pv) >= 20.0:
                hp_f = field.replace("_shield", "_hp")
                hp_p, hp_c = prev.get(hp_f), cur.get(hp_f)
                hp_clean = (hp_p is not None and hp_c is not None and float(hp_p) >= 95.0 and abs(float(hp_p) - float(hp_c)) <= 1.0)
                if hp_clean:
                    # 连续一两帧归零后在两秒半内无伤弹回原值 不可能由电池完成 属界面遮挡
                    for j_f in range(i + 1, min(n, i + 4)):
                        rf = raw[j_f]
                        if rf["segment_id"] != cur["segment_id"] or (rf["t"] - prev["t"]) > 3.2:
                            break
                        fv = rf.get(field)
                        if fv is not None and float(fv) >= float(pv) - 12.0:
                            cur[field] = int(round(float(pv)))
                            break

        cur["self_state"] = _infer_self_state(cur["t"], cur.get("self_hp"), cur.get("self_shield"), cur.get("self_state"))
        for m in ("mate1", "mate2"):
            ms = cur.get(f"{m}_state")
            if isinstance(ms, str) and ms in ("alive", "knocked", "dead"):
                continue
            mhp = cur.get(f"{m}_hp")
            msh = cur.get(f"{m}_shield")
            # 未显式提供队友状态时 不把单帧血量为零误推为倒地 遵循宁缺毋错
            if (mhp is not None and mhp > 0) or (msh is not None and msh > 0):
                cur[f"{m}_state"] = "alive"
            else:
                cur[f"{m}_state"] = None
        out.append(cur)
    return out, has_mate_shields


def _build_pose_lookup(samples: Sequence[dict[str, Any]]) -> list[tuple[float, int, tuple[float, float] | None, float | None, dict[str, Any] | None]]:
    out: list[tuple[float, int, tuple[float, float] | None, float | None, dict[str, Any] | None]] = []
    for s in samples or ():
        if not isinstance(s, dict) or not isinstance(s.get("t"), (int, float)):
            continue
        xy_raw = s.get("minimap_xy")
        xy = (
            (float(xy_raw[0]), float(xy_raw[1]))
            if isinstance(xy_raw, (list, tuple)) and len(xy_raw) == 2 and s.get("minimap_state") not in ("lost", "skydive")
            else None
        )
        hdg_raw = s.get("heading_deg")
        hdg = float(hdg_raw) if isinstance(hdg_raw, (int, float)) else None
        sz = s.get("safe_zone") if isinstance(s.get("safe_zone"), dict) else None
        out.append((float(s["t"]), int(s.get("segment_id") or 0), xy, hdg, sz))
    out.sort(key=lambda r: r[0])
    return out


def _nearest_pose(
    poses: Sequence[tuple[float, int, tuple[float, float] | None, float | None, dict[str, Any] | None]],
    t_val: float,
    seg_id: int | None = None,
    max_dt: float = 3.0,
) -> tuple[float, int, tuple[float, float] | None, float | None, dict[str, Any] | None] | None:
    if not poses:
        return None
    best = None
    best_dt = max_dt
    for row in poses:
        if seg_id is not None and row[1] != seg_id:
            continue
        dt = abs(row[0] - t_val)
        if dt < best_dt:
            best_dt = dt
            best = row
    return best


def _is_outside_safe_zone(
    t_val: float,
    seg_id: int,
    poses: Sequence[tuple[float, int, tuple[float, float] | None, float | None, dict[str, Any] | None]],
    ring_decisions: Sequence[dict[str, Any]],
) -> bool:
    pose = _nearest_pose(poses, t_val, seg_id, max_dt=3.0)
    if pose is None or pose[2] is None:
        return False
    px, py = pose[2]
    sz = pose[4]
    if sz is None:
        for rd in ring_decisions or ():
            if not isinstance(rd, dict) or not rd.get("observed"):
                continue
            if float(rd.get("t_start", 0.0)) - 1.0 <= t_val <= float(rd.get("t_end", 0.0)) + 1.0:
                if isinstance(rd.get("safe_zone"), dict):
                    sz = rd["safe_zone"]
                    break
    if not isinstance(sz, dict):
        return False
    try:
        cx, cy, r = float(sz["cx"]), float(sz["cy"]), float(sz["r"])
    except (KeyError, TypeError, ValueError):
        return False
    return math.hypot(px - cx, py - cy) > r + 0.002


def _spread_delta_after(
    t_onset: float,
    seg_id: int,
    spread_pts: Sequence[dict[str, Any]],
) -> float | None:
    """计算进承压后八秒内最近队友距离变化 负数为靠拢 正数为拉散"""
    if not spread_pts:
        return None
    before_vals = [
        float(p["nearest_mate_m"])
        for p in spread_pts
        if isinstance(p, dict)
        and (p.get("segment_id") is None or int(p["segment_id"]) == seg_id)
        and (t_onset - 3.0) <= float(p.get("t", -999.0)) <= (t_onset + 1.0)
        and isinstance(p.get("nearest_mate_m"), (int, float))
    ]
    after_vals = [
        float(p["nearest_mate_m"])
        for p in spread_pts
        if isinstance(p, dict)
        and (p.get("segment_id") is None or int(p["segment_id"]) == seg_id)
        and (t_onset + 3.0) <= float(p.get("t", -999.0)) <= (t_onset + 8.5)
        and isinstance(p.get("nearest_mate_m"), (int, float))
    ]
    if not before_vals or not after_vals:
        return None
    return round(float(np.median(after_vals)) - float(np.median(before_vals)), 1)


def _compute_push_kinematics(
    t_trigger: float,
    seg_id: int,
    poses: Sequence[tuple[float, int, tuple[float, float] | None, float | None, dict[str, Any] | None]],
    spread_pts: Sequence[dict[str, Any]],
    map_span_meters: float | None,
) -> tuple[float | None, float | None, float | None]:
    """测算破甲或击倒后六秒内本人沿朝向推进位移 启动延迟与队友前压同步度"""
    if not map_span_meters or map_span_meters <= 0 or not poses:
        return None, None, None
    p0 = _nearest_pose(poses, t_trigger, seg_id, max_dt=2.5)
    if p0 is None or p0[2] is None or p0[3] is None:
        return None, None, None
    x0, y0 = p0[2]
    rad = math.radians(p0[3])
    fx, fy = math.sin(rad), -math.cos(rad)

    self_max_fwd = 0.0
    push_latency: float | None = None
    for t_p, s_p, xy_p, _, _ in poses:
        if s_p != seg_id or xy_p is None:
            continue
        dt = t_p - t_trigger
        if dt < 0.3 or dt > 6.5:
            continue
        fwd = ((xy_p[0] - x0) * fx + (xy_p[1] - y0) * fy) * map_span_meters
        if fwd > self_max_fwd:
            self_max_fwd = fwd
        if push_latency is None and fwd >= 6.0:
            push_latency = round(dt, 2)

    # 存在可见队友小地图坐标时 测算队友沿本人朝向的前压同步度
    push_sync: float | None = None
    if spread_pts and self_max_fwd >= 8.0:
        base_mates = [
            p.get("mates_xy")
            for p in spread_pts
            if isinstance(p, dict)
            and (p.get("segment_id") is None or int(p["segment_id"]) == seg_id)
            and (t_trigger - 2.5) <= float(p.get("t", -999.0)) <= (t_trigger + 1.0)
            and isinstance(p.get("mates_xy"), list)
            and len(p["mates_xy"]) > 0
        ]
        later_mates = [
            (float(p["t"]), p.get("mates_xy"))
            for p in spread_pts
            if isinstance(p, dict)
            and (p.get("segment_id") is None or int(p["segment_id"]) == seg_id)
            and (t_trigger + 1.5) <= float(p.get("t", -999.0)) <= (t_trigger + 6.5)
            and isinstance(p.get("mates_xy"), list)
            and len(p["mates_xy"]) > 0
        ]
        if base_mates and later_mates:
            b_pts = [m for m in base_mates[-1] if isinstance(m, (list, tuple)) and len(m) == 2]
            if b_pts:
                bx = sum(float(m[0]) for m in b_pts) / len(b_pts)
                by = sum(float(m[1]) for m in b_pts) / len(b_pts)
                mate_max_fwd = -1e9
                for _, l_list in later_mates:
                    l_pts = [m for m in l_list if isinstance(m, (list, tuple)) and len(m) == 2]
                    if not l_pts:
                        continue
                    lx = sum(float(m[0]) for m in l_pts) / len(l_pts)
                    ly = sum(float(m[1]) for m in l_pts) / len(l_pts)
                    mfwd = ((lx - bx) * fx + (ly - by) * fy) * map_span_meters
                    if mfwd > mate_max_fwd:
                        mate_max_fwd = mfwd
                if mate_max_fwd > -1e8:
                    push_sync = round(max(0.0, min(1.0, mate_max_fwd / max(self_max_fwd, 10.0))), 2)

    return round(self_max_fwd, 1), push_latency, push_sync


def _extract_enemy_hits(
    events: Sequence[dict[str, Any]],
    fights: Sequence[dict[str, Any]],
) -> tuple[list[tuple[float, str]], list[float]]:
    """提取己方观测到的敌方倒地与击杀时间点 用于互换与反打判定"""
    enemy_downs: list[tuple[float, str]] = []
    enemy_kills: list[float] = []
    for e in events or ():
        if not isinstance(e, dict) or not isinstance(e.get("t"), (int, float)):
            continue
        tp = str(e.get("type") or e.get("kind") or "")
        t_e = float(e["t"])
        if tp in ("knock", "assist_knock", "kill"):
            enemy_downs.append((t_e, tp))
        if tp == "kill":
            enemy_kills.append(t_e)
    for fw in fights or ():
        if not isinstance(fw, dict):
            continue
        if int(fw.get("kills_gained") or 0) > 0:
            f0 = float(fw.get("t_start") or 0.0)
            t_f = max(f0, float(fw.get("t_last") or f0))
            if not any((f0 - 2.0) <= ek <= (t_f + 12.0) for ek in enemy_kills):
                enemy_downs.append((t_f, "kill"))
                enemy_kills.append(t_f)
    enemy_downs.sort(key=lambda x: x[0])
    enemy_kills.sort()
    return enemy_downs, enemy_kills


def _extract_damage_deltas(samples: Sequence[dict[str, Any]]) -> list[tuple[float, int, int]]:
    """从累计伤害样本流中还原每次正向伤害增量"""
    out: list[tuple[float, int, int]] = []
    prev_dmg: int | None = None
    for s in samples or ():
        if not isinstance(s, dict) or not isinstance(s.get("t"), (int, float)):
            continue
        d = s.get("damage")
        if not isinstance(d, (int, float)):
            continue
        di = int(d)
        if prev_dmg is not None and di > prev_dmg:
            out.append((float(s["t"]), int(s.get("segment_id") or 0), di - prev_dmg))
        if prev_dmg is None or di > prev_dmg:
            prev_dmg = di
    return out


def _linked_fight_id(t0: float, t1: float, seg_id: int, fights: Sequence[dict[str, Any]]) -> int | None:
    best_id: int | None = None
    best_ov = -1.0
    for fw in fights or ():
        if not isinstance(fw, dict):
            continue
        if fw.get("segment_id") is not None and int(fw["segment_id"]) != seg_id:
            continue
        f0 = float(fw.get("t_start") or 0.0)
        f1 = max(f0, float(fw.get("t_last") or f0))
        ov = min(t1 + 3.0, f1 + 3.0) - max(t0 - 3.0, f0 - 3.0)
        if ov > 0 and ov > best_ov:
            best_ov = ov
            best_id = int(fw.get("fight_id", 0)) or None
    return best_id


def _solve_defense_episodes(
    ticks: list[dict[str, Any]],
    *,
    fights: Sequence[dict[str, Any]],
    events: Sequence[dict[str, Any]],
    enemy_downs: Sequence[tuple[float, str]],
    poses: Sequence[tuple[float, int, tuple[float, float] | None, float | None, dict[str, Any] | None]],
    ring_decisions: Sequence[dict[str, Any]],
    spread_pts: Sequence[dict[str, Any]],
    duration: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[float, int, float, bool]]]:
    """运行防守承压五级状态机 返回防守回合 瞬换甲与承伤时间线"""
    if not ticks:
        return [], [], []

    members = ("self", "mate1", "mate2")
    # 维护各成员护甲上限包络与瞬换甲记录
    cap_by_idx: list[dict[str, int | None]] = []
    armor_swaps: list[dict[str, Any]] = []
    incoming_timeline: list[tuple[float, int, float, bool]] = []

    cap_state: dict[str, int | None] = {m: None for m in members}
    low_stable_since: dict[str, float | None] = {m: None for m in members}
    prev_mem: dict[str, dict[str, Any] | None] = {m: None for m in members}
    grace_until: dict[str, float] = {m: -1e9 for m in members}
    had_prev_shield_drop: dict[str, float] = {m: -1e9 for m in members}
    last_down_t: dict[str, float] = {m: -1e9 for m in members}
    broken_since_reset: dict[str, bool] = {m: False for m in members}

    # 预先计算每帧状态特征 便于前瞻稳态与止血判断
    enriched: list[dict[str, Any]] = []
    prev_seg: int | None = None

    for idx, tk in enumerate(ticks):
        t = tk["t"]
        seg = tk["segment_id"]
        if prev_seg is not None and seg != prev_seg:
            for m in members:
                prev_mem[m] = None
                grace_until[m] = t + 12.0 if seg > 0 else -1e9
                broken_since_reset[m] = False
                low_stable_since[m] = None
        prev_seg = seg

        # 刷新护甲上限包络与安全区内外状态
        cur_caps: dict[str, int | None] = {}
        outside_ring = _is_outside_safe_zone(t, seg, poses, ring_decisions)
        in_fight_near = any(
            float(fw.get("t_start", 0.0)) - 4.0 <= t <= float(fw.get("t_last", 0.0)) + 4.0
            for fw in fights or ()
            if isinstance(fw, dict)
        )

        tick_events: list[dict[str, Any]] = []
        tick_total_combat_dmg = 0.0
        tick_any_break = False

        for m in members:
            hp = tk.get(f"{m}_hp")
            sh = tk.get(f"{m}_shield")
            st = tk.get(f"{m}_state")
            pm = prev_mem[m]

            if sh is not None:
                c_est = _ceil_to_25(float(sh))
                if cap_state[m] is None or c_est > cap_state[m]:
                    cap_state[m] = c_est
                    low_stable_since[m] = None
                elif sh >= 50 and c_est < cap_state[m]:
                    if low_stable_since[m] is None:
                        low_stable_since[m] = t
                    elif t - low_stable_since[m] >= 20.0:
                        cap_state[m] = c_est
                        low_stable_since[m] = None
                else:
                    low_stable_since[m] = None
                if sh >= 15 and t < grace_until[m]:
                    grace_until[m] = -1e9
            cur_caps[m] = cap_state[m]

            if pm is not None:
                dt = t - pm["t"]
                p_st = pm["state"]
                p_sh = pm["shield"]
                p_hp = pm["hp"]

                # 拉起或复活后十二秒零甲免疫
                if p_st in ("knocked", "dead") and st == "alive":
                    grace_until[m] = t + 12.0
                    broken_since_reset[m] = False

                # 瞬换甲物理判别 五秒大电无法在掉甲四秒内完成 借此区分真实换甲与大电拉满
                if (
                    st == "alive"
                    and p_st == "alive"
                    and sh is not None
                    and p_sh is not None
                    and 0.0 < dt <= 1.25
                    and (sh - p_sh) >= 50
                    and (t - had_prev_shield_drop[m]) <= 4.0
                    and t >= grace_until[m]
                ):
                    armor_swaps.append({
                        "t": t,
                        "segment_id": seg,
                        "member": m,
                        "from_shield": int(p_sh),
                        "to_shield": int(sh),
                    })
                    if sh >= 50:
                        broken_since_reset[m] = False

                # 计算护甲与白血掉落 护甲掉落天然免疫吃毒
                d_sh = (float(p_sh) - float(sh)) if (p_sh is not None and sh is not None and dt <= 4.5) else 0.0
                d_hp = (float(p_hp) - float(hp)) if (p_hp is not None and hp is not None and dt <= 4.5) else 0.0

                # 有甲时仅掉白血必为毒圈或毒气 过滤非敌方枪线伤害
                is_ring_burn = False
                if d_sh <= 0 and d_hp > 0:
                    if (sh is not None and sh >= 10) or (outside_ring and not in_fight_near and (t - had_prev_shield_drop[m]) > 12.0):
                        is_ring_burn = True

                if d_sh > 0 and st == "alive":
                    had_prev_shield_drop[m] = t
                    tick_total_combat_dmg += d_sh
                    tick_events.append({"kind": "shield_drop", "member": m, "amount": d_sh})

                if d_hp > 0 and not is_ring_burn and st == "alive":
                    tick_total_combat_dmg += d_hp

                # 碎甲判定 要求前帧有有效护甲且不在拉起免疫期
                if (
                    st == "alive"
                    and p_sh is not None
                    and sh is not None
                    and p_sh >= 15
                    and sh <= 2
                    and dt <= 4.5
                    and t >= grace_until[m]
                ):
                    is_rebreak = broken_since_reset[m]
                    broken_since_reset[m] = True
                    tick_any_break = True
                    tick_events.append({"kind": "shield_break", "member": m, "rebreak": is_rebreak})

                # 战斗倒地与成盒判定 过滤队友空槽拔线 纯吃毒倒地与六秒内重复倒地抖动
                if p_st == "alive" and st in ("knocked", "dead") and (t - last_down_t[m]) >= 6.0:
                    recent_combat = (
                        (t - had_prev_shield_drop[m]) <= 12.0
                        or in_fight_near
                        or (not outside_ring)
                    )
                    if recent_combat and not is_ring_burn:
                        last_down_t[m] = t
                        tick_events.append({"kind": "down", "member": m, "state": st})

            if st is not None:
                prev_mem[m] = {"t": t, "hp": hp, "shield": sh, "state": st}
            elif pm is not None and pm["state"] == "alive":
                # 队友拔线或空槽消失 清除前态但不触发战斗倒地
                prev_mem[m] = None

        if tick_total_combat_dmg > 0 or tick_any_break:
            incoming_timeline.append((t, seg, tick_total_combat_dmg, tick_any_break))

        # 计算全队存活人数 倒地人数与可战完整度
        alive_members: list[str] = []
        knocked_cnt = 0
        readiness_vals: list[float] = []
        min_hp: float | None = None
        all_shield_ready = True
        any_shield_tracked = False
        for m in members:
            st = tk.get(f"{m}_state")
            if st == "knocked":
                knocked_cnt += 1
            if st != "alive":
                continue
            alive_members.append(m)
            hp_v = tk.get(f"{m}_hp")
            sh_v = tk.get(f"{m}_shield")
            cap_v = cur_caps.get(m)
            if hp_v is not None:
                min_hp = float(hp_v) if min_hp is None else min(min_hp, float(hp_v))
            if sh_v is not None and cap_v is not None:
                any_shield_tracked = True
                if sh_v < 50 or sh_v < 0.75 * cap_v:
                    all_shield_ready = False
                if hp_v is not None:
                    readiness_vals.append((float(hp_v) + float(sh_v)) / float(100 + cap_v))
            elif hp_v is not None:
                readiness_vals.append(float(hp_v) / 100.0)

        mean_ready = (sum(readiness_vals) / len(readiness_vals)) if readiness_vals else 0.0
        is_ready_instant = (
            knocked_cnt == 0
            and len(alive_members) >= 1
            and any_shield_tracked
            and all_shield_ready
            and mean_ready >= 0.85
            and (min_hp is None or min_hp >= 65.0)
        )

        cap_by_idx.append(cur_caps)
        enriched.append({
            "t": t,
            "seg": seg,
            "alive_count": len(alive_members),
            "knocked_count": knocked_cnt,
            "outside_ring": outside_ring,
            "events": tick_events,
            "combat_dmg": tick_total_combat_dmg,
            "any_break": tick_any_break,
            "ready_instant": is_ready_instant,
            "self_state": tk.get("self_state"),
        })

    # 记录每段末时间戳 用于识别右删失样本
    seg_end_t: dict[int, float] = {}
    for row in enriched:
        seg_end_t[row["seg"]] = max(seg_end_t.get(row["seg"], 0.0), row["t"])

    def _is_reset_stable_at(start_i: int) -> bool:
        """校验连续两秒半内无新增重击伤害与新碎甲倒地"""
        base = enriched[start_i]
        if not base["ready_instant"]:
            return False
        t0 = base["t"]
        seg0 = base["seg"]
        cum_dmg = 0.0
        for j in range(start_i + 1, len(enriched)):
            rj = enriched[j]
            if rj["seg"] != seg0 or (rj["t"] - t0) > 2.5:
                break
            cum_dmg += rj["combat_dmg"]
            if cum_dmg >= 20.0 or rj["any_break"] or rj["knocked_count"] > 0:
                return False
            if any(ev["kind"] == "down" for ev in rj["events"]):
                return False
        return True

    # 运行防守承压回合状态机
    episodes: list[dict[str, Any]] = []
    cur_ep: dict[str, Any] | None = None
    recent_drops: list[tuple[float, int, float]] = []

    def _finalize_ep(ep: dict[str, Any], outcome: str, t_end: float, *, reset_sec: float | None = None, ttc_sec: float | None = None) -> None:
        seg = ep["segment_id"]
        t_on = ep["t_onset"]
        s_end = seg_end_t.get(seg, duration)
        # 计算无偏十五秒与三十秒零减员生存率 提前结束段置空防右删失偏差
        def _surv_at(horizon: float) -> bool | None:
            if ep["t_first_down"] is not None:
                return (ep["t_first_down"] - t_on) > horizon
            if (s_end - t_on) < horizon - 1.0:
                return None
            return True

        swaps_in = [sw for sw in armor_swaps if sw["segment_id"] == seg and (t_on - 0.5) <= sw["t"] <= (t_end + 1.0)]
        l4_sub = ep.get("l4_subtype")
        episodes.append({
            "id": len(episodes) + 1,
            "fight_id": _linked_fight_id(t_on, t_end, seg, fights),
            "segment_id": seg,
            "side": "defense",
            "peak_level": ep["peak_level"],
            "level_label": DEFENSE_LABELS.get(ep["peak_level"], ep["peak_level"]),
            "l4_subtype": l4_sub,
            "t_onset": round(t_on, 2),
            "t_peak": round(ep["t_peak"], 2),
            "t_end": round(t_end, 2),
            "outcome": outcome,
            "outcome_label": OUTCOME_LABELS.get(outcome, outcome),
            "reset_sec": round(reset_sec, 2) if reset_sec is not None else None,
            "ttc_sec": round(ttc_sec, 2) if ttc_sec is not None else None,
            "alive_at_onset": ep["alive_at_onset"],
            "self_alive_at_onset": ep["self_alive_at_onset"],
            "broken_members": sorted(ep["broken_members"]),
            "rebreak_count": ep["rebreak_count"],
            "down_members": sorted(ep["down_members"]),
            "armor_swap": bool(swaps_in),
            "in_ring_pressure": bool(ep["in_ring_pressure"]),
            "spread_delta_m": _spread_delta_after(t_on, seg, spread_pts),
            "survive_15s": _surv_at(15.0),
            "survive_30s": _surv_at(30.0),
            "reversed_to_offense": False,
            "linked_counter_id": None,
            "source_team_id": None,
        })

    for i, row in enumerate(enriched):
        t = row["t"]
        seg = row["seg"]

        # 切存活段先结算未闭合回合
        if cur_ep is not None and seg != cur_ep["segment_id"]:
            _finalize_ep(cur_ep, "censored" if (t - cur_ep["t_onset"]) < 4.0 else "disengaged", cur_ep["last_t"])
            cur_ep = None
            recent_drops.clear()

        # 统计六秒滑动窗掉甲累计 用于触发轻度消耗
        for ev in row["events"]:
            if ev["kind"] == "shield_drop":
                recent_drops.append((t, seg, float(ev["amount"])))
        recent_drops = [d for d in recent_drops if d[1] == seg and (t - d[0]) <= 6.0]
        cum_drop_6s = sum(d[2] for d in recent_drops)
        max_single_drop = max((float(ev["amount"]) for ev in row["events"] if ev["kind"] == "shield_drop"), default=0.0)
        has_break_ev = any(ev["kind"] == "shield_break" for ev in row["events"])
        has_down_ev = any(ev["kind"] == "down" for ev in row["events"])

        # 启动新防守承压回合
        if cur_ep is None:
            if has_down_ev or has_break_ev or cum_drop_6s >= 25.0 or max_single_drop >= 20.0:
                init_lvl = "L4" if has_down_ev else ("L2" if has_break_ev else "L1")
                cur_ep = {
                    "segment_id": seg,
                    "t_onset": t,
                    "t_peak": t,
                    "last_t": t,
                    "last_dmg_t": t,
                    "peak_level": init_lvl,
                    "alive_at_onset": max(1, row["alive_count"]),
                    "self_alive_at_onset": row["self_state"] == "alive",
                    "broken_members": set(),
                    "rebreak_count": 0,
                    "down_members": set(),
                    "t_first_down": None,
                    "l4_subtype": None,
                    "in_ring_pressure": row["outside_ring"],
                }
        if cur_ep is None:
            continue

        cur_ep["last_t"] = t
        if row["combat_dmg"] > 0 or has_break_ev or has_down_ev:
            cur_ep["last_dmg_t"] = t
        if row["outside_ring"]:
            cur_ep["in_ring_pressure"] = True

        # 更新成员碎甲 重复碎甲与倒地状态
        for ev in row["events"]:
            if ev["kind"] == "shield_break":
                m = ev["member"]
                if m in cur_ep["broken_members"]:
                    cur_ep["rebreak_count"] += 1
                else:
                    cur_ep["broken_members"].add(m)
                need_l3 = 2
                next_lvl = "L3" if len(cur_ep["broken_members"]) >= need_l3 else "L2"
                if _DEF_ORDER[next_lvl] > _DEF_ORDER[cur_ep["peak_level"]]:
                    cur_ep["peak_level"] = next_lvl
                    cur_ep["t_peak"] = t
            elif ev["kind"] == "down":
                m = ev["member"]
                cur_ep["down_members"].add(m)
                if cur_ep["t_first_down"] is None:
                    cur_ep["t_first_down"] = t
                cur_ep["peak_level"] = "L4"
                cur_ep["t_peak"] = t

        # 发生己方减员 区分互换倒地与无互换先倒并闭合回合
        if cur_ep["t_first_down"] is not None:
            td = cur_ep["t_first_down"]
            traded = any((td - 6.0) <= ed_t <= (td + 2.0) for ed_t, _ in enemy_downs)
            cur_ep["l4_subtype"] = "L4_trade" if traded else "L4_unanswered"
            _finalize_ep(cur_ep, "casualty", td, ttc_sec=max(0.0, td - cur_ep["t_onset"]))
            cur_ep = None
            recent_drops.clear()
            continue

        # 达成稳态重整条件并闭合回合
        if (t - cur_ep["t_onset"]) >= 1.0 and _is_reset_stable_at(i):
            _finalize_ep(cur_ep, "reset_success", t, reset_sec=max(0.0, t - cur_ep["t_onset"]))
            cur_ep = None
            recent_drops.clear()
            continue

        # 带伤反打打出击倒且停火五秒以上 闭合为反打止损
        if (t - cur_ep["last_dmg_t"]) >= 5.0:
            has_counter_knock = any(cur_ep["t_onset"] <= ed_t <= t for ed_t, _ in enemy_downs)
            if has_counter_knock:
                _finalize_ep(cur_ep, "counter_win", t)
                cur_ep = None
                recent_drops.clear()
                continue

        # 脱战十秒以上无新增承压且未拉满 闭合为脱战结束
        if (t - cur_ep["last_dmg_t"]) >= 10.0:
            _finalize_ep(cur_ep, "disengaged", cur_ep["last_dmg_t"])
            cur_ep = None
            recent_drops.clear()

    if cur_ep is not None:
        end_t = cur_ep["last_t"]
        outc = "censored" if (duration - cur_ep["t_onset"]) < 4.0 else "disengaged"
        _finalize_ep(cur_ep, outc, end_t)

    return episodes, armor_swaps, incoming_timeline


def _incoming_pause_after(
    t_counter: float,
    seg_id: int,
    incoming_timeline: Sequence[tuple[float, int, float, bool]],
    def_episodes: Sequence[dict[str, Any]],
    horizon: float = 12.0,
) -> float:
    """计算反打后连续多少秒内无重击伤害与新碎甲倒地 作为止血判据"""
    cum = 0.0
    for ti, si, dmg, brk in incoming_timeline:
        if si != seg_id or ti <= t_counter + 0.2:
            continue
        if ti - t_counter > horizon:
            break
        cum += dmg
        if brk or cum >= 20.0:
            return round(max(0.0, ti - t_counter), 2)
    for dep in def_episodes:
        if dep["segment_id"] != seg_id:
            continue
        if dep["outcome"] == "casualty" and t_counter < dep["t_end"] <= t_counter + horizon:
            return round(max(0.0, dep["t_end"] - t_counter), 2)
    return round(horizon, 2)


def _solve_offense_episodes(
    *,
    def_episodes: list[dict[str, Any]],
    ticks: Sequence[dict[str, Any]],
    incoming_timeline: Sequence[tuple[float, int, float, bool]],
    samples: Sequence[dict[str, Any]],
    fights: Sequence[dict[str, Any]],
    events: Sequence[dict[str, Any]],
    audio_events: Sequence[dict[str, Any]],
    enemy_downs: Sequence[tuple[float, str]],
    enemy_kills: Sequence[float],
    poses: Sequence[tuple[float, int, tuple[float, float] | None, float | None, dict[str, Any] | None]],
    spread_pts: Sequence[dict[str, Any]],
    map_span_meters: float | None,
    duration: float,
    start_id: int,
) -> list[dict[str, Any]]:
    """解算双轴正交的进攻施压回合 含主动三类与抗压反打化解"""
    dmg_deltas = _extract_damage_deltas(samples)
    cracks = sorted(
        float(ae["t"])
        for ae in (audio_events or ())
        if isinstance(ae, dict) and ae.get("type") == "shield_crack" and isinstance(ae.get("t"), (int, float))
    )

    def _self_alive_at(t_val: float, seg_id: int) -> bool:
        if not ticks:
            # 无血甲采样时回退按事件流判断本人存活状态
            st = "alive"
            for e in events or ():
                if not isinstance(e, dict) or not isinstance(e.get("t"), (int, float)):
                    continue
                if float(e["t"]) > t_val + 0.25:
                    break
                tp = str(e.get("type") or e.get("kind") or "")
                if tp == "knocked":
                    st = "knocked"
                elif tp in ("revived", "respawned"):
                    st = "alive"
                elif tp == "dead":
                    st = "dead"
            return st == "alive"
        best = min(ticks, key=lambda r: abs(r["t"] - t_val))
        if abs(best["t"] - t_val) <= 3.0 and best["segment_id"] == seg_id:
            return best.get("self_state") == "alive"
        return True

    # 汇总候选进攻脉冲区间 以交火波次为主补充独立破甲
    raw_windows: list[dict[str, Any]] = []
    for fw in fights or ():
        if not isinstance(fw, dict):
            continue
        t0 = float(fw.get("t_start") or 0.0)
        t1 = max(t0, float(fw.get("t_last") or t0))
        raw_windows.append({
            "fight_id": int(fw.get("fight_id", 0)) or None,
            "segment_id": int(fw.get("segment_id") or 0),
            "t_start": t0,
            "t_end": t1,
            "damage_dealt": int(fw.get("total_damage") or 0),
            "kills_gained": int(fw.get("kills_gained") or 0),
            "primary_weapon": str(fw.get("primary_weapon") or "").strip().lower(),
        })

    # 补充不在现有交火窗口内的独立破甲时刻
    for ct in cracks:
        if not any((w["t_start"] - 2.0) <= ct <= (w["t_end"] + 2.0) for w in raw_windows):
            raw_windows.append({
                "fight_id": None,
                "segment_id": 0,
                "t_start": ct,
                "t_end": ct + 1.5,
                "damage_dealt": sum(d for td, _, d in dmg_deltas if ct - 1.5 <= td <= ct + 2.0),
                "kills_gained": 0,
                "primary_weapon": "",
            })
    raw_windows.sort(key=lambda w: w["t_start"])

    off_episodes: list[dict[str, Any]] = []
    next_id = start_id

    for w in raw_windows:
        t0, t1, seg = w["t_start"], w["t_end"], w["segment_id"]
        w_cracks = [ct for ct in cracks if (t0 - 1.0) <= ct <= (t1 + 1.5)]
        w_downs = [ed_t for ed_t, ed_k in enemy_downs if (t0 - 1.0) <= ed_t <= (t1 + 3.0) and ed_k in ("knock", "assist_knock", "kill")]
        w_kills = [ek for ek in enemy_kills if (t0 - 1.0) <= ek <= (t1 + 15.0)]
        dmg = int(w["damage_dealt"])
        if dmg < 50 and not w_cracks and not w_downs and w["kills_gained"] <= 0:
            continue

        # 确定客观输出强度等级
        multi_crack = any((w_cracks[k + 1] - w_cracks[k]) <= 4.5 for k in range(len(w_cracks) - 1))
        if w_downs or w["kills_gained"] > 0:
            peak_lvl = "O3"
        elif w_cracks:
            peak_lvl = "O2"
        else:
            peak_lvl = "O1"

        # 优先判定是否属于抗压后施压化解 与主动进攻严格互斥避免重复计数
        matched_def: dict[str, Any] | None = None
        for dep in def_episodes:
            if dep["segment_id"] != seg or dep["peak_level"] not in ("L2", "L3", "L4"):
                continue
            if dep.get("linked_counter_id") is not None:
                continue
            # 检查本波进攻是否在防守承压窗口内打出有效止损火力
            win_hi = min(dep["t_onset"] + 12.0, dep["t_end"] + 2.0)
            ov_lo = max(t0, dep["t_onset"])
            ov_hi = min(t1, win_hi)
            if ov_hi < ov_lo - 0.5:
                continue
            t_c = max(t0, dep["t_onset"])
            if not _self_alive_at(t_c, seg):
                continue
            # 三秒止损火力门槛 伤害达到六十或触发破甲击倒
            dmg_3s = sum(d for td, sd, d in dmg_deltas if sd == seg and (t_c - 0.5) <= td <= (t_c + 3.0))
            if dmg_3s == 0 and t0 >= dep["t_onset"] - 0.5 and (t1 - t0) <= 4.0:
                dmg_3s = dmg
            has_c_crack = any((t_c - 0.5) <= ct <= (t_c + 3.0) for ct in w_cracks)
            has_c_down = any((t_c - 0.5) <= dt_e <= (t_c + 3.0) for dt_e in w_downs)
            if dmg_3s >= 60 or has_c_crack or has_c_down:
                matched_def = dep
                break

        if matched_def is not None:
            t_c = max(t0, matched_def["t_onset"])
            pause_sec = _incoming_pause_after(t_c, seg, incoming_timeline, def_episodes)
            # 检查反打后是否仍有新增己方倒地
            new_down_within_4s = any(
                dep["segment_id"] == seg and dep["outcome"] == "casualty" and t_c < dep["t_end"] <= t_c + 4.0
                for dep in def_episodes
            )
            new_down_within_5s = any(
                dep["segment_id"] == seg and dep["outcome"] == "casualty" and t_c < dep["t_end"] <= t_c + 5.0
                for dep in def_episodes
            )
            has_o3_8s = any(t_c <= ed_t <= t_c + 8.0 for ed_t in w_downs)

            if duration > 0 and (duration - t_c) < 4.0 and not new_down_within_4s and not has_o3_8s:
                c_outcome = "censored"
            elif new_down_within_4s:
                c_outcome = "failed_dying_spray"
            elif has_o3_8s and not new_down_within_5s:
                c_outcome = "counter_reversal"
            elif not new_down_within_5s and pause_sec >= 4.5 and matched_def["outcome"] == "reset_success":
                c_outcome = "relief_and_reset"
            elif not new_down_within_5s and pause_sec >= 6.0 and matched_def["outcome"] in ("disengaged", "counter_win"):
                c_outcome = "relief_stalled"
            elif new_down_within_5s:
                c_outcome = "failed_dying_spray"
            else:
                c_outcome = "relief_stalled" if pause_sec >= 4.5 else "failed_dying_spray"

            ep = {
                "id": next_id,
                "fight_id": w["fight_id"],
                "segment_id": seg,
                "side": "offense",
                "tactic_type": "counter_relief",
                "tactic_label": TACTIC_LABELS["counter_relief"],
                "engagement_class": "counter",
                "peak_level": peak_lvl,
                "multi_crack": multi_crack,
                "triggered_by_defense_id": matched_def["id"],
                "defense_level_at_trigger": matched_def["peak_level"],
                "t_onset": round(t_c, 2),
                "t_crack": round(w_cracks[0], 2) if w_cracks else None,
                "t_knock": round(w_downs[0], 2) if w_downs else None,
                "t_end": round(max(t1, t_c), 2),
                "damage_dealt": dmg,
                "cracks_audio": len(w_cracks),
                "incoming_pause_sec": pause_sec,
                "outcome": c_outcome,
                "outcome_label": OUTCOME_LABELS.get(c_outcome, c_outcome),
                "good_dying_trade": bool(c_outcome == "failed_dying_spray" and (dmg >= 100 or len(w_cracks) >= 1)),
                "push_latency_sec": None,
                "push_sync": None,
                "target_team_id": None,
            }
            matched_def["linked_counter_id"] = next_id
            matched_def["reversed_to_offense"] = c_outcome in ("counter_reversal", "relief_and_reset", "relief_stalled")
            off_episodes.append(ep)
            next_id += 1
            continue

        # 主动进攻回合 区分团战推进与远程刷甲并计算前压同步度
        t_trig = w_downs[0] if w_downs else (w_cracks[0] if w_cracks else t0)
        self_fwd_m, push_lat, push_sync = _compute_push_kinematics(t_trig, seg, poses, spread_pts, map_span_meters)
        is_poke_wpn = w["primary_weapon"] in POKE_WEAPONS
        is_poke = (
            peak_lvl != "O3"
            and (
                (is_poke_wpn and (self_fwd_m is None or self_fwd_m < 12.0))
                or (peak_lvl == "O1" and (self_fwd_m is not None and self_fwd_m < 6.0) and dmg < 120)
            )
        )
        eng_cls = "poke" if is_poke else "commit"
        if peak_lvl == "O3":
            tactic = "knock_push"
        elif peak_lvl == "O2" and eng_cls == "commit":
            tactic = "crack_pressure"
        else:
            tactic = "poke_pressure"

        knock_to_fin: float | None = None
        if w_downs:
            first_k = w_downs[0]
            fin_cand = next((ek for ek in w_kills if ek >= first_k - 0.5), None)
            if fin_cand is not None:
                knock_to_fin = round(max(0.0, fin_cand - first_k), 2)
            o_outcome = "finished" if fin_cand is not None else "converted"
            if any(dep["segment_id"] == seg and dep["outcome"] == "casualty" and first_k < dep["t_end"] <= first_k + 15.0 for dep in def_episodes) and fin_cand is None:
                o_outcome = "reversed_to_loss"
        elif w_cracks:
            o_outcome = "converted" if any(w_cracks[0] <= ed_t <= w_cracks[0] + 15.0 for ed_t, _ in enemy_downs) else "pressured"
        else:
            o_outcome = "pressured"

        off_episodes.append({
            "id": next_id,
            "fight_id": w["fight_id"],
            "segment_id": seg,
            "side": "offense",
            "tactic_type": tactic,
            "tactic_label": TACTIC_LABELS[tactic],
            "engagement_class": eng_cls,
            "peak_level": peak_lvl,
            "multi_crack": multi_crack,
            "triggered_by_defense_id": None,
            "defense_level_at_trigger": None,
            "t_onset": round(t0, 2),
            "t_crack": round(w_cracks[0], 2) if w_cracks else None,
            "t_knock": round(w_downs[0], 2) if w_downs else None,
            "t_end": round(t1, 2),
            "damage_dealt": dmg,
            "cracks_audio": len(w_cracks),
            "knock_to_finish_sec": knock_to_fin,
            "self_push_m": self_fwd_m,
            "push_latency_sec": push_lat if eng_cls == "commit" and peak_lvl in ("O2", "O3") else None,
            "push_sync": push_sync if eng_cls == "commit" and peak_lvl in ("O2", "O3") else None,
            "outcome": o_outcome,
            "outcome_label": OUTCOME_LABELS.get(o_outcome, o_outcome),
            "target_team_id": None,
        })
        next_id += 1

    return off_episodes


def _summarize_pressure(
    def_episodes: Sequence[dict[str, Any]],
    off_episodes: Sequence[dict[str, Any]],
    armor_swaps: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """汇总无偏防守分层表 主动进攻效率表与抗压化解对照统计"""
    defense_by_level: dict[str, dict[str, Any]] = {}
    for lvl in ("L1", "L2", "L3", "L4"):
        grp = [e for e in def_episodes if e["peak_level"] == lvl]
        if not grp:
            continue
        non_cens = [e for e in grp if e["outcome"] != "censored"]
        den = len(non_cens)
        resets = [e for e in non_cens if e["outcome"] == "reset_success"]
        cas = [e for e in non_cens if e["outcome"] == "casualty"]
        cw = [e for e in non_cens if e["outcome"] == "counter_win"]
        s15 = [e["survive_15s"] for e in grp if e["survive_15s"] is not None]
        s30 = [e["survive_30s"] for e in grp if e["survive_30s"] is not None]
        rev = [e for e in non_cens if e.get("reversed_to_offense")]
        row: dict[str, Any] = {
            "count": len(grp),
            "reset_rate": _rate_or_none(len(resets), den),
            "casualty_rate": _rate_or_none(len(cas), den),
            "counter_win_rate": _rate_or_none(len(cw), den),
            "median_reset_sec": _median_or_none([float(e["reset_sec"]) for e in resets if e.get("reset_sec") is not None]),
            "median_ttc_sec": _median_or_none([float(e["ttc_sec"]) for e in cas if e.get("ttc_sec") is not None]),
            "survive_15s_rate": _rate_or_none(sum(1 for x in s15 if x), len(s15)),
            "survive_30s_rate": _rate_or_none(sum(1 for x in s30 if x), len(s30)),
            "reversal_rate": _rate_or_none(len(rev), den),
        }
        if lvl == "L4":
            row["unanswered"] = sum(1 for e in grp if e.get("l4_subtype") == "L4_unanswered")
            row["traded"] = sum(1 for e in grp if e.get("l4_subtype") == "L4_trade")
        defense_by_level[lvl] = row

    def _off_bucket(cls_name: str) -> dict[str, Any]:
        grp = [e for e in off_episodes if e.get("engagement_class") == cls_name]
        o1 = [e for e in grp if e["peak_level"] == "O1"]
        o2 = [e for e in grp if e["peak_level"] == "O2"]
        o3 = [e for e in grp if e["peak_level"] == "O3"]
        cracked_eps = [e for e in grp if int(e.get("cracks_audio") or 0) > 0]
        cracked_to_knock = [e for e in cracked_eps if e["peak_level"] == "O3" or e["outcome"] in ("converted", "finished")]
        o3_fin = [e for e in o3 if e["outcome"] == "finished"]
        return {
            "O1_count": len(o1),
            "O2_count": len(o2),
            "O3_count": len(o3),
            "crack_to_knock_rate": _rate_or_none(len(cracked_to_knock), len(cracked_eps)),
            "knock_to_finish_rate": _rate_or_none(len(o3_fin), len(o3)),
            "median_knock_to_finish_sec": _median_or_none([float(e["knock_to_finish_sec"]) for e in o3_fin if e.get("knock_to_finish_sec") is not None]),
            "median_push_sync": _median_or_none([float(e["push_sync"]) for e in grp if e.get("push_sync") is not None]),
            "median_push_latency_sec": _median_or_none([float(e["push_latency_sec"]) for e in grp if e.get("push_latency_sec") is not None]),
        }

    # 汇总抗压化解核心指标 含同级有反打与纯躲拉电因果对照
    l2plus_alive = [e for e in def_episodes if e["peak_level"] in ("L2", "L3", "L4") and e.get("self_alive_at_onset")]
    counters = [e for e in off_episodes if e.get("tactic_type") == "counter_relief"]
    counters_valid = [e for e in counters if e["outcome"] != "censored"]
    c_succ = [e for e in counters_valid if e["outcome"] in ("counter_reversal", "relief_and_reset", "relief_stalled")]
    c_rev = [e for e in counters_valid if e["outcome"] == "counter_reversal"]

    l23_with = [e for e in def_episodes if e["peak_level"] in ("L2", "L3") and e["outcome"] != "censored" and e.get("linked_counter_id") is not None]
    l23_without = [e for e in def_episodes if e["peak_level"] in ("L2", "L3") and e["outcome"] != "censored" and e.get("linked_counter_id") is None]
    s15_with = [e["survive_15s"] for e in l23_with if e["survive_15s"] is not None]
    s15_without = [e["survive_15s"] for e in l23_without if e["survive_15s"] is not None]

    counter_relief_summary = {
        "l2plus_alive_episodes": len(l2plus_alive),
        "counter_count": len(counters),
        "counter_fire_rate": _rate_or_none(len(counters), len(l2plus_alive)),
        "success_count": len(c_succ),
        "success_rate": _rate_or_none(len(c_succ), len(counters_valid)),
        "reversal_count": len(c_rev),
        "reversal_rate": _rate_or_none(len(c_rev), len(counters_valid)),
        "reset_rate_with_counter": _rate_or_none(sum(1 for e in l23_with if e["outcome"] == "reset_success"), len(l23_with)),
        "reset_rate_without_counter": _rate_or_none(sum(1 for e in l23_without if e["outcome"] == "reset_success"), len(l23_without)),
        "survive_15s_with_counter": _rate_or_none(sum(1 for x in s15_with if x), len(s15_with)),
        "survive_15s_without_counter": _rate_or_none(sum(1 for x in s15_without if x), len(s15_without)),
    }

    tactic_counts = {k: sum(1 for e in off_episodes if e.get("tactic_type") == k) for k in TACTIC_LABELS}

    return {
        "defense_by_level": defense_by_level,
        "offense_commit": _off_bucket("commit"),
        "offense_poke": _off_bucket("poke"),
        "tactic_counts": tactic_counts,
        "counter_relief": counter_relief_summary,
        "armor_swaps": len(armor_swaps),
    }


def solve_pressure_analytics(
    *,
    vitals_ticks: Sequence[Any] = (),
    samples: Sequence[dict[str, Any]] = (),
    fights: Sequence[dict[str, Any]] = (),
    events: Sequence[dict[str, Any]] = (),
    audio_events: Sequence[dict[str, Any]] = (),
    squad_spread: dict[str, Any] | None = None,
    ring_decisions: Sequence[dict[str, Any]] = (),
    map_span_meters: float | None = None,
    duration: float | None = None,
    observability: str = "pov_visual",
) -> dict[str, Any]:
    """统一入口 输出可直接写入复盘顶层的攻防双向压力分析块"""
    ticks, has_mate_shields = _normalize_vitals_ticks(vitals_ticks, events, samples)
    poses = _build_pose_lookup(samples)
    spread_pts = (
        squad_spread.get("points")
        if isinstance(squad_spread, dict) and isinstance(squad_spread.get("points"), list)
        else []
    )
    enemy_downs, enemy_kills = _extract_enemy_hits(events, fights)

    eff_dur = float(duration or 0.0)
    if eff_dur <= 0.0:
        cands = [r[0] for r in poses] + [tk["t"] for tk in ticks]
        eff_dur = max(cands, default=0.0)

    def_eps, armor_swaps, inc_tl = _solve_defense_episodes(
        ticks,
        fights=fights,
        events=events,
        enemy_downs=enemy_downs,
        poses=poses,
        ring_decisions=ring_decisions,
        spread_pts=spread_pts,
        duration=eff_dur,
    )
    off_eps = _solve_offense_episodes(
        def_episodes=def_eps,
        ticks=ticks,
        incoming_timeline=inc_tl,
        samples=samples,
        fights=fights,
        events=events,
        audio_events=audio_events,
        enemy_downs=enemy_downs,
        enemy_kills=enemy_kills,
        poses=poses,
        spread_pts=spread_pts,
        map_span_meters=map_span_meters,
        duration=eff_dur,
        start_id=len(def_eps) + 1,
    )

    all_eps = sorted([*def_eps, *off_eps], key=lambda e: (e["t_onset"], 0 if e["side"] == "defense" else 1))
    summary = _summarize_pressure(def_eps, off_eps, armor_swaps)

    if observability == "liveapi_60p":
        blindspots: list[str] = []
        vitals_scope = "liveapi_global"
    elif observability == "multi_pov_merged":
        blindspots = ["multi_target_dedup"]
        vitals_scope = "multi_pov_team"
    else:
        blindspots = ["mate_solo_cracks", "multi_target_dedup"]
        if not ticks:
            vitals_scope = "no_vitals"
            blindspots.insert(0, "vitals_unavailable")
        elif has_mate_shields:
            vitals_scope = "full_3p_shields"
        else:
            vitals_scope = "self_shield_plus_mate_hp"
            blindspots.insert(0, "mate_shields_pending")

    return {
        "schema_version": PRESSURE_SCHEMA_VERSION,
        "observability": observability,
        "squad_vitals_scope": vitals_scope,
        "known_blindspots": blindspots,
        "summary": summary,
        "armor_swap_events": armor_swaps,
        "episodes": all_eps,
    }


def attach_pressure_to_fights(
    fights: list[dict[str, Any]],
    pressure: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """不改动既有交火切分口径 为每波交火挂载最高攻防压力与瞬换甲标签"""
    if not fights or not isinstance(pressure, dict):
        return fights
    eps = pressure.get("episodes")
    if not isinstance(eps, list) or not eps:
        return fights

    by_fight_def: dict[int, list[dict[str, Any]]] = {}
    by_fight_off: dict[int, list[dict[str, Any]]] = {}
    for ep in eps:
        if not isinstance(ep, dict) or not ep.get("fight_id"):
            continue
        fid = int(ep["fight_id"])
        if ep.get("side") == "defense":
            by_fight_def.setdefault(fid, []).append(ep)
        elif ep.get("side") == "offense":
            by_fight_off.setdefault(fid, []).append(ep)

    out: list[dict[str, Any]] = []
    for fw in fights:
        if not isinstance(fw, dict):
            out.append(fw)
            continue
        item = dict(fw)
        fid = int(item.get("fight_id", 0))
        d_list = by_fight_def.get(fid) or []
        o_list = by_fight_off.get(fid) or []
        if d_list:
            top_d = max(d_list, key=lambda e: _DEF_ORDER.get(str(e.get("peak_level")), 0))
            item["defense_pressure"] = {
                "level": top_d["peak_level"],
                "label": top_d.get("level_label"),
                "l4_subtype": top_d.get("l4_subtype"),
                "outcome": top_d.get("outcome"),
                "outcome_label": top_d.get("outcome_label"),
                "reset_sec": top_d.get("reset_sec"),
                "armor_swap": any(bool(e.get("armor_swap")) for e in d_list),
            }
        if o_list:
            # 本波存在抗压反打时优先展示战术亮点 否则按输出强度选最高
            prio_o = sorted(
                o_list,
                key=lambda e: (
                    1 if e.get("tactic_type") == "counter_relief" else 0,
                    _OFF_ORDER.get(str(e.get("peak_level")), 0),
                ),
                reverse=True,
            )[0]
            item["offense_pressure"] = {
                "level": prio_o["peak_level"],
                "tactic_type": prio_o.get("tactic_type"),
                "tactic_label": prio_o.get("tactic_label"),
                "engagement_class": prio_o.get("engagement_class"),
                "outcome": prio_o.get("outcome"),
                "outcome_label": prio_o.get("outcome_label"),
                "push_sync": prio_o.get("push_sync"),
                "multi_crack": bool(prio_o.get("multi_crack")),
            }
        out.append(item)
    return out
