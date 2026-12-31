"""局内缩圈倒计时一维 RANSAC 锁相解算与最后十秒小数秒别名护栏"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def parse_clock_to_seconds(text: str | None) -> int | None:
    """将分秒文本解析为总秒数 格式非法返回空值"""
    if not text or ":" not in text:
        return None
    parts = text.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        minutes = int(parts[0])
        seconds = int(parts[1])
    except ValueError:
        return None
    if not (0 <= minutes <= 59 and 0 <= seconds <= 59):
        return None
    return minutes * 60 + seconds


def format_seconds_to_clock(sec: int | None, *, leading_zero_min: bool = True) -> str | None:
    if sec is None or sec < 0:
        return None
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}" if leading_zero_min else f"{m}:{s:02d}"


@dataclass(frozen=True)
class RingClockSample:
    t: float
    raw_text: str | None
    ring_closing: bool
    confidence: float = 0.0
    segment_id: int = 0


@dataclass(frozen=True)
class SolvedRingClock:
    t: float
    ring_clock: str | None
    ring_clock_sec: int | None
    ring_closing: bool
    locked: bool
    inlier_count: int


def solve_ring_clock_timeline(
    samples: Sequence[RingClockSample],
    *,
    inlier_tol_sec: float = 1.5,
    min_inliers: int = 3,
    min_span_sec: float = 2.0,
    reset_jump_sec: float = 15.0,
    max_closing_sec: int = 299,
) -> list[SolvedRingClock]:
    """通过负一斜率 RANSAC 锁相去噪并回填缩圈倒计时 过滤十秒内小数秒别名"""
    n = len(samples)
    if n == 0:
        return []

    raw_parsed: list[int | None] = [parse_clock_to_seconds(s.raw_text) for s in samples]
    parsed: list[int | None] = list(raw_parsed)

    # 护栏一 缩圈态不存在超过五分钟的倒计时 直接过滤五至九秒小数点误读成冒号的别名
    for i, s in enumerate(samples):
        val = parsed[i]
        if val is not None and s.ring_closing and val > max_closing_sec:
            parsed[i] = None

    # 护栏二 缩圈态连续出现约负六十秒每秒陡降且无负一斜率邻点支持时判定为小数秒别名并剔除
    run_start = 0
    while run_start < n:
        run_end = run_start + 1
        while (
            run_end < n
            and samples[run_end].segment_id == samples[run_start].segment_id
            and samples[run_end].ring_closing == samples[run_start].ring_closing
        ):
            run_end += 1
        if samples[run_start].ring_closing:
            valid_idx = [k for k in range(run_start, run_end) if parsed[k] is not None]
            has_minus1_neighbor: set[int] = set()
            for pos, k in enumerate(valid_idx):
                t0_k = samples[k].t + float(parsed[k])
                for nb in (pos - 1, pos + 1):
                    if 0 <= nb < len(valid_idx):
                        kn = valid_idx[nb]
                        dt_nb = abs(samples[kn].t - samples[k].t)
                        t0_nb = samples[kn].t + float(parsed[kn])
                        if 0.15 <= dt_nb <= 6.0 and abs(t0_nb - t0_k) <= inlier_tol_sec:
                            has_minus1_neighbor.add(k)
                            break
            alias_drop: set[int] = set()
            for pos in range(1, len(valid_idx)):
                k1, k2 = valid_idx[pos - 1], valid_idx[pos]
                dt = samples[k2].t - samples[k1].t
                if 0.15 <= dt <= 6.0:
                    slope = (float(parsed[k2]) - float(parsed[k1])) / dt
                    if -90.0 <= slope <= -35.0:
                        if k1 not in has_minus1_neighbor:
                            alias_drop.add(k1)
                        if k2 not in has_minus1_neighbor:
                            alias_drop.add(k2)
            for k in alias_drop:
                parsed[k] = None
        run_start = run_end

    # 按分段和缩圈状态以及倒计时显著回升切分独立计时轮次
    groups: list[list[int]] = []
    cur: list[int] = [0]
    last_valid_t0: float | None = (
        samples[0].t + parsed[0] if parsed[0] is not None else None
    )
    confirmed_t0: float | None = None

    for i in range(1, n):
        prev = samples[i - 1]
        s = samples[i]
        split = (s.segment_id != prev.segment_id) or (s.ring_closing != prev.ring_closing)
        # 护栏三 缩圈态已锁相进入最后十二点五秒尾段时 丢弃偏离锁相值的突发跳变读数且不拆轮
        if (
            not split
            and s.ring_closing
            and confirmed_t0 is not None
            and parsed[i] is not None
        ):
            expected_rem = confirmed_t0 - s.t
            if -0.5 <= expected_rem <= 12.5 and abs(float(parsed[i]) - expected_rem) > inlier_tol_sec:
                parsed[i] = None

        if not split and parsed[i] is not None and last_valid_t0 is not None:
            t0_cur = s.t + parsed[i]
            # 只有连续两帧支持新零点才切轮 防止单帧误读把同一轮拆碎
            if t0_cur - last_valid_t0 > reset_jump_sec:
                next_confirms = False
                for j in range(i + 1, min(n, i + 4)):
                    if (
                        samples[j].segment_id == s.segment_id
                        and samples[j].ring_closing == s.ring_closing
                        and parsed[j] is not None
                        and abs((samples[j].t + parsed[j]) - t0_cur) <= 3.0
                    ):
                        next_confirms = True
                        break
                if next_confirms:
                    split = True
        if split:
            groups.append(cur)
            cur = [i]
            last_valid_t0 = s.t + parsed[i] if parsed[i] is not None else None
            confirmed_t0 = None
        else:
            cur.append(i)
            if parsed[i] is not None:
                cand_t0 = s.t + parsed[i]
                if last_valid_t0 is None:
                    last_valid_t0 = cand_t0
                elif abs(cand_t0 - last_valid_t0) <= inlier_tol_sec:
                    confirmed_t0 = cand_t0
                    last_valid_t0 = cand_t0
                elif abs(cand_t0 - last_valid_t0) <= reset_jump_sec:
                    last_valid_t0 = cand_t0
    groups.append(cur)

    solved: list[SolvedRingClock | None] = [None] * n

    for idxs in groups:
        valid_pts = [(idx, samples[idx].t, parsed[idx]) for idx in idxs if parsed[idx] is not None]
        closing_flag = samples[idxs[0]].ring_closing
        best_t0: float | None = None
        best_inliers: list[tuple[int, float, int]] = []

        # 一维零点共识搜索 候选点即为各观测的 t + sec
        for _, t_c, sec_c in valid_pts:
            t0_cand = t_c + float(sec_c)
            inliers = [
                pt for pt in valid_pts if abs((pt[1] + float(pt[2])) - t0_cand) <= inlier_tol_sec
            ]
            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_t0 = float(np.median([pt[1] + float(pt[2]) for pt in inliers]))

        span_ok = False
        if best_inliers:
            ts = [pt[1] for pt in best_inliers]
            span_ok = (max(ts) - min(ts)) >= min_span_sec or len(best_inliers) >= max(min_inliers, 4)

        if best_t0 is not None and len(best_inliers) >= min_inliers and span_ok:
            t_first_inlier = min(pt[1] for pt in best_inliers)
            t_last_inlier = max(pt[1] for pt in best_inliers)
            for idx in idxs:
                t_val = samples[idx].t
                rem_f = best_t0 - t_val
                rem = int(round(rem_f))
                # 仅在物理非负且不过度外推超出锚点范围时回填 避免在无时钟开局阶段伪造读数
                within_bounds = (
                    0 <= rem <= 3600
                    and (t_val >= t_first_inlier - 15.0)
                    and (t_val <= t_last_inlier + 15.0)
                )
                # 缩圈归零后游戏会保留约四秒归零显示 仅在原读数为零且贴近零点时保留零秒
                zero_hold = (
                    closing_flag
                    and raw_parsed[idx] == 0
                    and -5.0 <= rem_f < 0.0
                )
                if within_bounds or zero_hold:
                    sec_out = 0 if zero_hold else rem
                    solved[idx] = SolvedRingClock(
                        t=t_val,
                        ring_clock=format_seconds_to_clock(sec_out, leading_zero_min=not closing_flag),
                        ring_clock_sec=sec_out,
                        ring_closing=closing_flag,
                        locked=True,
                        inlier_count=len(best_inliers),
                    )
                else:
                    solved[idx] = SolvedRingClock(
                        t=t_val,
                        ring_clock=None,
                        ring_clock_sec=None,
                        ring_closing=closing_flag,
                        locked=False,
                        inlier_count=len(best_inliers),
                    )
        else:
            for idx in idxs:
                solved[idx] = SolvedRingClock(
                    t=samples[idx].t,
                    ring_clock=None,
                    ring_clock_sec=None,
                    ring_closing=closing_flag,
                    locked=False,
                    inlier_count=len(best_inliers),
                )

    return [item for item in solved if item is not None]
