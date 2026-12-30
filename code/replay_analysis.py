"""赛后复盘分析核心：统一构建 v3.1 .replay.json、离线录像回扫与双视角协同诊断。

单点收口所有赛后时间轴组装逻辑，供以下两条路径共用：
1. match_replay_buffer.SealedMatchBuffer（局内黑盒轻量切片 -> 终局 <0.5s 原子封存，无录像也可用）
2. analyze_video_to_replay（已封装 MP4 录像经 evo-ffmpeg 离线单次硬解回扫）

严格遵守原则 1（零注入、零游戏内浮层）、原则 2（仅赛后后台运行）与原则 4（读不出填 null 不填 0）。
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import hud as hud_mod
import layout
import recorder
from crnn_runtime import (
    CrnnInferencer,
    DamageStreamTracker,
    FightSegmenter,
    get_canonical_hud_cropper,
    load_hot_inferencer,
    parse_clock_seconds,
    read_game_priors,
)
from paths import CONFIG_DIR, DATA_DIR

SCHEMA_VERSION = 1
REPLAY_SUFFIX = ".replay.json"
REPLAYS_DIR_NAME = "replays"
LATEST_INDEX_NAME = "latest.json"
MAX_REPLAY_FILES = 200

_MINIMAP_LAYOUT_PATH = CONFIG_DIR / "crnn_hud" / "minimap_layout.json"
_MINIMAP_CFG = json.loads(_MINIMAP_LAYOUT_PATH.read_text(encoding="utf-8")) if _MINIMAP_LAYOUT_PATH.is_file() else {}
_MINIMAP_BASE = tuple(_MINIMAP_CFG.get("base_resolution", (1920, 1080)))
_MINIMAP_REGIONS = _MINIMAP_CFG.get("regions") or {}

_WEAPONS_CFG_PATH = CONFIG_DIR / "weapons.json"
_WEAPON_LABELS: dict[str, str] = {}
if _WEAPONS_CFG_PATH.is_file():
    try:
        _w_raw = json.loads(_WEAPONS_CFG_PATH.read_text(encoding="utf-8")).get("weapons") or {}
        _WEAPON_LABELS = {k: str(v.get("zh") or k) for k, v in _w_raw.items() if isinstance(v, dict)}
    except (OSError, ValueError):
        _WEAPON_LABELS = {}


def replays_root(base_dir: Path | None = None) -> Path:
    return (Path(base_dir) if base_dir is not None else DATA_DIR) / REPLAYS_DIR_NAME


def replay_path_for_video(video_path: str | Path) -> Path:
    p = Path(video_path)
    return p.with_name(p.stem + REPLAY_SUFFIX)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    """先写 .part 再原子替换 杜绝面板读到半成品。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    part.write_text(data, encoding="utf-8")
    os.replace(part, path)
    return path


def load_replay_file(path: str | Path) -> dict[str, Any] | None:
    """仅读取明确已封存 sealed=True 的有效复盘文件 忽略 .part 临时文件。"""
    p = Path(path)
    if p.name.endswith(".part") or not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("sealed") is not True:
        return None
    if data.get("schema_version") != SCHEMA_VERSION:
        return None
    return data


def load_latest_replay(base_dir: Path | None = None) -> dict[str, Any] | None:
    root = replays_root(base_dir)
    index_path = root / LATEST_INDEX_NAME
    if not index_path.is_file():
        return None
    try:
        idx = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rel = idx.get("file") if isinstance(idx, dict) else None
    if not isinstance(rel, str) or not rel or "/" in rel or "\\" in rel or ".." in rel:
        return None
    return load_replay_file(root / rel)


def prune_old_replays(root: Path, keep: int = MAX_REPLAY_FILES) -> None:
    if not root.is_dir():
        return
    files = sorted(
        (p for p in root.glob(f"*{REPLAY_SUFFIX}") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for stale in files[keep:]:
        try:
            stale.unlink()
        except OSError:
            pass


def extract_hud_field_crops(hud: hud_mod.Hud, snip: hud_mod.Snip) -> dict[str, np.ndarray]:
    """优先走 585x120 6 图标梯度锚点裁剪（与 EVO-CRNN 分布一致） 缺失配置时回退 Hud 锚点。"""
    cropper = get_canonical_hud_cropper()
    if cropper is not None and snip is not None and snip.img.size and not getattr(snip, "custom", False):
        return cropper.crop_strip(snip.img)

    top = hud.cfg["top_right"]
    crops: dict[str, np.ndarray] = {}

    for name, spec in top["fields"].items():
        if name == "rp_delta" and getattr(snip, "custom", False):
            continue
        piece = snip.region(spec["roi"]).crop(spec["roi"], upscale=1, gray=False)
        if piece.size:
            crops[name] = piece

    if hud._icon_outline is not None:
        d = top["damage"]
        cell = d["cell"]
        d_snip = snip.region(cell)
        score, x, _ = hud_mod._best_match_region(d_snip.gray(cell), hud._icon_outline)
        if score >= d["min_similarity"]:
            left = cell[0] + x + d["template_box"][2] + 1
            right = cell[0] + cell[2]
            if right - left >= hud_mod.MIN_DIGIT_WIDTH:
                piece = d_snip.crop([left, cell[1], right - left, cell[3]], upscale=1, gray=False)
                if piece.size:
                    crops["damage"] = piece

    row = top["kp_row"]
    icons = hud._kp_icons(snip, row)
    if "kills" in icons or "assists" in icons:
        y, h = row["digits"]
        area_right = row["area"][0] + row["area"][2]
        r_snip = snip.region(row["area"])
        for name in hud_mod.KP_ROW:
            if name not in icons:
                continue
            left = icons[name][1] + 1
            right = min(left + row["digit_width"], area_right)
            later = [icons[k][0] for k in hud_mod.KP_ROW[hud_mod.KP_ROW.index(name) + 1 :] if k in icons]
            if later:
                right = min(right, later[0] - row["gap_before_next"])
            if right - left >= hud_mod.MIN_DIGIT_WIDTH:
                piece = r_snip.crop([left, y, right - left, h], upscale=1, gray=False)
                if piece.size:
                    crops[name] = piece
    return crops


def _crop_region_from_layout(
    frame: np.ndarray,
    region_key: str,
    *,
    game_ratio: float | None = None,
) -> np.ndarray | None:
    spec = _MINIMAP_REGIONS.get(region_key)
    if not spec or frame is None or frame.size == 0:
        return None
    anchor = tuple(spec["anchor"])
    roi = tuple(spec["roi"])
    prev_aspect = layout.game_aspect()
    try:
        if game_ratio is not None:
            layout.set_game_aspect(float(game_ratio))
        mapping = layout.Mapping(frame.shape, _MINIMAP_BASE, anchor)
        x0, y0, x1, y1 = mapping.box(roi)
        sx, sy = float(mapping.sx), float(mapping.sy)
    finally:
        if game_ratio is not None:
            layout.set_game_aspect(prev_aspect)
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, min(fw, x0)), max(0, min(fh, y0))
    x1, y1 = max(x0, min(fw, x1)), max(y0, min(fh, y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    sub = frame[y0:y1, x0:x1].copy()
    if spec.get("unsqueeze_to_base_aspect") and sx > 1e-6 and sy > 1e-6:
        stretch = sx / sy
        if abs(stretch - 1.0) >= 0.05:
            target_w = max(8, int(round(sub.shape[1] / stretch)))
            if target_w != sub.shape[1]:
                interp = cv2.INTER_AREA if target_w < sub.shape[1] else cv2.INTER_LINEAR
                sub = cv2.resize(sub, (target_w, sub.shape[0]), interpolation=interp)
    return sub


def detect_ring_closing(frame: np.ndarray, *, game_ratio: float | None = None) -> bool:
    """对齐 inmatch_cropper.detect_ring_closing_bar：白框贯通边界 OR 左端暖橙跑长双条件。"""
    bar = _crop_region_from_layout(frame, "ring_closing_bar", game_ratio=game_ratio)
    if bar is None or bar.size == 0 or bar.ndim != 3 or bar.shape[0] < 6 or bar.shape[1] < 40:
        return False
    spec = _MINIMAP_REGIONS.get("ring_closing_bar") or {}
    h, w = bar.shape[:2]
    g = cv2.cvtColor(bar, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ix0, ix1 = int(w * 0.04), int(w * 0.88)
    top_band = g[: max(2, h // 3), ix0:ix1]
    bot_band = g[h - max(2, h // 3) :, ix0:ix1]
    mid_band = g[max(1, h // 3) : max(2, h - h // 3), ix0:ix1]
    mid_med = np.median(mid_band, axis=0)
    top_edge = float((top_band.max(axis=0) >= mid_med + 18.0).mean())
    bot_edge = float((bot_band.max(axis=0) >= mid_med + 18.0).mean())
    border_ok = min(top_edge, bot_edge) >= float(spec.get("border_continuity_min", 0.68))

    band = bar[max(0, int(h * 0.20)) : max(1, int(h * 0.80)), :]
    b = band[:, :, 0].astype(np.int16)
    g_ch = band[:, :, 1].astype(np.int16)
    r = band[:, :, 2].astype(np.int16)
    warm = (r >= 120) & ((r - b) >= 40) & ((r - g_ch) >= 12)
    col_hit = warm.mean(axis=0) >= 0.30
    left_edge_hit = float(col_hit[: max(1, w // 6)].mean())
    best_run = cur_run = 0
    for hit in col_hit:
        if hit:
            cur_run += 1
            if cur_run > best_run:
                best_run = cur_run
        else:
            cur_run = 0
    warm_ok = (best_run / max(1, w)) >= float(spec.get("warm_run_ratio_min", 0.18)) and left_edge_hit >= 0.60
    return bool(border_ok or warm_ok)


def extract_clock_crop(
    frame: np.ndarray,
    *,
    game_ratio: float | None = None,
    closing: bool | None = None,
) -> tuple[np.ndarray | None, bool]:
    """按 7 画幅实测 minimap_layout.json 裁出缩圈时钟 返回 (crop_bgr, is_closing)。"""
    is_closing = detect_ring_closing(frame, game_ratio=game_ratio) if closing is None else bool(closing)
    key = "ring_clock_close" if is_closing else "ring_clock_wait"
    return _crop_region_from_layout(frame, key, game_ratio=game_ratio), is_closing


def extract_compass_heading_crop(frame: np.ndarray, *, game_ratio: float | None = None) -> np.ndarray | None:
    """裁出顶部指南针中心方位角数字格 附内带前景跨度门控过滤无指南针/过曝帧。"""
    sub = _crop_region_from_layout(frame, "compass_heading", game_ratio=game_ratio)
    if sub is None or sub.size == 0:
        return None
    spec = _MINIMAP_REGIONS.get("compass_heading") or {}
    min_span = float(spec.get("min_fg_inner_span", 20.0))
    h, w = sub.shape[:2]
    inner = sub[max(1, h // 6) : max(2, h - h // 6), max(1, w // 8) : max(2, w - w // 8)]
    if inner.size:
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY) if inner.ndim == 3 else inner
        span = float(np.percentile(gray, 98) - np.percentile(gray, 2))
        if span < min_span:
            return None
    return sub


def extract_minimap_96_gray(frame: np.ndarray, *, game_ratio: float | None = None) -> np.ndarray | None:
    """裁出小地图并反拉伸为 96x96 uint8 灰度图（9 KB/帧，与 BGR 里程计逐比特一致）。"""
    sub = _crop_region_from_layout(frame, "minimap", game_ratio=game_ratio)
    if sub is None or sub.size == 0:
        return None
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
    if gray.shape != (96, 96):
        gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    return gray.astype(np.uint8, copy=False)


def _filter_ring_clocks(
    raw_points: list[tuple[float, int | None, bool | None]],
    *,
    max_closing_sec: int = 299,
) -> list[tuple[int | None, str | None, bool | None]]:
    """三层护栏过滤缩圈倒计时：拦截 S.CC 别名（mm>=5 与 -35~-90s/s 陡降）并按 -1 s/s 一致性校验。"""
    n = len(raw_points)
    out: list[tuple[int | None, str | None, bool | None]] = [(None, None, None)] * n
    parsed: list[int | None] = []
    for _, sec, closing in raw_points:
        if sec is not None and closing and sec > max_closing_sec:
            parsed.append(None)
        else:
            parsed.append(sec)

    valid_idx = [i for i, sec in enumerate(parsed) if sec is not None]
    if not valid_idx:
        return out

    # 护栏二 缩圈态连续 -35~-90 s/s 陡降且无 -1 s/s 邻点支持判定为 S.CC 别名并剔除
    minus1_ok: set[int] = set()
    for pos, i in enumerate(valid_idx):
        t_i, _, _ = raw_points[i]
        sec_i = parsed[i]
        assert sec_i is not None
        for dpos in (-3, -2, -1, 1, 2, 3):
            nb = pos + dpos
            if 0 <= nb < len(valid_idx):
                j = valid_idx[nb]
                t_j, _, _ = raw_points[j]
                sec_j = parsed[j]
                assert sec_j is not None
                dt = t_j - t_i
                if 0.15 <= abs(dt) <= 10.0 and abs(sec_j - (sec_i - dt)) <= 3.5:
                    minus1_ok.add(i)
                    break

    alias_drop: set[int] = set()
    for pos in range(1, len(valid_idx)):
        i1, i2 = valid_idx[pos - 1], valid_idx[pos]
        if raw_points[i1][2] and raw_points[i2][2]:
            dt = raw_points[i2][0] - raw_points[i1][0]
            s1, s2 = parsed[i1], parsed[i2]
            if s1 is not None and s2 is not None and 0.15 <= dt <= 6.0:
                slope = (float(s2) - float(s1)) / dt
                if -90.0 <= slope <= -35.0:
                    if i1 not in minus1_ok:
                        alias_drop.add(i1)
                    if i2 not in minus1_ok:
                        alias_drop.add(i2)

    for i in valid_idx:
        if i in alias_drop:
            continue
        sec_i = parsed[i]
        if sec_i is None:
            continue
        if i in minus1_ok or len(valid_idx) == 1:
            closing_i = raw_points[i][2]
            mm, ss = divmod(sec_i, 60)
            fmt = f"{mm}:{ss:02d}" if closing_i else f"{mm:02d}:{ss:02d}"
            out[i] = (sec_i, fmt, closing_i)
    return out


def _primary_weapon_for_window(
    t_start: float,
    t_last: float,
    weapon_holds: list[dict[str, Any]] | None,
) -> str | None:
    if not weapon_holds:
        return None
    totals: dict[str, float] = {}
    for item in weapon_holds:
        weapon = item.get("weapon")
        if not weapon:
            continue
        s0 = float(item.get("start_s", item.get("start", 0.0)))
        s1 = float(item.get("end_s", item.get("end", s0)))
        overlap = min(t_last + 1.0, s1) - max(t_start - 1.0, s0)
        if overlap > 0:
            totals[weapon] = totals.get(weapon, 0.0) + overlap
    if not totals:
        return None
    return max(totals.items(), key=lambda kv: kv[1])[0]


def _build_combat_tags(
    fights: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    tags: list[dict[str, Any]] = []
    for f in fights:
        t0, t1 = float(f["t_start"]), float(f["t_last"])
        dmg = int(f["total_damage"])
        knocks = sum(1 for e in events if e.get("type") == "knock" and t0 - 2.0 <= float(e.get("t", -99)) <= t1 + 3.0)
        kills = int(f.get("kills_gained") or 0)
        if dmg >= 350 and kills == 0 and knocks == 0:
            tags.append({"kind": "chip_damage", "label": "高消耗未击倒", "t": t0, "fight_id": f["fight_id"], "detail": f"造成 {dmg} 伤害但无击倒/击杀"})
        elif float(f.get("peak_dps_3s") or 0.0) >= 120.0:
            tags.append({"kind": "high_burst", "label": "高爆发交火", "t": t0, "fight_id": f["fight_id"], "detail": f"3 秒峰值 DPS {f['peak_dps_3s']:.0f}"})
    return tags


def build_replay_payload(
    *,
    raw_ticks: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    events: list[dict[str, Any]] | None = None,
    weapon_holds: list[dict[str, Any]] | None = None,
    fullmap_anchors: list[dict[str, Any]] | None = None,
    audio_events: list[dict[str, Any]] | None = None,
    match_meta: dict[str, Any] | None = None,
    game_priors: dict[str, Any] | None = None,
    model_meta: dict[str, Any] | None = None,
    ended_at: str | None = None,
    source: str = "live_sealed",
) -> dict[str, Any]:
    """将原始离散解码帧统一过单调棘轮、交火分段、缩圈滤波并封装成 v3.1 .replay.json。"""
    tracker = DamageStreamTracker()
    segmenter = FightSegmenter()
    clock_raw = [(float(r["t"]), r.get("ring_clock_sec"), r.get("ring_closing")) for r in raw_ticks]
    clock_filtered = _filter_ring_clocks(clock_raw)

    samples: list[dict[str, Any]] = []
    last_squads: int | None = None
    last_players: int | None = None
    last_t = 0.0
    last_seg = 0

    for idx, tick in enumerate(raw_ticks):
        t = round(float(tick["t"]), 3)
        seg_id = int(tick.get("segment_id", 0))
        last_t, last_seg = t, seg_id

        sq = tick.get("squads_left")
        if isinstance(sq, int) and 1 <= sq <= 30:
            if last_squads is None or sq <= last_squads:
                last_squads = sq
        pl = tick.get("players_left")
        if isinstance(pl, int) and 1 <= pl <= 60:
            if last_players is None or pl <= last_players + 3:
                last_players = pl

        deltas = tracker.update(
            t,
            damage=tick.get("damage"),
            kills=tick.get("kills"),
            assists=tick.get("assists"),
            participation=tick.get("participation"),
        )
        segmenter.ingest(
            t,
            segment_id=seg_id,
            delta_damage=deltas["delta_damage"],
            delta_kills=deltas["delta_kills"],
            delta_assists=deltas["delta_assists"],
        )
        clk_sec, clk_str, clk_closing = clock_filtered[idx]
        samples.append(
            {
                "t": t,
                "segment_id": seg_id,
                "damage": tracker.damage_committed if (tick.get("damage") is not None or tracker.damage_committed > 0) else None,
                "kills": tracker.kills_committed if (tick.get("kills") is not None or tracker.kills_committed > 0) else None,
                "assists": tracker.assists_committed if (tick.get("assists") is not None or tracker.assists_committed > 0) else None,
                "participation": tracker.participation_committed if (tick.get("participation") is not None or tracker.participation_committed > 0) else None,
                "dps_3s": segmenter.rolling_dps(t, 3.0),
                "squads_left": last_squads,
                "players_left": last_players,
                "ring_phase": tick.get("ring_phase"),
                "ring_clock": clk_str,
                "ring_clock_sec": clk_sec,
                "ring_closing": clk_closing,
                "heading_deg": tick.get("heading_deg"),
                "minimap_xy": tick.get("minimap_xy"),
                "minimap_conf": tick.get("minimap_conf"),
                "minimap_state": tick.get("minimap_state"),
            }
        )

    flushed = tracker.flush()
    if flushed["delta_damage"] > 0:
        segmenter.ingest(last_t, segment_id=last_seg, delta_damage=flushed["delta_damage"])
        if samples:
            samples[-1]["damage"] = tracker.damage_committed
            samples[-1]["dps_3s"] = segmenter.rolling_dps(last_t, 3.0)

    fights: list[dict[str, Any]] = []
    for fw in segmenter.flush():
        item = fw.to_dict()
        w_code = _primary_weapon_for_window(fw.t_start, fw.t_last, weapon_holds)
        item["primary_weapon"] = w_code
        item["primary_weapon_label"] = _WEAPON_LABELS.get(w_code, w_code) if w_code else None
        fights.append(item)

    norm_events = sorted(
        (dict(e) for e in (events or []) if isinstance(e, dict) and isinstance(e.get("t"), (int, float))),
        key=lambda e: float(e["t"]),
    )
    peak_dps = max((float(f["peak_dps_3s"]) for f in fights), default=0.0)
    max_fight_dmg = max((int(f["total_damage"]) for f in fights), default=0)
    duration = round(max([last_t, *(float(s.get("t_end") or 0.0) for s in segments)], default=0.0), 3)

    return {
        "schema_version": SCHEMA_VERSION,
        "sealed": True,
        "source": source,
        "ended_at": ended_at or datetime.now().isoformat(timespec="seconds"),
        "duration": duration,
        "model_meta": model_meta or {},
        "game_priors": game_priors or {},
        "match": match_meta or {},
        "summary": {
            "final_damage": tracker.damage_committed if samples else None,
            "final_kills": tracker.kills_committed if samples else None,
            "final_assists": tracker.assists_committed if samples else None,
            "fights_count": len(fights),
            "max_fight_damage": max_fight_dmg,
            "peak_dps_3s": round(peak_dps, 2),
        },
        "segments": segments,
        "samples": samples,
        "fights": fights,
        "weapon_holds": list(weapon_holds or []),
        "fullmap_anchors": list(fullmap_anchors or []),
        "events": norm_events,
        "audio_events": list(audio_events or []),
        "combat_tags": _build_combat_tags(fights, norm_events),
    }


def _probe_video_dims(video_path: Path) -> tuple[int, int] | None:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h) if w > 0 and h > 0 else None
    finally:
        cap.release()


def _detect_video_aspect(video_path: Path, vw: int, vh: int) -> float | None:
    """在录像中段抽 3 帧试探常见比例（原比例 / 16:10 / 4:3） 选 6 图标锚点命中最多的一档。"""
    cropper = get_canonical_hud_cropper()
    if cropper is None:
        return None
    cap = cv2.VideoCapture(str(video_path))
    samples: list[np.ndarray] = []
    try:
        if not cap.isOpened():
            return None
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 10:
            return None
        for frac in (0.35, 0.55, 0.75):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * frac))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                samples.append(frame)
    finally:
        cap.release()
    if not samples:
        return None
    top_cfg = hud_mod.load_config(hud_mod.CONFIG_NAME)
    base = tuple(top_cfg["base_resolution"])
    top_box = top_cfg["top_right"]["box"]
    top_anchor = top_cfg["top_right"].get("anchor")
    prev_aspect = layout.game_aspect()
    best_ratio: float | None = None
    best_hits = -1
    try:
        for cand in (None, 16.0 / 10.0, 4.0 / 3.0):
            layout.set_game_aspect(cand)
            m = layout.Mapping((vh, vw), base, top_anchor)
            x0, y0, x1, y1 = m.box(top_box)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(vw, x1), min(vh, y1)
            if x1 - x0 < 60 or y1 - y0 < 20:
                continue
            hits = sum(len(cropper.crop_strip(f[y0:y1, x0:x1])) for f in samples)
            if hits > best_hits:
                best_hits = hits
                best_ratio = cand
    finally:
        layout.set_game_aspect(prev_aspect)
    return best_ratio if best_hits > 0 else None


def _extract_video_hud_strips(
    video_path: Path,
    *,
    fps: float = 2.0,
    game_ratio: float | None = None,
) -> tuple[list[tuple[float, np.ndarray, np.ndarray | None, bool | None]], tuple[int, int], float | None]:
    """使用 Evo 精简版 ffmpeg 单次按固定 fps 抽右上角条带 严格仅用白名单滤镜。"""
    dims = _probe_video_dims(video_path)
    if dims is None:
        raise RuntimeError(f"无法读取录像分辨率: {video_path}")
    vw, vh = dims
    eff_ratio = game_ratio if game_ratio is not None else _detect_video_aspect(video_path, vw, vh)
    top_cfg = hud_mod.load_config(hud_mod.CONFIG_NAME)
    base = tuple(top_cfg["base_resolution"])
    top_box = top_cfg["top_right"]["box"]
    top_anchor = top_cfg["top_right"].get("anchor")
    prev_aspect = layout.game_aspect()
    try:
        layout.set_game_aspect(eff_ratio)
        top_map = layout.Mapping((vh, vw), base, top_anchor)
        tx0, ty0, tx1, ty1 = top_map.box(top_box)
    finally:
        layout.set_game_aspect(prev_aspect)
    tx0, ty0 = max(0, (tx0 // 2) * 2), max(0, (ty0 // 2) * 2)
    tw = max(16, min(vw - tx0, ((tx1 - tx0 + 1) // 2) * 2))
    th = max(16, min(vh - ty0, ((ty1 - ty0 + 1) // 2) * 2))
    out_w, out_h = 585, 120

    ffmpeg = recorder.find_ffmpeg()
    if ffmpeg:
        vf = f"fps={fps:g}:start_time=0,crop={tw}:{th}:{tx0}:{ty0},scale={out_w}:{out_h}:flags=fast_bilinear"
        cmd = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-an",
            "-sn",
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=creation)
        frame_bytes = out_w * out_h * 3
        frames: list[tuple[float, np.ndarray, np.ndarray | None, bool | None]] = []
        idx = 0
        try:
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                strip = np.frombuffer(buf, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
                frames.append((idx / float(fps), strip, None, None))
                idx += 1
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait(timeout=15)
        if frames:
            return frames, (vw, vh), eff_ratio

    # 兜底方案 缺 ffmpeg 时用 OpenCV 跳帧读取
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        step = max(1, round(src_fps / max(fps, 0.25)))
        fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fidx % step == 0:
                strip = cv2.resize(frame[ty0 : ty0 + th, tx0 : tx0 + tw], (out_w, out_h), interpolation=cv2.INTER_AREA)
                clk, closing = extract_clock_crop(frame, game_ratio=eff_ratio)
                frames.append((fidx / float(src_fps), strip, clk, closing))
            fidx += 1
    finally:
        cap.release()
    return frames, (vw, vh), eff_ratio


def analyze_video_to_replay(
    video_path: str | Path,
    *,
    inferencer: CrnnInferencer | None = None,
    fps: float = 2.0,
    game_ratio: float | None = None,
    weapon_holds: list[dict[str, Any]] | None = None,
    write_sidecar: bool = True,
) -> dict[str, Any]:
    """对已封装完成的整局 MP4 执行赛后离线回扫 生成并原子写入 <video>.replay.json。"""
    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(video)
    engine = inferencer or load_hot_inferencer()
    if engine is None:
        raise RuntimeError("未找到可用的 EVO-CRNN 模型权重（请设置 EVO_CRNN_MODEL_DIR 或放入 models/evo_crnn/）")

    sidecar_path = video.with_suffix(".json")
    sidecar = {}
    if sidecar_path.is_file():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            sidecar = {}

    strips, (vw, vh), detected_ratio = _extract_video_hud_strips(video, fps=fps, game_ratio=game_ratio)
    hud = hud_mod.Hud(engine=None)
    top_box = hud.cfg["top_right"]["box"]
    base = tuple(hud.cfg["base_resolution"])
    fake_shape = (int(base[1]), int(base[0]), 3)

    batch_crops: list[np.ndarray] = []
    batch_fields: list[str] = []
    batch_refs: list[tuple[int, str]] = []
    raw_ticks: list[dict[str, Any]] = []

    for idx, (t_sec, strip, clk, closing_i) in enumerate(strips):
        # 将标准化右上角条带还原成轻量 Snip 复用 Hud 锚点与图标定位
        snip = hud_mod.Snip.__new__(hud_mod.Snip)
        snip.map = layout.Mapping(fake_shape, base, hud.cfg["top_right"].get("anchor"))
        snip.custom = False
        snip.sx = 1.0
        snip.box, snip.base = top_box, base
        snip.x0, snip.y0 = int(top_box[0]), int(top_box[1])
        snip.img = strip
        snip.regions = {}
        snip._thumb = None

        field_crops = extract_hud_field_crops(hud, snip)
        tick_entry: dict[str, Any] = {
            "t": t_sec,
            "segment_id": 0,
            "ring_closing": closing_i,
        }
        raw_ticks.append(tick_entry)
        for fname, crop in field_crops.items():
            batch_crops.append(crop)
            batch_fields.append(fname)
            batch_refs.append((idx, fname))
        if clk is not None and clk.size:
            batch_crops.append(clk)
            batch_fields.append("ring_clock")
            batch_refs.append((idx, "ring_clock"))

    # 分批送入 ConvCTCv2 防止大批量峰值内存过高
    chunk_size = 256
    for start in range(0, len(batch_crops), chunk_size):
        sub_crops = batch_crops[start : start + chunk_size]
        sub_fields = batch_fields[start : start + chunk_size]
        sub_refs = batch_refs[start : start + chunk_size]
        decoded = engine.infer_crops(sub_crops, fields=sub_fields, width=96)
        for (tick_idx, fname), dec in zip(sub_refs, decoded):
            if dec.rejected:
                continue
            if fname == "ring_clock":
                raw_ticks[tick_idx]["ring_clock_sec"] = parse_clock_seconds(dec.text)
            else:
                try:
                    raw_ticks[tick_idx][fname] = int(dec.text)
                except ValueError:
                    pass

    dur = float(sidecar.get("duration") or (raw_ticks[-1]["t"] if raw_ticks else 0.0))
    segments = [{"segment_id": 0, "state": "alive", "t_start": 0.0, "t_end": round(dur, 3)}]
    payload = build_replay_payload(
        raw_ticks=raw_ticks,
        segments=segments,
        events=sidecar.get("events") or [],
        weapon_holds=weapon_holds,
        match_meta=sidecar.get("match") or {},
        game_priors={
            **read_game_priors(),
            "video_resolution": [vw, vh],
            **({"detected_aspect_ratio": round(detected_ratio, 4)} if detected_ratio is not None else {}),
        },
        model_meta=engine.model_summary(),
        ended_at=sidecar.get("ended"),
        source="offline_video",
    )
    if write_sidecar:
        atomic_write_json(replay_path_for_video(video), payload)
    return payload


def compute_duo_synergy(
    replay_a: dict[str, Any],
    replay_b: dict[str, Any],
    *,
    offset_sec: float = 0.0,
) -> dict[str, Any]:
    """基于双方已封存复盘的 fights 窗口计算双排集火同步率与重叠区间。"""
    fights_a = replay_a.get("fights") or []
    fights_b = replay_b.get("fights") or []
    overlaps: list[dict[str, Any]] = []
    total_a = 0.0
    total_overlap = 0.0
    for fa in fights_a:
        a0, a1 = float(fa["t_start"]), max(float(fa["t_last"]), float(fa["t_start"]) + 1.0)
        total_a += a1 - a0
        for fb in fights_b:
            b0 = float(fb["t_start"]) + offset_sec
            b1 = max(float(fb["t_last"]), float(fb["t_start"]) + 1.0) + offset_sec
            lo, hi = max(a0, b0), min(a1, b1)
            if hi > lo:
                total_overlap += hi - lo
                overlaps.append(
                    {
                        "t_start": round(lo, 3),
                        "t_end": round(hi, 3),
                        "duration": round(hi - lo, 3),
                        "fight_a": fa.get("fight_id"),
                        "fight_b": fb.get("fight_id"),
                        "damage_a": fa.get("total_damage"),
                        "damage_b": fb.get("total_damage"),
                    }
                )
    sync_ratio = round(min(1.0, total_overlap / total_a), 3) if total_a > 0 else None
    return {
        "sync_ratio": sync_ratio,
        "overlap_seconds": round(total_overlap, 2),
        "overlaps": overlaps,
    }
