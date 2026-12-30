"""Stage 1 multi-aspect evaluation for post-match replay (P0 / P1 / P2).

Reads from an isolated de-identified in-match image directory and outputs
structured JSON reports plus strictly de-identified tiny-crop inspection sheets
for clock, compass, and minimap regions only.
"""

from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from model.infer_onnx import OnnxHudInferencer
from preprocess.compass_reader import (
    CompassReading,
    bridge_compass_sequence,
    circular_diff_deg,
    detect_minimap_rotation_mode,
    estimate_compass_strip_shift_px,
    read_compass_heading_frame,
)
from preprocess.inmatch_cropper import (
    COMPASS_ANCHOR,
    COMPASS_HEADING_ROI,
    COMPASS_STRIP_ROI,
    MINIMAP_ANCHOR,
    MINIMAP_ROI,
    RING_CLOCK_CLOSE_ROI,
    RING_CLOCK_WAIT_ROI,
    RING_CLOSING_BAR_ROI,
    crop_inmatch_regions,
    detect_ring_closing_bar,
    has_minimap_frame,
    resolve_bars,
    unsqueeze_crop_to_base_aspect,
)
from preprocess.screen_cropper import ScreenMapping, crop_hud_top, parse_aspect


def _imread_unicode(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def _imwrite_unicode(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if ok:
        buf.tofile(str(path))


def _load_pool_items(pool_dir: Path, linked_sqlite: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load downloaded in_match items from isolated pool + map names via match_key."""
    map_by_match: dict[str, str] = {}
    sql_path = linked_sqlite if (linked_sqlite and linked_sqlite.exists()) else (pool_dir / "index.sqlite")
    if sql_path.exists():
        conn = sqlite3.connect(f"file:{sql_path.as_posix()}?mode=ro", uri=True)
        for (row_s,) in conn.execute("SELECT row FROM items"):
            r = json.loads(row_s)
            mk = r.get("match_key")
            ans = (r.get("meta") or {}).get("answers") or {}
            if mk and isinstance(ans, dict) and ans.get("map"):
                map_by_match[mk] = str(ans["map"])
        conn.close()

    items: list[dict[str, Any]] = []
    lbl_path = pool_dir / "labels.jsonl"
    if lbl_path.exists():
        with lbl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                rel = row.get("file")
                if not rel:
                    continue
                full = pool_dir / rel
                if full.exists():
                    row["_abs_path"] = full
                    items.append(row)
    else:
        # 边拉边跑模式 从只读参考索引按落盘文件 sha256 关联 避免锁冲突
        by_sha: dict[str, dict[str, Any]] = {}
        if sql_path.exists():
            conn = sqlite3.connect(f"file:{sql_path.as_posix()}?mode=ro", uri=True)
            for sha, row_s in conn.execute("SELECT sha256, row FROM items"):
                r = json.loads(row_s)
                if r.get("event") == "in_match":
                    by_sha[sha] = r
            conn.close()
        files_dir = pool_dir / "files"
        if files_dir.exists():
            for p in files_dir.rglob("*"):
                if p.is_file() and not p.name.endswith(".part") and p.stem in by_sha:
                    row = dict(by_sha[p.stem])
                    row["file"] = str(p.relative_to(pool_dir))
                    row["_abs_path"] = p
                    items.append(row)
    return items, map_by_match


def _measure_minimap_border_offset(frame_bgr: np.ndarray, aspect: str | None, bars: Any) -> dict[str, float] | None:
    """Measure detected white minimap frame edge vs ScreenMapping MINIMAP_ROI prediction."""
    asp, rbars = resolve_bars(frame_bgr, aspect=aspect, bars=bars)
    mp = ScreenMapping.create(frame_bgr.shape, MINIMAP_ANCHOR, asp, rbars)
    px0, py0, px1, py1 = mp.box(MINIMAP_ROI, frame_bgr.shape)
    h, w = frame_bgr.shape[:2]
    pad = 24
    sx0, sy0 = max(0, px0 - pad), max(0, py0 - pad)
    sx1, sy1 = min(w, px1 + pad), min(h, py1 + pad)
    patch = frame_bgr[sy0:sy1, sx0:sx1]
    if patch.shape[0] < 64 or patch.shape[1] < 64:
        return None
    g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gy = np.abs(np.diff(g, axis=0))
    gx = np.abs(np.diff(g, axis=1))
    # 在预期四条边各自正负 16px 内找最强直线梯度峰
    rx0, ry0 = px0 - sx0, py0 - sy0
    rx1, ry1 = px1 - sx0, py1 - sy0
    inner_x0, inner_x1 = max(0, rx0 + 18), min(g.shape[1], rx1 - 18)
    inner_y0, inner_y1 = max(0, ry0 + 18), min(g.shape[0], ry1 - 18)
    if inner_x1 <= inner_x0 + 10 or inner_y1 <= inner_y0 + 10:
        return None

    def peak_y(yc: int) -> tuple[int, float]:
        lo, hi = max(0, yc - 18), min(gy.shape[0], yc + 19)
        scores = gy[lo:hi, inner_x0:inner_x1].mean(axis=1)
        idx = int(np.argmax(scores))
        return lo + idx, float(scores[idx])

    def peak_x(xc: int) -> tuple[int, float]:
        lo, hi = max(0, xc - 18), min(gx.shape[1], xc + 19)
        scores = gx[inner_y0:inner_y1, lo:hi].mean(axis=0)
        idx = int(np.argmax(scores))
        return lo + idx, float(scores[idx])

    ty, ts = peak_y(ry0)
    by, bs = peak_y(ry1)
    lx, ls = peak_x(rx0)
    rx, rs = peak_x(rx1)
    if min(ts, bs, rs) < 12.0:
        return None
    return {
        "d_top": float((ty + sy0) - py0),
        "d_bot": float((by + sy0) - py1),
        "d_left": float((lx + sx0) - px0),
        "d_right": float((rx + sx0) - px1),
        "pred_w": float(px1 - px0),
        "pred_h": float(py1 - py0),
        "meas_w": float((rx + sx0) - (lx + sx0)),
        "meas_h": float((by + sy0) - (ty + sy0)),
        "sx": round(mp.sx, 4),
        "sy": round(mp.sy, 4),
    }


def _masked_minimap_vo_step(m0_bgr: np.ndarray, m1_bgr: np.ndarray, sz: int = 96) -> tuple[float, float, float]:
    """Compute masked 2D phase-correlation visual odometry shift and PSR between two minimaps."""
    g0 = cv2.cvtColor(cv2.resize(m0_bgr, (sz, sz), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(cv2.resize(m1_bgr, (sz, sz), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 仅使用无符号梯度幅值场并挖掉中心箭头区与边缘框
    def grad_field(g: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        # 软门限抑制弱压缩噪声
        return np.maximum(mag - 12.0, 0.0)

    yy, xx = np.ogrid[:sz, :sz]
    c = (sz - 1) / 2.0
    r2 = (xx - c) ** 2 + (yy - c) ** 2
    mask = ((r2 >= 13.0 ** 2) & (r2 <= 42.0 ** 2)).astype(np.float32)
    win = np.outer(np.hanning(sz), np.hanning(sz)).astype(np.float32) * mask

    e0 = grad_field(g0) * win
    e1 = grad_field(g1) * win
    if float(e0.std()) < 1.0 or float(e1.std()) < 1.0:
        return 0.0, 0.0, 0.0

    f0 = np.fft.fft2(e0)
    f1 = np.fft.fft2(e1)
    cross = f1 * np.conj(f0)
    corr = np.fft.ifft2(cross / np.maximum(np.abs(cross), 1e-3)).real
    peak_flat = int(np.argmax(corr))
    py, px = divmod(peak_flat, sz)
    peak = float(corr[py, px])

    # 计算峰旁瓣比 PSR 排除峰值周边 5x5 邻域
    side_mask = np.ones((sz, sz), dtype=bool)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            side_mask[(py + dy) % sz, (px + dx) % sz] = False
    sidelobes = corr[side_mask]
    psr = float((peak - sidelobes.mean()) / max(float(sidelobes.std()), 1e-6))

    sy = float(py if py <= sz // 2 else py - sz)
    sx = float(px if px <= sz // 2 else px - sz)
    return sx, sy, round(psr, 2)


def _tile_crops(imgs: list[np.ndarray], cols: int = 4, target_h: int = 64) -> np.ndarray | None:
    if not imgs:
        return None
    normed = []
    max_w = 0
    for im in imgs:
        if im is None or im.size == 0:
            continue
        h, w = im.shape[:2]
        nw = max(8, int(round(w * target_h / max(1, h))))
        r = cv2.resize(im, (nw, target_h), interpolation=cv2.INTER_AREA if h > target_h else cv2.INTER_CUBIC)
        normed.append(r)
        max_w = max(max_w, nw)
    if not normed:
        return None
    cell_w = max_w + 8
    cell_h = target_h + 8
    rows = (len(normed) + cols - 1) // cols
    canvas = np.full((rows * cell_h, cols * cell_w, 3), 24, dtype=np.uint8)
    for i, im in enumerate(normed):
        r, c = divmod(i, cols)
        h, w = im.shape[:2]
        canvas[r * cell_h + 4 : r * cell_h + 4 + h, c * cell_w + 4 : c * cell_w + 4 + w] = im
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 P0/P1/P2 audit on isolated in-match images")
    ap.add_argument("--pool-dir", type=Path, default=Path("work/inmatch_images"))
    ap.add_argument("--linked-sqlite", type=Path, default=None)
    ap.add_argument("--bg-onnx", type=Path, default=Path("work/release_v22/conv_ctc_v2_15ch_bg_dist_zpad.onnx"))
    ap.add_argument("--pca-onnx", type=Path, default=Path("work/release_v22/conv_ctc_v2_15ch_pca_fast.onnx"))
    ap.add_argument("--out-dir", type=Path, default=Path("work/exp_postmatch"))
    ap.add_argument("--max-per-aspect", type=int, default=45)
    ap.add_argument("--max-seq-matches", type=int, default=40)
    args = ap.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    items, map_by_match = _load_pool_items(args.pool_dir, args.linked_sqlite)
    print(f"Loaded {len(items)} downloaded in_match items; {len(map_by_match)} map-linked matches in sqlite")

    eng_bg = OnnxHudInferencer(str(args.bg_onnx), threads=1, backend="cv2")
    eng_pca = OnnxHudInferencer(str(args.pca_onnx), threads=1, backend="cv2")

    # 按画幅分层抽样做 P0 / P1 / 几何对齐评测
    by_aspect: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_match: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        asp = str(it.get("aspect") or "unknown")
        by_aspect[asp].append(it)
        mk = it.get("match_key")
        if mk:
            by_match[mk].append(it)

    rng = np.random.default_rng(2026)
    sampled: list[dict[str, Any]] = []
    for asp, bucket in sorted(by_aspect.items()):
        if len(bucket) <= args.max_per_aspect:
            sampled.extend(bucket)
        else:
            idxs = rng.choice(len(bucket), size=args.max_per_aspect, replace=False)
            sampled.extend(bucket[int(i)] for i in sorted(idxs))

    print(f"Stratified multi-aspect sample: {len(sampled)} frames across {len(by_aspect)} aspects")

    geom_by_aspect: dict[str, list[dict[str, float]]] = collections.defaultdict(list)
    p0_stats: dict[str, Any] = collections.Counter()
    p1_by_lang: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    p1_by_aspect: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    p1_bright_sky: collections.Counter = collections.Counter()
    hud_top_stats: collections.Counter = collections.Counter()

    # 仅收集极小局部裁片拼图供肉眼校验 绝不保存全屏与玩家昵称
    vis_clock_wait: list[np.ndarray] = []
    vis_clock_close: list[np.ndarray] = []
    vis_compass_lang: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    vis_minimap_aspect: dict[str, list[np.ndarray]] = collections.defaultdict(list)

    for it in sampled:
        img = _imread_unicode(it["_abs_path"])
        if img is None:
            continue
        asp = it.get("aspect") or None
        meta = it.get("meta") or {}
        bars = meta.get("bars")
        if bars is not None and isinstance(bars, list) and len(bars) == 4:
            bars_arg: Any = tuple(float(x) for x in bars)
        else:
            bars_arg = "auto"

        mm_ok, _ = has_minimap_frame(img, aspect=asp, bars=bars_arg)
        p0_stats["sampled_total"] += 1
        if not mm_ok:
            p0_stats["skipped_no_minimap"] += 1
            continue

        crops = crop_inmatch_regions(img, aspect=asp, bars=bars_arg)
        asp_key = str(asp or "unknown")
        lang_key = str(it.get("lang") or "unknown")

        # 几何边界核验
        b_err = _measure_minimap_border_offset(img, asp, bars_arg)
        if b_err is not None:
            geom_by_aspect[asp_key].append(b_err)

        # P0 缩圈时钟零样本统计
        p0_stats["total"] += 1
        if crops.ring_closing:
            p0_stats["closing_detected"] += 1
        cb_wait = eng_bg.infer_crops_v2([crops.ring_clock_wait], fields=["ring_clock"], width=128)[0]
        cp_wait = eng_pca.infer_crops_v2([crops.ring_clock_wait], fields=["ring_clock"], width=128)[0]
        cb_act = eng_bg.infer_crops_v2([crops.ring_clock], fields=["ring_clock"], width=128)[0]
        cp_act = eng_pca.infer_crops_v2([crops.ring_clock], fields=["ring_clock"], width=128)[0]
        if not cb_act.rejected:
            p0_stats["bg_accept"] += 1
        if not cp_act.rejected:
            p0_stats["pca_accept"] += 1
        if not cb_wait.rejected:
            p0_stats["bg_wait_accept"] += 1
        if not cp_wait.rejected:
            p0_stats["pca_wait_accept"] += 1

        # P1 指南针中心读数零样本统计
        hb = read_compass_heading_frame(img, eng_bg, aspect=asp, bars=bars_arg)
        hp = read_compass_heading_frame(img, eng_pca, aspect=asp, bars=bars_arg)
        strip_luma = float(cv2.cvtColor(crops.compass_strip, cv2.COLOR_BGR2GRAY).mean()) if crops.compass_strip.size else 0.0
        is_bright = strip_luma >= 165.0

        for bucket in (p1_by_lang[lang_key], p1_by_aspect[asp_key]):
            bucket["total"] += 1
            if hb.heading_deg is not None:
                bucket["bg_accept"] += 1
            if hp.heading_deg is not None:
                bucket["pca_accept"] += 1
            if hb.heading_deg is not None and hp.heading_deg is not None and int(hb.heading_deg) == int(hp.heading_deg):
                bucket["both_agree"] += 1
            elif hb.heading_deg is not None and hp.heading_deg is not None:
                bucket["both_disagree"] += 1
        if is_bright:
            p1_bright_sky["total"] += 1
            if hb.heading_deg is not None:
                p1_bright_sky["bg_accept"] += 1
            if hp.heading_deg is not None:
                p1_bright_sky["pca_accept"] += 1
            if hb.heading_deg is not None and hp.heading_deg is not None and int(hb.heading_deg) == int(hp.heading_deg):
                p1_bright_sky["both_agree"] += 1

        # 局内右上角 HUD 7 格冒烟检查
        hud_strip = crop_hud_top(img, aspect=asp, bars=bars_arg)
        if hud_strip.size > 0:
            hud_res, hud_meta = eng_bg.infer(hud_strip)
            hud_top_stats["total"] += 1
            if hud_meta.get("fields_detected", 0) > 0:
                hud_top_stats["any_field_ok"] += 1
            if hud_res.get("remaining_squads"):
                hud_top_stats["squads_ok"] += 1
            if hud_res.get("damage"):
                hud_top_stats["damage_non_null"] += 1

        # 采样可视化小图
        if not crops.ring_closing and len(vis_clock_wait) < 16 and crops.ring_clock_wait.size:
            vis_clock_wait.append(crops.ring_clock_wait)
        if crops.ring_closing and len(vis_clock_close) < 16 and crops.ring_clock_close.size:
            vis_clock_close.append(crops.ring_clock_close)
        if len(vis_compass_lang[lang_key]) < 8 and crops.compass_strip.size:
            # 拼上中心读数框方便一眼看三语方向字母
            asp_v, rbars_v = resolve_bars(img, aspect=asp, bars=bars_arg)
            mc = ScreenMapping.create(img.shape, COMPASS_ANCHOR, asp_v, rbars_v)
            vis_compass_lang[lang_key].append(mc.cut(img, (760, 44, 400, 78)))
        if len(vis_minimap_aspect[asp_key]) < 2 and crops.minimap.size:
            m_tag = cv2.resize(crops.minimap, (160, 160), interpolation=cv2.INTER_AREA)
            cv2.putText(m_tag, asp_key, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            vis_minimap_aspect[asp_key].append(m_tag)

    # 序列级测试 统计旋转小地图占比 1D 指南针相位桥接 与 2D 掩码相位里程计
    seq_matches = sorted(
        [(mk, lst) for mk, lst in by_match.items() if len(lst) >= 6],
        key=lambda kv: (-int(kv[0] in map_by_match), -len(kv[1])),
    )[: args.max_seq_matches]

    rot_modes: collections.Counter = collections.Counter()
    vo_psrs: list[float] = []
    vo_latencies_ms: list[float] = []
    compass_ppds: list[float] = []
    compass_bridged_count = 0
    storm_fog_frames = 0
    seq_total_frames = 0
    seq_dt_list: list[float] = []

    for mk, lst in seq_matches:
        lst_sorted = sorted(lst, key=lambda r: str(r.get("captured_at") or r.get("id") or ""))
        minimaps, headings, strips, t_secs, readings = [], [], [], [], []
        t0_epoch = None
        for r in lst_sorted[:30]:
            img = _imread_unicode(r["_abs_path"])
            if img is None:
                continue
            asp = r.get("aspect") or None
            bars = (r.get("meta") or {}).get("bars")
            bars_arg = tuple(float(x) for x in bars) if (isinstance(bars, list) and len(bars) == 4) else "auto"
            mm_ok, _ = has_minimap_frame(img, aspect=asp, bars=bars_arg)
            if not mm_ok:
                continue
            crops = crop_inmatch_regions(img, aspect=asp, bars=bars_arg)
            hb = read_compass_heading_frame(img, eng_bg, aspect=asp, bars=bars_arg)
            # 解析时间戳
            ts_raw = r.get("captured_at")
            t_val = float(len(t_secs)) * 1.0
            if isinstance(ts_raw, (int, float)):
                t_val = float(ts_raw) / (1000.0 if ts_raw > 1e11 else 1.0)
            elif isinstance(ts_raw, str):
                from datetime import datetime
                try:
                    t_val = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp()
                except ValueError:
                    pass
            if t0_epoch is None:
                t0_epoch = t_val
            t_rel = max(0.0, t_val - t0_epoch)
            if t_secs:
                dt = t_rel - t_secs[-1]
                if 0.05 <= dt <= 60.0:
                    seq_dt_list.append(dt)
            minimaps.append(crops.minimap)
            headings.append(hb.heading_deg)
            strips.append(crops.compass_strip)
            t_secs.append(t_rel)
            readings.append(hb)
            seq_total_frames += 1

            # 统计小地图外围非中心区的强暖橙或紫红毒圈雾占比
            if crops.minimap.size:
                hsv = cv2.cvtColor(cv2.resize(crops.minimap, (96, 96)), cv2.COLOR_BGR2HSV)
                h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
                fog = ((h_ch <= 16) | (h_ch >= 145)) & (s_ch >= 75) & (v_ch >= 55)
                if float(fog.mean()) >= 0.18:
                    storm_fog_frames += 1

        if len(minimaps) >= 4:
            mode, _ = detect_minimap_rotation_mode(minimaps, headings, t_secs=t_secs, max_dt_sec=15.0)
            rot_modes[mode] += 1
            bridged, ppd = bridge_compass_sequence(readings, strips, t_secs, max_gap_sec=6.0)
            if ppd != 3.6:
                compass_ppds.append(ppd)
            compass_bridged_count += sum(1 for b in bridged if b.source == "phase_bridge")

            for i in range(1, len(minimaps)):
                dt = t_secs[i] - t_secs[i - 1]
                if 0.05 <= dt <= 4.0:
                    t_vo = time.perf_counter()
                    dx, dy, psr = _masked_minimap_vo_step(minimaps[i - 1], minimaps[i])
                    vo_latencies_ms.append((time.perf_counter() - t_vo) * 1000.0)
                    vo_psrs.append(psr)

    # 汇总几何误差
    geom_summary = {}
    for asp_k, errs in sorted(geom_by_aspect.items()):
        if not errs:
            continue
        geom_summary[asp_k] = {
            "n": len(errs),
            "med_d_top": round(float(np.median([e["d_top"] for e in errs])), 2),
            "med_d_bot": round(float(np.median([e["d_bot"] for e in errs])), 2),
            "med_d_left": round(float(np.median([e["d_left"] for e in errs])), 2),
            "med_d_right": round(float(np.median([e["d_right"] for e in errs])), 2),
            "med_meas_wh": [
                round(float(np.median([e["meas_w"] for e in errs])), 1),
                round(float(np.median([e["meas_h"] for e in errs])), 1),
            ],
            "med_pred_wh": [
                round(float(np.median([e["pred_w"] for e in errs])), 1),
                round(float(np.median([e["pred_h"] for e in errs])), 1),
            ],
        }

    # 保存纯局部脱敏可视化小图
    for fname, im_list, cols, th in (
        ("vis_clock_wait.png", vis_clock_wait, 4, 48),
        ("vis_clock_close.png", vis_clock_close, 4, 48),
        ("vis_minimap_aspects.png", [im for k in sorted(vis_minimap_aspect) for im in vis_minimap_aspect[k]], 4, 160),
    ):
        sheet = _tile_crops(im_list, cols=cols, target_h=th)
        if sheet is not None:
            _imwrite_unicode(args.out_dir / fname, sheet)
    for lk, im_list in vis_compass_lang.items():
        sheet = _tile_crops(im_list, cols=2, target_h=72)
        if sheet is not None:
            _imwrite_unicode(args.out_dir / f"vis_compass_{lk}.png", sheet)

    report = {
        "pool_downloaded_total": len(items),
        "unique_matches_downloaded": len(by_match),
        "map_linked_matches_downloaded": sum(1 for mk in by_match if mk in map_by_match),
        "aspects_distribution": {k: len(v) for k, v in sorted(by_aspect.items(), key=lambda kv: -len(kv[1]))},
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "minimap_geometry_by_aspect": geom_summary,
        "p0_ring_clock_zeroshot": dict(p0_stats),
        "p0_hud_top_smoke": dict(hud_top_stats),
        "p1_compass_by_lang": {k: dict(v) for k, v in sorted(p1_by_lang.items())},
        "p1_compass_by_aspect": {k: dict(v) for k, v in sorted(p1_by_aspect.items())},
        "p1_compass_bright_sky": dict(p1_bright_sky),
        "p1_compass_calibrated_ppd_median": round(float(np.median(compass_ppds)), 3) if compass_ppds else None,
        "p1_compass_bridged_dropouts": compass_bridged_count,
        "p2_sequence_audit": {
            "matches_audited": len(seq_matches),
            "frames_audited": seq_total_frames,
            "rotation_modes": dict(rot_modes),
            "storm_fog_frame_ratio": round(storm_fog_frames / max(1, seq_total_frames), 4),
            "dt_median_sec": round(float(np.median(seq_dt_list)), 2) if seq_dt_list else None,
            "dt_p25_p75_sec": [
                round(float(np.percentile(seq_dt_list, 25)), 2),
                round(float(np.percentile(seq_dt_list, 75)), 2),
            ] if seq_dt_list else None,
            "vo_pairs_le_4s": len(vo_psrs),
            "vo_psr_median": round(float(np.median(vo_psrs)), 2) if vo_psrs else None,
            "vo_psr_ge_6_ratio": round(float(np.mean([p >= 6.0 for p in vo_psrs])), 4) if vo_psrs else None,
            "vo_latency_median_ms": round(float(np.median(vo_latencies_ms)), 3) if vo_latencies_ms else None,
        },
    }

    out_json = args.out_dir / "stage1_inmatch_eval.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_json}")
    print(json.dumps(report, ensure_ascii=False, indent=2)[:3500])


if __name__ == "__main__":
    main()
