#!/usr/bin/env python3
"""Build zero-leakage v2.2 ring_clock and compass_heading dataset from isolated in_match pool.

Stage 1 (--stage crop): filters active BR frames via has_minimap_frame, extracts
stratified multi-aspect ring_clock (wait + close) and compass_heading crops.
Stage 2 (--stage verify): runs GPU PP-OCRv6_medium_rec + PP-OCRv5_server_rec dual
agreement with strict Apex physical grammar checks, merges into zero-leakage
connected-component splits strictly bound to existing v2_full_unified splits.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from preprocess.inmatch_cropper import (
    crop_inmatch_regions,
    has_minimap_frame,
)
from preprocess.screen_cropper import parse_aspect
from preprocess.summary_gate import has_foreground_signal

RARE_ASPECTS = {"4:3-bars", "21:9", "16:11", "5:4", "29:20", "9:8", "13:8", "5:3"}
RING_CLOCK_STRICT_RE = re.compile(r"^(?:0[0-4]|[0-4]):[0-5]\d$")
COMPASS_STRICT_RE = re.compile(r"^(?:0{0,2}\d|0?[1-9]\d|[12]\d\d|3[0-5]\d)$")


def _read_bgr(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    if ok:
        buf.tofile(str(path))


def _load_existing_split_locks(
    unified_splits_dir: Path,
    real_neg_dir: Path | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Load existing file_key -> split and match_key -> split assignments to prevent leakage."""
    file_to_split: dict[str, str] = {}
    match_to_split: dict[str, str] = {}
    sources: list[tuple[str, Path]] = [(s, unified_splits_dir / f"{s}.jsonl") for s in ("train", "val", "test")]
    if real_neg_dir is not None:
        sources.extend((s, real_neg_dir / f"{s}_real_neg.jsonl") for s in ("train", "val", "test"))
    for split_name, p in sources:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            fk = str(r.get("file_key") or r.get("sha256") or "")
            mk = str(r.get("match_key") or "")
            if fk:
                file_to_split[fk] = split_name
            if mk:
                match_to_split[mk] = split_name
    return file_to_split, match_to_split


def stage_crop(
    pool_dir: Path,
    out_dir: Path,
    max_frames: int,
    seed: int,
) -> dict[str, Any]:
    """Extract ring_clock and compass_heading crops from isolated in_match image directory."""
    labels_path = pool_dir / "labels.jsonl"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing labels.jsonl in {pool_dir}")

    by_sha: dict[str, dict[str, Any]] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("event") != "in_match" or r.get("kind") != "image":
            continue
        rel = r.get("file")
        if not rel or not (pool_dir / rel).is_file():
            continue
        asp = str(r.get("aspect") or "")
        if parse_aspect(asp) is None:
            continue
        sha = str(r.get("sha256") or r.get("id"))
        if sha not in by_sha:
            by_sha[sha] = r

    all_rows = list(by_sha.values())
    rng = random.Random(seed)
    # 稀有画幅全量保留 主流画幅跨对局均衡抽样
    rare = [r for r in all_rows if r.get("aspect") in RARE_ASPECTS]
    main_by_asp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_rows:
        if r.get("aspect") not in RARE_ASPECTS:
            main_by_asp[str(r.get("aspect"))].append(r)

    selected = list(rare)
    if max_frames <= 0 or len(all_rows) <= max_frames:
        selected = all_rows
    else:
        rem = max(0, max_frames - len(selected))
        buckets = []
        for asp in sorted(main_by_asp):
            b = list(main_by_asp[asp])
            rng.shuffle(b)
            buckets.append(b)
        idx = 0
        while rem > 0 and buckets:
            b = buckets[idx % len(buckets)]
            if b:
                selected.append(b.pop())
                rem -= 1
                idx += 1
            else:
                buckets.pop(idx % len(buckets))

    crops_dir = out_dir / "crops"
    raw_rows: list[dict[str, Any]] = []
    stats = collections.Counter()

    for i, r in enumerate(selected, 1):
        img = _read_bgr(pool_dir / r["file"])
        if img is None:
            continue
        asp = str(r.get("aspect"))
        meta = r.get("meta") or {}
        bars_raw = meta.get("bars")
        bars_arg: Any = (
            tuple(float(x) for x in bars_raw)
            if isinstance(bars_raw, list) and len(bars_raw) == 4
            else "auto"
        )
        mm_ok, _ = has_minimap_frame(img, aspect=asp, bars=bars_arg)
        stats["scanned"] += 1
        if not mm_ok:
            stats["skipped_no_minimap"] += 1
            continue
        stats["valid_minimap"] += 1

        crops = crop_inmatch_regions(
            img,
            aspect=asp,
            bars=bars_arg,
            unsqueeze_clock=True,
            unsqueeze_compass=False,
            unsqueeze_minimap=False,
        )
        rec_id = str(r.get("id"))
        sha = str(r.get("sha256") or rec_id)
        mk = str(r.get("match_key") or "")
        lang = str(r.get("lang") or "unknown")

        # 保存缩圈时钟裁片 区分等待与缩圈中两个子字段
        clk_field = "ring_clock_close" if crops.ring_closing else "ring_clock_wait"
        if crops.ring_clock.size > 0 and has_foreground_signal(crops.ring_clock, min_inner_span=20.0):
            rel_clk = f"crops/{clk_field}/{rec_id}.png"
            _write_png(out_dir / rel_clk, crops.ring_clock)
            clk_luma = float(cv2.cvtColor(crops.ring_clock, cv2.COLOR_BGR2GRAY).mean())
            raw_rows.append(
                {
                    "id": f"{rec_id}__{clk_field}",
                    "source_id": rec_id,
                    "file_key": sha,
                    "match_key": mk,
                    "domain": "ring_clock",
                    "field": clk_field,
                    "aspect": asp,
                    "lang": lang,
                    "ring_closing": bool(crops.ring_closing),
                    "luma": round(clk_luma, 1),
                    "crop": str((out_dir / rel_clk).resolve()),
                }
            )
            stats[clk_field] += 1

        # 保存指南针中心读数裁片 并记录背景亮度便于保留亮天难例
        if crops.compass_heading.size > 0 and has_foreground_signal(crops.compass_heading, min_inner_span=18.0):
            rel_cmp = f"crops/compass_heading/{rec_id}.png"
            _write_png(out_dir / rel_cmp, crops.compass_heading)
            strip_luma = (
                float(cv2.cvtColor(crops.compass_strip, cv2.COLOR_BGR2GRAY).mean())
                if crops.compass_strip.size
                else 0.0
            )
            raw_rows.append(
                {
                    "id": f"{rec_id}__compass_heading",
                    "source_id": rec_id,
                    "file_key": sha,
                    "match_key": mk,
                    "domain": "compass",
                    "field": "compass_heading",
                    "aspect": asp,
                    "lang": lang,
                    "ring_closing": False,
                    "luma": round(strip_luma, 1),
                    "crop": str((out_dir / rel_cmp).resolve()),
                }
            )
            stats["compass_heading"] += 1

        if i % 1000 == 0:
            print(f"  cropped {i}/{len(selected)} | valid_mm={stats['valid_minimap']} crops={len(raw_rows)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_crops.jsonl"
    with raw_path.open("w", encoding="utf-8") as f:
        for row in raw_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {"selected_images": len(selected), "raw_crops": len(raw_rows), "stats": dict(stats)}
    (out_dir / "crop_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def _run_paddle_rec(model_name: str, paths: list[str], batch_size: int = 64) -> list[tuple[str, float]]:
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    from paddleocr import TextRecognition

    model = TextRecognition(model_name=model_name, device="gpu")
    out: list[tuple[str, float]] = []
    for i in range(0, len(paths), batch_size):
        chunk = paths[i : i + batch_size]
        preds = model.predict(input=chunk, batch_size=len(chunk))
        for res in preds:
            txt = str(res.get("rec_text", "") if isinstance(res, dict) else getattr(res, "rec_text", "")).strip()
            score = float(res.get("rec_score", 0.0) if isinstance(res, dict) else getattr(res, "rec_score", 0.0))
            out.append((txt, score))
        if (i // batch_size) % 25 == 0:
            print(f"  [{model_name}] {min(i + batch_size, len(paths))}/{len(paths)}", flush=True)
    return out


def _clean_text(domain: str, text: str) -> str:
    t = text.strip().replace(" ", "").replace("：", ":")
    if domain == "ring_clock":
        return t
    if domain == "compass":
        return t
    return t


def _save_audit_sheet(rows: list[dict[str, Any]], out_path: Path, max_n: int = 24) -> None:
    if not rows:
        return
    rng = random.Random(7)
    pick = list(rows)
    rng.shuffle(pick)
    pick = pick[:max_n]
    cells = []
    for r in pick:
        im = _read_bgr(Path(r["crop"]))
        if im is None:
            continue
        im2 = cv2.resize(im, (140, 48), interpolation=cv2.INTER_CUBIC)
        card = np.full((72, 148, 3), 24, dtype=np.uint8)
        card[20:68, 4:144] = im2
        tag = f"{r['text']} ({r['aspect'][:5]})"
        cv2.putText(card, tag, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        cells.append(card)
    if not cells:
        return
    cols = 4
    n_rows = (len(cells) + cols - 1) // cols
    canvas = np.full((n_rows * 72, cols * 148, 3), 18, dtype=np.uint8)
    for i, c in enumerate(cells):
        rr, cc = divmod(i, cols)
        canvas[rr * 72 : (rr + 1) * 72, cc * 148 : (cc + 1) * 148] = c
    _write_png(out_path, canvas)


def stage_verify_and_split(
    out_dir: Path,
    unified_splits_dir: Path,
    merged_out_dir: Path,
    real_neg_dir: Path | None = None,
    batch_size: int = 64,
    max_easy_compass: int = 1600,
    seed: int = 42,
) -> dict[str, Any]:
    """Dual-verify crops via GPU PP-OCRv6 + PP-OCRv5 and build leakage-free v2.2 splits."""
    raw_rows = [
        json.loads(line)
        for line in (out_dir / "raw_crops.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    paths = [r["crop"] for r in raw_rows]
    print(f"Running dual GPU PaddleOCR on {len(paths)} crops...", flush=True)
    v6_out = _run_paddle_rec("PP-OCRv6_medium_rec", paths, batch_size=batch_size)
    v5_out = _run_paddle_rec("PP-OCRv5_server_rec", paths, batch_size=batch_size)

    verified_clock: list[dict[str, Any]] = []
    verified_compass_hard: list[dict[str, Any]] = []
    verified_compass_easy: list[dict[str, Any]] = []
    rej_stats = collections.Counter()

    for r, (t6, s6), (t5, s5) in zip(raw_rows, v6_out, v5_out):
        dom = r["domain"]
        c6 = _clean_text(dom, t6)
        c5 = _clean_text(dom, t5)
        if c6 != c5 or not c6:
            rej_stats[f"{dom}_disagree"] += 1
            continue
        if dom == "ring_clock":
            if min(s6, s5) < 0.80:
                rej_stats["ring_clock_low_score"] += 1
                continue
            if not RING_CLOCK_STRICT_RE.fullmatch(c6):
                rej_stats["ring_clock_bad_grammar"] += 1
                continue
            # 等待态强制两位前导零 缩圈态放行一位或两位分钟
            if r["field"] == "ring_clock_wait" and len(c6.split(":")[0]) != 2:
                rej_stats["ring_clock_wait_format"] += 1
                continue
            rec = dict(r)
            rec["text"] = c6
            rec["ocr_v6_score"] = round(s6, 4)
            rec["ocr_v5_score"] = round(s5, 4)
            verified_clock.append(rec)
        else:
            if min(s6, s5) < 0.90:
                rej_stats["compass_low_score"] += 1
                continue
            if not COMPASS_STRICT_RE.fullmatch(c6):
                rej_stats["compass_bad_grammar"] += 1
                continue
            val = int(c6)
            if not (0 <= val <= 359):
                rej_stats["compass_range"] += 1
                continue
            # 指南针中心显示无前导零 统一规整整数文本
            norm_txt = str(val)
            rec = dict(r)
            rec["text"] = norm_txt
            rec["ocr_v6_score"] = round(s6, 4)
            rec["ocr_v5_score"] = round(s5, 4)
            # 亮天低对比 个位数 或稀有画幅作为高价值难例全部保留
            is_hard = (
                float(r.get("luma", 0.0)) >= 145.0
                or len(norm_txt) == 1
                or r.get("aspect") in RARE_ASPECTS
                or min(s6, s5) < 0.97
            )
            if is_hard:
                verified_compass_hard.append(rec)
            else:
                verified_compass_easy.append(rec)

    rng = random.Random(seed)
    rng.shuffle(verified_compass_easy)
    verified_compass = verified_compass_hard + verified_compass_easy[:max_easy_compass]
    all_verified = verified_clock + verified_compass

    # 写出抽检图便于训练前肉眼核验零标噪
    _save_audit_sheet(verified_clock, out_dir / "audit_verified_ring_clock.png", max_n=28)
    _save_audit_sheet(verified_compass, out_dir / "audit_verified_compass.png", max_n=28)

    # 绑定已有划分与真实负样本划分 保证同原图或同对局零跨集泄漏
    file_to_split, match_to_split = _load_existing_split_locks(unified_splits_dir, real_neg_dir=real_neg_dir)

    # 用并查集把新增样本按 file_key 与非空 match_key 聚成连通分量
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for rec in all_verified:
        fn = f"F:{rec['file_key']}"
        parent.setdefault(fn, fn)
        mk = rec.get("match_key") or ""
        if mk:
            mn = f"M:{mk}"
            parent.setdefault(mn, mn)
            union(fn, mn)

    comps: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    comp_locks: dict[str, set[str]] = collections.defaultdict(set)
    for rec in all_verified:
        root_k = find(f"F:{rec['file_key']}")
        comps[root_k].append(rec)
        if rec["file_key"] in file_to_split:
            comp_locks[root_k].add(file_to_split[rec["file_key"]])
        mk = rec.get("match_key") or ""
        if mk and mk in match_to_split:
            comp_locks[root_k].add(match_to_split[mk])

    # 按 8 比 1 比 1 分配未锁定的新连通分量
    comp_split: dict[str, str] = {}
    free_comps: list[tuple[str, int]] = []
    split_counts = collections.Counter()
    for rk, grp in comps.items():
        locks = comp_locks.get(rk, set())
        if len(locks) == 1:
            sp = next(iter(locks))
            comp_split[rk] = sp
            split_counts[sp] += len(grp)
        elif len(locks) > 1:
            # 极端跨切分冲突时丢弃该分量绝不泄漏
            rej_stats["split_lock_conflict"] += len(grp)
        else:
            free_comps.append((rk, len(grp)))

    rng.shuffle(free_comps)
    total_free = sum(sz for _, sz in free_comps)
    target_test = int(round(total_free * 0.10))
    target_val = int(round(total_free * 0.10))
    cur_test = cur_val = 0
    for rk, sz in free_comps:
        if cur_test < target_test:
            comp_split[rk] = "test"
            cur_test += sz
        elif cur_val < target_val:
            comp_split[rk] = "val"
            cur_val += sz
        else:
            comp_split[rk] = "train"
        split_counts[comp_split[rk]] += sz

    inmatch_splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rk, grp in comps.items():
        sp = comp_split.get(rk)
        if sp is None:
            continue
        for rec in grp:
            row = {
                "id": rec["id"],
                "field": rec["field"],
                "text": rec["text"],
                "crop": rec["crop"],
                "file_key": rec["file_key"],
                "match_key": rec["match_key"],
                "domain": rec["domain"],
                "split": sp,
            }
            inmatch_splits[sp].append(row)

    # 写出独立 inmatch 评测集 以及与 v2_full_unified 合并后的 v22_unified 训练集
    inmatch_sp_dir = out_dir / "splits"
    inmatch_sp_dir.mkdir(parents=True, exist_ok=True)
    merged_sp_dir = merged_out_dir / "splits"
    merged_sp_dir.mkdir(parents=True, exist_ok=True)

    merged_counts: dict[str, dict[str, int]] = {}
    check_files: dict[str, set[str]] = {}
    check_matches: dict[str, set[str]] = {}

    for sp in ("train", "val", "test"):
        with (inmatch_sp_dir / f"{sp}.jsonl").open("w", encoding="utf-8") as f:
            for row in inmatch_splits[sp]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        base_rows = [
            json.loads(line)
            for line in (unified_splits_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        combined = base_rows + inmatch_splits[sp]
        with (merged_sp_dir / f"{sp}.jsonl").open("w", encoding="utf-8") as f:
            for row in combined:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        dom_c = collections.Counter(r.get("domain") for r in combined)
        merged_counts[sp] = dict(dom_c)
        check_files[sp] = {str(r.get("file_key") or "") for r in combined if r.get("file_key")}
        check_matches[sp] = {str(r.get("match_key") or "") for r in combined if r.get("match_key")}

    # 硬断言零跨集泄漏
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        f_ov = check_files[a] & check_files[b]
        m_ov = check_matches[a] & check_matches[b]
        if f_ov or m_ov:
            raise AssertionError(f"Leakage detected between {a} and {b}: files={len(f_ov)}, matches={len(m_ov)}")

    summary = {
        "verified_ring_clock": len(verified_clock),
        "verified_clock_wait": sum(1 for r in verified_clock if r["field"] == "ring_clock_wait"),
        "verified_clock_close": sum(1 for r in verified_clock if r["field"] == "ring_clock_close"),
        "verified_compass_hard": len(verified_compass_hard),
        "verified_compass_easy_kept": len(verified_compass) - len(verified_compass_hard),
        "verified_compass_total": len(verified_compass),
        "inmatch_split_counts": {k: len(v) for k, v in inmatch_splits.items()},
        "merged_v22_split_domains": merged_counts,
        "rejection_stats": dict(rej_stats),
        "zero_leakage_assertions": "PASS",
    }
    (out_dir / "verify_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v2.2 ring_clock and compass_heading dataset")
    ap.add_argument("--stage", choices=("crop", "verify", "all"), default="all")
    ap.add_argument("--pool-dir", type=Path, default=Path("work/inmatch_images"))
    ap.add_argument("--out-dir", type=Path, default=Path("work/v22_inmatch"))
    ap.add_argument("--unified-splits-dir", type=Path, default=Path("work/v2_full_unified/splits"))
    ap.add_argument("--real-neg-dir", type=Path, default=None)
    ap.add_argument("--merged-out-dir", type=Path, default=Path("work/v22_unified"))
    ap.add_argument("--max-frames", type=int, default=5500)
    ap.add_argument("--max-easy-compass", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.stage in ("crop", "all"):
        stage_crop(args.pool_dir, args.out_dir, max_frames=args.max_frames, seed=args.seed)
    if args.stage in ("verify", "all"):
        stage_verify_and_split(
            args.out_dir,
            args.unified_splits_dir,
            args.merged_out_dir,
            real_neg_dir=args.real_neg_dir,
            batch_size=args.batch_size,
            max_easy_compass=args.max_easy_compass,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
