#!/usr/bin/env python3
"""V2 multi-screen dataset builder: crops Summary (17 numeric fields) and XP
(12 split numeric fields), cross-verifies labels via GPU PaddleOCR + match
answers / XP arithmetic checks, and merges with HUD v1 into zero-leakage splits.

Run Stage 1 (crop) with standard Python (.venv) and Stage 2 (OCR verify) with
.venv-paddle, or run Stage 1+2 directly inside .venv-paddle (which has cv2,
numpy, sqlite3, and paddleocr).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from preprocess.screen_cropper import (
    crop_summary_numeric,
    crop_xp_numeric,
    parse_aspect,
)

# Rare aspects get 100% priority during stratified selection
RARE_ASPECTS = {"4:3-bars", "21:9", "16:11", "5:4", "29:20", "9:8", "13:8", "5:3"}
MAIN_ASPECTS = {"16:9", "16:10", "4:3-stretch"}


def read_bgr(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def write_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", bgr)[1].tofile(path)


def expected_summary_labels(ans: dict) -> dict[str, str]:
    """Extract sanitized pure-numeric expected strings from confirmed summary meta.answers."""
    out: dict[str, str] = {}
    if not isinstance(ans, dict):
        return out
    is_wildcard = str(ans.get("mode") or "").lower() == "wildcard"

    def _int_str(val, lo: int, hi: int) -> str | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            iv = int(val)
        except (TypeError, ValueError):
            return None
        return str(iv) if lo <= iv <= hi else None

    def _dur_str(val) -> str | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            sec = int(val)
        except (TypeError, ValueError):
            return None
        if not (0 <= sec < 3600):
            return None
        return f"{sec // 60}:{sec % 60:02d}"

    def _kda_str(k, a, d) -> str | None:
        ks, as_, ds = _int_str(k, 0, 99), _int_str(a, 0, 99), _int_str(d, 0, 99)
        if ks is None or as_ is None or ds is None:
            return None
        return f"{ks}/{as_}/{ds}"

    if (v := _int_str(ans.get("placement"), 1, 20)) is not None:
        out["summary_placement"] = v
    if (v := _int_str(ans.get("squad_kills"), 0, 99)) is not None:
        out["summary_squad_kills"] = v
    if (v := _kda_str(ans.get("kills"), ans.get("assists"), ans.get("knockdowns"))) is not None:
        out["summary_kda"] = v
    if (v := _int_str(ans.get("damage"), 0, 99999)) is not None:
        out["summary_damage"] = v
    if (v := _dur_str(ans.get("survival_time"))) is not None:
        out["summary_survival_time"] = v
    if not is_wildcard:
        if (v := _int_str(ans.get("revives"), 0, 99)) is not None:
            out["summary_revives"] = v
        if (v := _int_str(ans.get("respawns"), 0, 99)) is not None:
            out["summary_respawns"] = v

    for tm in ans.get("teammates") or ():
        if not isinstance(tm, dict):
            continue
        slot = tm.get("slot")
        if slot not in ("left", "right"):
            continue
        if (v := _kda_str(tm.get("kills"), tm.get("assists"), tm.get("knockdowns"))) is not None:
            out[f"summary_{slot}_kda"] = v
        if (v := _int_str(tm.get("damage"), 0, 99999)) is not None:
            out[f"summary_{slot}_damage"] = v
        if (v := _dur_str(tm.get("survival_time"))) is not None:
            out[f"summary_{slot}_survival_time"] = v
        if not is_wildcard:
            if (v := _int_str(tm.get("revives"), 0, 99)) is not None:
                out[f"summary_{slot}_revives"] = v
            if (v := _int_str(tm.get("respawns"), 0, 99)) is not None:
                out[f"summary_{slot}_respawns"] = v
    return out


def clean_summary_ocr(field: str, raw: str) -> str | None:
    """Clean PaddleOCR raw text into canonical V2 15-char target for a summary field."""
    if not raw:
        return None
    s = (
        raw.strip()
        .replace("：", ":")
        .replace("，", ",")
        .replace("O", "0")
        .replace("o", "0")
        .replace("l", "1")
        .replace("I", "1")
        .replace(" ", "")
    )
    if field.endswith("_kda"):
        m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{1,2})", s)
        return f"{int(m[1])}/{int(m[2])}/{int(m[3])}" if m else None
    if field.endswith("_survival_time"):
        m = re.search(r"(\d{1,2}):(\d{2})", s)
        if not m or int(m[2]) >= 60:
            return None
        return f"{int(m[1])}:{m[2]}"
    if field.endswith("_damage"):
        s_clean = s.replace(",", "")
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s_clean):
            s_clean = s_clean.replace(".", "")
        m = re.fullmatch(r"\d{1,5}", s_clean)
        return str(int(m[0])) if m else None
    if field == "summary_placement":
        # Strip '第' or '#' prefix (plus optional left-edge label character)
        m = re.search(r"(?:第|#)?(\d{1,2})$", s)
        if not m:
            return None
        iv = int(m[1])
        return str(iv) if 1 <= iv <= 20 else None
    if field == "summary_squad_kills":
        # Allow optional 1-2 char label fringe (e.g. '杀1') on left of 1-digit squad kills
        m = re.fullmatch(r"(?:[^\d]{0,3})(\d{1,2})", s)
        return str(int(m[1])) if m else None
    # revives, respawns
    m = re.fullmatch(r"\d{1,2}", s)
    return str(int(m[0])) if m else None


def clean_xp_ocr(field: str, raw: str) -> str | None:
    """Clean PaddleOCR raw text into canonical V2 15-char target for a split XP field."""
    if not raw:
        return None
    s = (
        raw.strip()
        .replace("−", "-")
        .replace("—", "-")
        .replace("O", "0")
        .replace("o", "0")
        .replace(" ", "")
    )
    if field == "xp_rp_shown":
        m = re.fullmatch(r"([+-]?\d{1,4})", s)
        if not m:
            return None
        val = m[1]
        if val in ("0", "+0", "-0"):
            return "0"
        return val
    if field in ("xp_combat_total", "xp_bonus_total", "xp_placement_total", "xp_entry_fee"):
        m = re.fullmatch(r"([+-]?\d{1,4})(?:RP|排位[点點]数?)?", s, re.IGNORECASE)
        if not m:
            return None
        iv = int(m[1])
        if field == "xp_entry_fee" and iv > 0:
            return None
        if abs(iv) > 2000:
            return None
        return str(iv)
    if field == "xp_progress":
        m = re.fullmatch(r"(\d{1,5})(?:RP|排位[点點]数?)?", s, re.IGNORECASE)
        return str(int(m[1])) if m else None
    if field in ("xp_kills_count", "xp_assists_count"):
        m = re.fullmatch(r"\d{1,2}", s)
        return str(int(m[0])) if m else None
    if field == "xp_placement_rank":
        m = re.fullmatch(r"(?:第|#)?(\d{1,2})", s)
        if not m:
            return None
        iv = int(m[1])
        return str(iv) if 1 <= iv <= 20 else None
    if field in ("xp_kills_pts", "xp_assists_pts", "xp_placement_pts"):
        m = re.fullmatch(r"(\d{1,4})(?:RP|排位[点點]数?)?", s, re.IGNORECASE)
        if not m:
            return None
        iv = int(m[1])
        return str(iv) if 0 <= iv <= 2000 else None
    return None


def _is_interesting_summary(ans: dict) -> bool:
    if not ans:
        return False
    if ans.get("edited"):
        return True
    try:
        if int(ans.get("damage") or 0) >= 1500:
            return True
        if int(ans.get("kills") or 0) >= 6 or int(ans.get("assists") or 0) >= 6:
            return True
        if int(ans.get("squad_kills") or 0) >= 12:
            return True
        if int(ans.get("revives") or 0) >= 2 or int(ans.get("respawns") or 0) >= 1:
            return True
        if int(ans.get("survival_time") or 0) >= 1200:
            return True
        for tm in ans.get("teammates") or ():
            if int(tm.get("kills") or 0) >= 10 or int(tm.get("damage") or 0) >= 2500:
                return True
    except (TypeError, ValueError):
        pass
    return False


def stage_crop(
    pool_root: Path,
    out_dir: Path,
    max_summary: int,
    seed: int,
) -> dict:
    """Crop all available XP images and stratified multi-aspect Summary images on disk."""
    db_path = pool_root / "index.sqlite"
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    summary_candidates: list[dict] = []
    xp_candidates: list[dict] = []
    by_sha: dict[str, dict] = {}
    sha_match_keys: dict[str, set[str]] = {}

    for item_id, sha, row_s, fp in conn.execute(
        "SELECT id, sha256, row, file FROM items WHERE kind='image'"
    ):
        if not fp:
            continue
        full_p = pool_root / fp
        if not full_p.is_file():
            continue
        d = json.loads(row_s) if row_s else {}
        ev = d.get("event")
        if ev not in ("summary", "xp"):
            continue
        file_key = str(sha or fp or item_id)
        asp = str(d.get("aspect") or "unknown")
        if parse_aspect(asp) is None:
            continue  # skip 'unknown'/'other' to prevent misaligned crops
        mk = str(d.get("match_key") or "")
        if mk:
            sha_match_keys.setdefault(file_key, set()).add(mk)
        meta = d.get("meta") or {}
        ans = meta.get("answers") or {}
        confirmed = bool(ans.get("confirmed")) if ans else False
        prev = by_sha.get(file_key)
        if prev is not None and (prev["confirmed"] or not confirmed):
            continue
        by_sha[file_key] = {
            "id": str(item_id),
            "sha256": file_key,
            "file": fp,
            "event": ev,
            "aspect": asp,
            "lang": str(d.get("lang") or "unknown"),
            "match_key": mk,
            "confirmed": confirmed,
            "answers": ans,
        }

    for file_key, rec in by_sha.items():
        all_mks = sorted(sha_match_keys.get(file_key, ()))
        if all_mks:
            rec["match_keys"] = all_mks
            if not rec["match_key"]:
                rec["match_key"] = all_mks[0]
        if rec["event"] == "xp":
            xp_candidates.append(rec)
        else:
            summary_candidates.append(rec)
    conn.close()

    # Stratified selection of summary images: 100% rare aspects guaranteed first
    rng = random.Random(seed)
    if max_summary > 0 and len(summary_candidates) > max_summary:
        rare_keep: list[dict] = []
        priority: list[dict] = []
        pool_by_aspect: dict[str, list[dict]] = defaultdict(list)
        for rec in summary_candidates:
            if rec["aspect"] in RARE_ASPECTS:
                rare_keep.append(rec)
            elif (rec["lang"] in ("en", "zh-TW") and len(priority) < max_summary // 3) or (
                _is_interesting_summary(rec["answers"]) and rec["confirmed"]
            ):
                priority.append(rec)
            else:
                pool_by_aspect[rec["aspect"]].append(rec)
        rng.shuffle(priority)
        selected = list(rare_keep)
        cap_prio = max(0, int(max_summary * 0.65) - len(selected))
        selected.extend(priority[:cap_prio])
        selected_ids = {r["id"] for r in selected}
        rem = max_summary - len(selected)
        # Round-robin balance across main aspects (16:9, 16:10, 4:3-stretch)
        buckets = []
        for asp, items in sorted(pool_by_aspect.items()):
            items_filt = [r for r in items if r["id"] not in selected_ids]
            rng.shuffle(items_filt)
            if items_filt:
                buckets.append(items_filt)
        idx = 0
        while rem > 0 and buckets:
            b = buckets[idx % len(buckets)]
            if b:
                selected.append(b.pop())
                rem -= 1
                idx += 1
            else:
                buckets.pop(idx % len(buckets))
        summary_selected = selected
    else:
        summary_selected = summary_candidates

    crops_dir = out_dir / "crops"
    raw_manifest_path = out_dir / "raw_crops.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_records: list[dict] = []
    aspect_counts = {"summary": Counter(), "xp": Counter()}

    for rec in summary_selected:
        img = read_bgr(pool_root / rec["file"])
        if img is None:
            continue
        crops = crop_summary_numeric(img, aspect=rec["aspect"], bars="auto", include_teammates=True)
        exp_map = expected_summary_labels(rec["answers"]) if rec["confirmed"] else {}
        aspect_counts["summary"][rec["aspect"]] += 1
        for field, bgr in crops.items():
            # Skip ultra-flat/black crops (missing teammate slot)
            if float(bgr.std()) < 4.0:
                continue
            rel = f"crops/{field}/{rec['id']}.png"
            write_png(out_dir / rel, bgr)
            raw_records.append(
                {
                    "id": rec["id"],
                    "sha256": rec["sha256"],
                    "match_key": rec["match_key"],
                    "event": "summary",
                    "aspect": rec["aspect"],
                    "lang": rec["lang"],
                    "field": field,
                    "crop": rel,
                    "expected": exp_map.get(field),
                    "confirmed": rec["confirmed"],
                }
            )

    for rec in xp_candidates:
        img = read_bgr(pool_root / rec["file"])
        if img is None:
            continue
        crops = crop_xp_numeric(img, aspect=rec["aspect"], bars="auto")
        ans = rec["answers"] if rec["confirmed"] else {}
        xp_exp: dict[str, str] = {}
        if ans:
            if ans.get("rp_delta") is not None and not isinstance(ans.get("rp_delta"), bool):
                try:
                    rv = int(ans["rp_delta"])
                    xp_exp["xp_rp_shown"] = f"+{rv}" if rv > 0 else str(rv)
                except (TypeError, ValueError):
                    pass
            if ans.get("placement") is not None:
                try:
                    pv = int(ans["placement"])
                    if 1 <= pv <= 20:
                        xp_exp["xp_placement_rank"] = str(pv)
                except (TypeError, ValueError):
                    pass
            if ans.get("rank_progress") is not None:
                try:
                    pg = int(ans["rank_progress"])
                    if 0 <= pg <= 99999:
                        xp_exp["xp_progress"] = str(pg)
                except (TypeError, ValueError):
                    pass
        aspect_counts["xp"][rec["aspect"]] += 1
        for field, bgr in crops.items():
            if float(bgr.std()) < 5.0:
                continue
            rel = f"crops/{field}/{rec['id']}.png"
            write_png(out_dir / rel, bgr)
            raw_records.append(
                {
                    "id": rec["id"],
                    "sha256": rec["sha256"],
                    "match_key": rec["match_key"],
                    "event": "xp",
                    "aspect": rec["aspect"],
                    "lang": rec["lang"],
                    "field": field,
                    "crop": rel,
                    "expected": xp_exp.get(field),
                    "confirmed": rec["confirmed"],
                }
            )

    with raw_manifest_path.open("w", encoding="utf-8") as handle:
        for row in raw_records:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "summary_images_cropped": sum(aspect_counts["summary"].values()),
        "xp_images_cropped": sum(aspect_counts["xp"].values()),
        "raw_crops_total": len(raw_records),
        "summary_aspects": dict(aspect_counts["summary"].most_common()),
        "xp_aspects": dict(aspect_counts["xp"].most_common()),
        "raw_manifest": str(raw_manifest_path),
    }
    (out_dir / "crop_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def _run_paddle_rec(model_name: str, crop_paths: list[Path], batch_size: int = 32) -> list[tuple[str, float]]:
    from paddleocr import TextRecognition

    model = TextRecognition(model_name=model_name, device="gpu")
    results: list[tuple[str, float]] = []
    for i in range(0, len(crop_paths), batch_size):
        chunk = [str(p) for p in crop_paths[i : i + batch_size]]
        preds = model.predict(input=chunk, batch_size=len(chunk))
        for res in preds:
            txt = str(res.get("rec_text", "") if isinstance(res, dict) else getattr(res, "rec_text", ""))
            score = float(res.get("rec_score", 0.0) if isinstance(res, dict) else getattr(res, "rec_score", 0.0))
            results.append((txt, score))
        if (i // batch_size) % 40 == 0:
            print(f"  [{model_name}] {min(i + batch_size, len(crop_paths))}/{len(crop_paths)}", flush=True)
    return results


def stage_verify(out_dir: Path, batch_size: int = 32) -> dict:
    """Dual-verify cropped Summary & XP labels using GPU PaddleOCR + answers/arithmetic."""
    raw_path = out_dir / "raw_crops.jsonl"
    rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    all_paths = [out_dir / r["crop"] for r in rows]
    print(f"Running PP-OCRv6_medium_rec on {len(rows)} crops...", flush=True)
    v6_out = _run_paddle_rec("PP-OCRv6_medium_rec", all_paths, batch_size=batch_size)

    # Run second model (PP-OCRv5_server_rec) on ALL XP crops + summary crops without expected answers
    need_v5_idx = [
        i
        for i, r in enumerate(rows)
        if r["event"] == "xp" or not r.get("expected")
    ]
    v5_map: dict[int, tuple[str, float]] = {}
    if need_v5_idx:
        print(f"Running PP-OCRv5_server_rec cross-check on {len(need_v5_idx)} crops...", flush=True)
        v5_preds = _run_paddle_rec(
            "PP-OCRv5_server_rec", [all_paths[i] for i in need_v5_idx], batch_size=batch_size
        )
        for idx, pred in zip(need_v5_idx, v5_preds):
            v5_map[idx] = pred

    verified: list[dict] = []
    rejected_counts = Counter()

    # First group XP predictions by image id so we can apply exact screen-level math check!
    xp_by_img: dict[str, list[tuple[int, dict, str | None, float, str | None, float]]] = defaultdict(list)

    for i, row in enumerate(rows):
        raw_v6, sc_v6 = v6_out[i]
        if row["event"] == "summary":
            c_v6 = clean_summary_ocr(row["field"], raw_v6)
            exp = row.get("expected")
            if exp is not None:
                # Dual agreement: confirmed meta.answers == GPU PP-OCRv6_medium_rec
                if c_v6 == exp and sc_v6 >= 0.70:
                    verified.append({**row, "text": exp, "ocr_v6": raw_v6, "score_v6": round(sc_v6, 4), "verify": "answers+v6"})
                else:
                    rejected_counts["summary_mismatch_or_low"] += 1
            else:
                raw_v5, sc_v5 = v5_map[i]
                c_v5 = clean_summary_ocr(row["field"], raw_v5)
                if c_v6 is not None and c_v6 == c_v5 and min(sc_v6, sc_v5) >= 0.85:
                    verified.append({**row, "text": c_v6, "ocr_v6": raw_v6, "ocr_v5": raw_v5, "verify": "v6+v5"})
                else:
                    rejected_counts["summary_noans_disagree"] += 1
        else:
            raw_v5, sc_v5 = v5_map[i]
            c_v6 = clean_xp_ocr(row["field"], raw_v6)
            c_v5 = clean_xp_ocr(row["field"], raw_v5)
            xp_by_img[row["id"]].append((i, row, c_v6, sc_v6, c_v5, sc_v5))

    xp_math_ok_imgs = 0
    xp_math_fail_imgs = 0
    for img_id, items in xp_by_img.items():
        # Collect high-confidence v6 parses per field and dual-model agreements.
        # Note: v5_server often reports low score (0.25-0.75) on stretched 'RP' suffix
        # and drops huge stretched rp_shown digits, whereas v6_medium scores 0.92-1.00.
        v6_map: dict[str, tuple[dict, str, float]] = {}
        accepted: dict[str, tuple[dict, str, float, str]] = {}
        for _, row, c_v6, sc_v6, c_v5, sc_v5 in items:
            field = row["field"]
            if c_v6 is not None and sc_v6 >= 0.85:
                v6_map[field] = (row, c_v6, sc_v6)
            # Rule 1: Dual model exact value agreement (v6 high conf, v5 agrees)
            if c_v6 is not None and c_v6 == c_v5 and sc_v6 >= 0.85 and sc_v5 >= 0.25:
                accepted[field] = (row, c_v6, sc_v6, "v6+v5")
            # Rule 2: Confirmed match answer agrees with high-confidence v6
            elif c_v6 is not None and row.get("expected") is not None and c_v6 == row["expected"] and sc_v6 >= 0.85:
                accepted[field] = (row, c_v6, sc_v6, "answers+v6")

        # Rule 3: Exact screen-level arithmetic proofs on v6 (recovers rp_shown when v5 misses it!)
        rp_keys = ("xp_rp_shown", "xp_combat_total", "xp_bonus_total", "xp_placement_total")
        if all(k in v6_map and v6_map[k][2] >= 0.90 for k in rp_keys):
            rp_shown = int(v6_map["xp_rp_shown"][1])
            rp_sum = (
                int(v6_map["xp_combat_total"][1])
                + int(v6_map["xp_bonus_total"][1])
                + int(v6_map["xp_placement_total"][1])
            )
            if rp_shown == rp_sum:
                for k in rp_keys:
                    if k not in accepted:
                        row_k, txt_k, sc_k = v6_map[k]
                        accepted[k] = (row_k, txt_k, sc_k, "v6+rp_math")

        pl_keys = ("xp_placement_total", "xp_placement_pts", "xp_entry_fee")
        if all(k in v6_map and v6_map[k][2] >= 0.90 for k in pl_keys):
            if int(v6_map["xp_placement_pts"][1]) + int(v6_map["xp_entry_fee"][1]) == int(v6_map["xp_placement_total"][1]):
                for k in pl_keys:
                    if k not in accepted:
                        row_k, txt_k, sc_k = v6_map[k]
                        accepted[k] = (row_k, txt_k, sc_k, "v6+pl_math")
            else:
                # Contradictory math -> drop placement breakdown from accepted
                for k in ("xp_placement_pts", "xp_entry_fee"):
                    if k in accepted and accepted[k][3] != "answers+v6":
                        accepted.pop(k, None)

        # Require >= 3 independently verified numeric fields to reject blank/transition frames
        if len(accepted) < 3:
            xp_math_fail_imgs += 1
            rejected_counts["xp_transition_or_sparse"] += len(items)
            continue

        xp_math_ok_imgs += 1
        for field, (row, text, sc, how) in accepted.items():
            verified.append({**row, "text": text, "score": round(sc, 4), "verify": how})

    verified_path = out_dir / "verified_labels.jsonl"
    with verified_path.open("w", encoding="utf-8") as handle:
        for row in verified:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_event = Counter(r["event"] for r in verified)
    by_field = Counter(r["field"] for r in verified)
    summary = {
        "raw_total": len(rows),
        "verified_total": len(verified),
        "verified_by_event": dict(by_event),
        "xp_math_ok_images": xp_math_ok_imgs,
        "xp_math_rejected_images": xp_math_fail_imgs,
        "rejected": dict(rejected_counts),
        "verified_by_field": dict(sorted(by_field.items())),
        "verified_manifest": str(verified_path),
    }
    (out_dir / "verify_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build dual-verified V2 Summary + XP crop dataset")
    parser.add_argument("--stage", choices=("crop", "verify", "all"), default="all")
    parser.add_argument("--pool-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-summary", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pool_root = args.pool_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if args.stage in ("crop", "all"):
        stage_crop(pool_root, out_dir, max_summary=args.max_summary, seed=args.seed)
    if args.stage in ("verify", "all"):
        stage_verify(out_dir, batch_size=args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
