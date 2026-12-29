#!/usr/bin/env python3
"""Fuse two PaddleOCR runs and render per-class OCR label review sheets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FIELD_ORDER = (
    "remaining_squads",
    "players",
    "kills",
    "assists",
    "participation",
    "damage",
    "rp_delta",
)
VALID_RE = {
    "remaining_squads": re.compile(r"\d{1,2}"),
    "players": re.compile(r"\d{1,2}|\?"),
    "kills": re.compile(r"\d{1,2}"),
    "assists": re.compile(r"\d{1,2}"),
    "participation": re.compile(r"\d{1,2}"),
    "damage": re.compile(r"\d{1,4}"),
    "rp_delta": re.compile(r"[+-]\d{1,4}|0"),
}
GREEN = (46, 170, 72)
YELLOW = (0, 165, 255)
RED = (45, 45, 220)
RISK_COLOR = {0: GREEN, 1: YELLOW, 2: RED}
RISK_NAME = {0: "high", 1: "review", 2: "unresolved"}


@dataclass
class Candidate:
    id: str
    field: str
    crop: str
    label: str
    valid: bool
    risk: int
    needs_review: bool
    reason: list[str]
    v6_raw: str
    v6_score: float
    v6_clean: str
    v6_valid: bool
    v5_raw: str
    v5_score: float
    v5_clean: str
    v5_valid: bool
    chosen_from: str
    tight_v6_raw: str | None = None
    tight_v6_score: float | None = None
    tight_v6_clean: str | None = None
    tight_v5_raw: str | None = None
    tight_v5_score: float | None = None
    tight_v5_clean: str | None = None

    def to_dict(self) -> dict:
        result = {
            "id": self.id,
            "field": self.field,
            "crop": self.crop,
            "label": self.label,
            "valid": self.valid,
            "risk": self.risk,
            "risk_name": RISK_NAME[self.risk],
            "needs_review": self.needs_review,
            "reasons": self.reason,
            "chosen_from": self.chosen_from,
            "v6": {
                "model": "PP-OCRv6_medium_rec",
                "raw": self.v6_raw,
                "clean": self.v6_clean,
                "score": round(self.v6_score, 6),
                "valid": self.v6_valid,
            },
            "v5": {
                "model": "PP-OCRv5_server_rec",
                "raw": self.v5_raw,
                "clean": self.v5_clean,
                "score": round(self.v5_score, 6),
                "valid": self.v5_valid,
            },
        }
        if self.tight_v6_raw is not None:
            result["tight"] = {
                "v6": {
                    "raw": self.tight_v6_raw,
                    "clean": self.tight_v6_clean,
                    "score": round(self.tight_v6_score or 0.0, 6),
                },
                "v5": {
                    "raw": self.tight_v5_raw,
                    "clean": self.tight_v5_clean,
                    "score": round(self.tight_v5_score or 0.0, 6),
                },
            }
        return result


def normalize_raw(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).strip()
    for ch in ("−", "–", "—", "﹣", "－"):
        text = text.replace(ch, "-")
    for ch in ("＋", "﹢"):
        text = text.replace(ch, "+")
    return text


def clean_prediction(field: str, raw: str) -> str:
    s = normalize_raw(raw)
    if field == "players":
        if "?" in s:
            return "?"
        return "".join(re.findall(r"\d", s))

    if field == "rp_delta":
        sign = "-" if "-" in s else "+" if "+" in s else ""
        digits = "".join(re.findall(r"\d", s))
        if not digits and s.lower() in {"o", "d", "q"}:
            digits = "0"
        if sign:
            return sign + digits
        return digits

    digits = "".join(re.findall(r"\d", s))
    # A lone O/D/Q over a dark/red panel is almost always a zero in tiny HUD
    # glyphs; mark it as cleaned so it is still shown for review.
    if not digits and s.upper() in {"O", "D", "Q"}:
        digits = "0"
    return digits


def short_artifact_resolution(field: str, a: str, b: str) -> tuple[str | None, bool]:
    """Resolve the common digit + panel-edge artifacts in stats fields.

    Returns (chosen, unresolved). Only conservative trailing-7/edge patterns
    are resolved; ambiguous length differences remain unresolved for review.
    """
    if field not in {"kills", "participation"}:
        return None, False
    if a == b:
        return a, False
    shorter, longer = sorted((a, b), key=len)
    if len(shorter) == 1 and shorter.isdigit() and len(longer) > 1:
        if longer.startswith(shorter):
            suffix = longer[1:]
            if suffix and (suffix.endswith("7") or suffix in {"R", "r", "|", "/"}):
                return shorter, False
    return None, True


def fuse_one(record6: dict, record5: dict) -> Candidate:
    field = str(record6["field"])
    raw6 = str(record6.get("raw_text", ""))
    raw5 = str(record5.get("raw_text", ""))
    score6 = float(record6.get("score", 0.0))
    score5 = float(record5.get("score", 0.0))
    clean6 = clean_prediction(field, raw6)
    clean5 = clean_prediction(field, raw5)
    valid6 = bool(VALID_RE[field].fullmatch(clean6))
    valid5 = bool(VALID_RE[field].fullmatch(clean5))

    reasons: list[str] = []
    unresolved = False
    chosen_from = "both_agree"

    if valid6 and valid5 and clean6 == clean5:
        label = clean6
    elif valid6 and valid5:
        resolved, is_unresolved = short_artifact_resolution(field, clean6, clean5)
        if resolved is not None:
            label = resolved
            chosen_from = "artifact_shortened"
            reasons.append(f"model_disagree:{clean6}!={clean5}")
        elif field in {"remaining_squads", "players", "assists", "damage"}:
            label = clean6
            chosen_from = "v6"
            reasons.append("model_disagree")
        elif field == "rp_delta":
            label = clean6 if score6 >= score5 else clean5
            chosen_from = "v6" if score6 >= score5 else "v5"
            reasons.append("model_disagree")
        else:
            # For kills/participation, prefer the shorter candidate only for
            # the conservative artifact patterns above; otherwise flag both.
            label = clean6 if score6 >= score5 else clean5
            chosen_from = "v6" if score6 >= score5 else "v5"
            reasons.append("model_disagree_unresolved")
            unresolved = is_unresolved
    elif valid6:
        label = clean6
        chosen_from = "v6"
        reasons.append("v5_invalid")
    elif valid5:
        label = clean5
        chosen_from = "v5"
        reasons.append("v6_invalid")
    else:
        label = clean6 or clean5
        chosen_from = "none"
        reasons.append("both_invalid")
        unresolved = True

    # Handle an empty invalid prediction against a plausible artifact-bearing
    # one-digit candidate, e.g. v6="" and v5="17" for participation digit 1.
    if not label and field in {"kills", "participation"}:
        for cand in (clean6, clean5):
            if len(cand) == 2 and cand.isdigit() and cand.endswith("7"):
                label = cand[0]
                chosen_from = "artifact_shortened"
                reasons.append("empty_plus_trailing_artifact")
                break

    valid = bool(VALID_RE[field].fullmatch(label)) if label else False
    raw6n = normalize_raw(raw6)
    raw5n = normalize_raw(raw5)
    if raw6n != clean6 or raw5n != clean5:
        reasons.append("cleaned_from_raw")
    if score6 < 0.90 or score5 < 0.90:
        reasons.append("low_confidence")

    # Risk: 0 = clean agreement, 1 = review needed, 2 = unresolved/invalid.
    if not valid or unresolved:
        risk = 2
    elif (
        reasons
        or label != clean6
        or label != clean5
        or raw6n != clean6
        or raw5n != clean5
        or score6 < 0.90
        or score5 < 0.90
    ):
        risk = 1
    else:
        risk = 0

    if risk == 0:
        reasons = []
    return Candidate(
        id=str(record6["id"]),
        field=field,
        crop=str(record6["crop"]),
        label=label,
        valid=valid,
        risk=risk,
        needs_review=risk > 0,
        reason=reasons,
        v6_raw=raw6,
        v6_score=score6,
        v6_clean=clean6,
        v6_valid=valid6,
        v5_raw=raw5,
        v5_score=score5,
        v5_clean=clean5,
        v5_valid=valid5,
        chosen_from=chosen_from,
    )


def apply_tight_recheck(candidate: Candidate, tight: dict | None) -> Candidate:
    if tight is None:
        return candidate
    raw6 = str(tight.get("v6", {}).get("raw", ""))
    raw5 = str(tight.get("v5", {}).get("raw", ""))
    score6 = float(tight.get("v6", {}).get("score", 0.0))
    score5 = float(tight.get("v5", {}).get("score", 0.0))
    clean6 = clean_prediction(candidate.field, raw6)
    clean5 = clean_prediction(candidate.field, raw5)
    valid6 = bool(VALID_RE[candidate.field].fullmatch(clean6))
    valid5 = bool(VALID_RE[candidate.field].fullmatch(clean5))
    candidate.tight_v6_raw = raw6
    candidate.tight_v6_score = score6
    candidate.tight_v6_clean = clean6
    candidate.tight_v5_raw = raw5
    candidate.tight_v5_score = score5
    candidate.tight_v5_clean = clean5

    if valid6 and valid5 and clean6 == clean5:
        tight_label = clean6
        if tight_label != candidate.label:
            candidate.reason.append(f"tight_override:{candidate.label}->{tight_label}")
            candidate.label = tight_label
            candidate.chosen_from = "tight_both_agree"
            candidate.risk = max(candidate.risk, 1)
        elif candidate.risk == 2:
            candidate.risk = 1
            candidate.reason.append("tight_both_agree")
        elif candidate.risk == 1:
            candidate.reason.append("tight_both_agree")
    elif valid6 and valid5 and clean6 != clean5:
        candidate.reason.append(f"tight_disagree:{clean6}!={clean5}")
        candidate.risk = 2
    elif valid6 or valid5:
        candidate.reason.append("tight_one_valid")
        candidate.risk = max(candidate.risk, 1)
    else:
        candidate.reason.append("tight_invalid")
        candidate.risk = 2
    candidate.valid = bool(VALID_RE[candidate.field].fullmatch(candidate.label))
    candidate.needs_review = candidate.risk > 0
    return candidate


def resize_crop(crop: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    h, w = crop.shape[:2]
    scale = min(max_w / w, max_h / h)
    # Keep small glyphs crisp; nearest-neighbour is intentional for QA.
    scale = max(0.5, min(scale, 4.0))
    return cv2.resize(
        crop,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_NEAREST,
    )


def render_cell(candidate: Candidate, dataset_dir: Path, cell_w: int, cell_h: int) -> np.ndarray:
    cell = np.full((cell_h, cell_w, 3), 246, dtype=np.uint8)
    color = RISK_COLOR[candidate.risk]
    cv2.rectangle(cell, (0, 0), (cell_w - 1, cell_h - 1), color, 2)

    crop = cv2.imread(str(dataset_dir / candidate.crop), cv2.IMREAD_COLOR)
    if crop is None:
        crop = np.full((40, 80, 3), 80, dtype=np.uint8)
    crop_box_x, crop_box_y, crop_box_w, crop_box_h = 6, 10, 142, 78
    cv2.rectangle(
        cell,
        (crop_box_x, crop_box_y),
        (crop_box_x + crop_box_w, crop_box_y + crop_box_h),
        (220, 220, 220),
        1,
    )
    shown = resize_crop(crop, crop_box_w - 6, crop_box_h - 6)
    ox = crop_box_x + (crop_box_w - shown.shape[1]) // 2
    oy = crop_box_y + (crop_box_h - shown.shape[0]) // 2
    cell[oy : oy + shown.shape[0], ox : ox + shown.shape[1]] = shown

    label = candidate.label if candidate.label else "??"
    text_x = 158
    cv2.putText(
        cell,
        label,
        (text_x, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        cell,
        f"s6={candidate.v6_score:.2f} s5={candidate.v5_score:.2f}",
        (text_x, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )
    raw_line = f"v6={candidate.v6_raw!r} v5={candidate.v5_raw!r}"
    if len(raw_line) > 24:
        raw_line = raw_line[:23] + "…"
    cv2.putText(
        cell,
        raw_line,
        (text_x, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        (90, 90, 90),
        1,
        cv2.LINE_AA,
    )
    if candidate.tight_v6_raw is not None:
        tight_line = (
            f"tight v6={candidate.tight_v6_raw!r} "
            f"v5={candidate.tight_v5_raw!r}"
        )
        if len(tight_line) > 24:
            tight_line = tight_line[:23] + "…"
        cv2.putText(
            cell,
            tight_line,
            (text_x, 99),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        cell,
        candidate.id[-12:],
        (6, cell_h - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.30,
        (120, 120, 120),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        cell,
        RISK_NAME[candidate.risk],
        (cell_w - 72, cell_h - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        color,
        1,
        cv2.LINE_AA,
    )
    return cell


def build_grid(
    candidates: list[Candidate],
    dataset_dir: Path,
    cols: int,
    cell_w: int,
    cell_h: int,
    title: str,
) -> np.ndarray:
    gap = 3
    rows = max(1, math.ceil(len(candidates) / cols))
    header_h = 34
    canvas = np.full(
        (header_h + rows * (cell_h + gap) + gap, cols * (cell_w + gap) + gap, 3),
        255,
        dtype=np.uint8,
    )
    cv2.putText(
        canvas,
        title,
        (8, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    for i, candidate in enumerate(candidates):
        cell = render_cell(candidate, dataset_dir, cell_w, cell_h)
        x = gap + (i % cols) * (cell_w + gap)
        y = header_h + (i // cols) * (cell_h + gap)
        canvas[y : y + cell_h, x : x + cell_w] = cell
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("out/hud_ocr_crops/crop_manifest.jsonl"))
    parser.add_argument("--v6", type=Path, default=Path("out/hud_ocr_crops/paddle_raw.jsonl"))
    parser.add_argument("--v5", type=Path, default=Path("out/hud_ocr_crops/paddle_raw_v5_server.jsonl"))
    parser.add_argument("--tight", type=Path, default=Path("out/hud_ocr_crops/paddle_tight_recheck.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("out/hud_ocr_crops"))
    parser.add_argument("--cols-overview", type=int, default=6)
    parser.add_argument("--page-size", type=int, default=30)
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve()
    dataset_dir = manifest_path.parent
    out_dir = args.output_dir.expanduser().resolve()
    review_dir = out_dir / "review"
    pages_dir = review_dir / "pages"
    overview_dir = review_dir / "overview"
    pages_dir.mkdir(parents=True, exist_ok=True)
    overview_dir.mkdir(parents=True, exist_ok=True)

    manifest = [json.loads(x) for x in manifest_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    v6_rows = {
        (r["id"], r["field"]): r
        for r in (json.loads(x) for x in args.v6.read_text(encoding="utf-8").splitlines() if x.strip())
    }
    v5_rows = {
        (r["id"], r["field"]): r
        for r in (json.loads(x) for x in args.v5.read_text(encoding="utf-8").splitlines() if x.strip())
    }

    tight_rows = {}
    if args.tight.is_file():
        tight_rows = {
            (r["id"], r["field"]): r
            for r in (json.loads(x) for x in args.tight.read_text(encoding="utf-8").splitlines() if x.strip())
        }

    candidates: list[Candidate] = []
    missing = []
    for row in manifest:
        key = (row["id"], row["field"])
        if key not in v6_rows or key not in v5_rows:
            missing.append(key)
            continue
        candidate = fuse_one(v6_rows[key], v5_rows[key])
        candidate = apply_tight_recheck(candidate, tight_rows.get(key))
        candidates.append(candidate)
    if missing:
        raise RuntimeError(f"Missing OCR rows for {len(missing)} manifest entries")

    candidates_path = out_dir / "paddle_label_candidates.jsonl"
    with candidates_path.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            handle.write(json.dumps(candidate.to_dict(), ensure_ascii=False) + "\n")

    counts = Counter((c.field, c.risk) for c in candidates)
    summary = {
        "total": len(candidates),
        "models": ["PP-OCRv6_medium_rec", "PP-OCRv5_server_rec"],
        "tight_checked": sum(c.tight_v6_raw is not None for c in candidates),
        "tight_overridden": sum(
            any(r.startswith("tight_override:") for r in c.reason) for c in candidates
        ),
        "fields": {},
    }
    for field in FIELD_ORDER:
        group = [c for c in candidates if c.field == field]
        group_sorted = sorted(group, key=lambda c: (-c.risk, c.id))
        summary["fields"][field] = {
            "total": len(group),
            "high": sum(c.risk == 0 for c in group),
            "review": sum(c.risk == 1 for c in group),
            "unresolved": sum(c.risk == 2 for c in group),
        }
        # Put suspicious items first in both overview and pages.
        overview = build_grid(
            group_sorted,
            dataset_dir,
            cols=args.cols_overview,
            cell_w=300,
            cell_h=120,
            title=(
                f"{field} | total={len(group)} | "
                f"high={sum(c.risk == 0 for c in group)} "
                f"review={sum(c.risk == 1 for c in group)} "
                f"unresolved={sum(c.risk == 2 for c in group)} "
                "(green=clean, yellow=review, red=unresolved; suspicious first)"
            ),
        )
        cv2.imwrite(
            str(overview_dir / f"{field}.jpg"),
            overview,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        field_pages_dir = pages_dir / field
        field_pages_dir.mkdir(parents=True, exist_ok=True)
        for page_idx in range(0, len(group_sorted), args.page_size):
            page = group_sorted[page_idx : page_idx + args.page_size]
            page_number = page_idx // args.page_size + 1
            page_grid = build_grid(
                page,
                dataset_dir,
                cols=5,
                cell_w=300,
                cell_h=120,
                title=(
                    f"{field} page {page_number} | items {page_idx + 1}-"
                    f"{page_idx + len(page)} of {len(group)} | suspicious first"
                ),
            )
            cv2.imwrite(
                str(field_pages_dir / f"page_{page_number:03d}.jpg"),
                page_grid,
                [cv2.IMWRITE_JPEG_QUALITY, 93],
            )

    flagged_path = review_dir / "flagged_items.csv"
    field_rank = {name: i for i, name in enumerate(FIELD_ORDER)}
    flagged = sorted(
        (c for c in candidates if c.needs_review),
        key=lambda c: (field_rank.get(c.field, 99), -c.risk, c.id),
    )
    with flagged_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "field",
                "id",
                "candidate_label",
                "risk",
                "reasons",
                "v6_raw",
                "v6_score",
                "v5_raw",
                "v5_score",
                "tight_v6",
                "tight_v5",
                "crop",
                "final_label",
            ]
        )
        for c in flagged:
            writer.writerow(
                [
                    c.field,
                    c.id,
                    c.label,
                    RISK_NAME[c.risk],
                    ";".join(c.reason),
                    c.v6_raw,
                    f"{c.v6_score:.4f}",
                    c.v5_raw,
                    f"{c.v5_score:.4f}",
                    c.tight_v6_raw if c.tight_v6_raw is not None else "",
                    c.tight_v5_raw if c.tight_v5_raw is not None else "",
                    c.crop,
                    "",
                ]
            )

    summary["candidates"] = str(candidates_path)
    summary["flagged_csv"] = str(flagged_path)
    (review_dir / "review_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (review_dir / "README.txt").write_text(
        "OCR candidate review sheets\n"
        "===========================\n\n"
        "Order: risk first (red -> yellow -> green), then id.\n"
        "Cell border:\n"
        "  green  = both strong models agree, valid, high confidence\n"
        "  yellow = valid but cleaned/low-confidence/model disagreement\n"
        "  red    = invalid or unresolved disagreement\n\n"
        "Each cell shows: crop, fused candidate label, v6/v5 scores, raw v6/v5 output, id.\n"
        "Tight lines show a second OCR pass on the left-tight numeric crop for suspicious kills/participation items.\n"
        "Per-field full sheets: overview/<field>.jpg\n"
        "Easier pages: pages/<field>/page_NNN.jpg\n"
        "Candidate JSONL: ../paddle_label_candidates.jsonl\n"
        "Flagged items to edit directly: flagged_items.csv (fill final_label)\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
