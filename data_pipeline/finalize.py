#!/usr/bin/env python3
"""Apply human corrections and write verified OCR training labels."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

VALID_RE = {
    "remaining_squads": re.compile(r"\d{1,2}"),
    "players": re.compile(r"\d{1,2}|\?"),
    "kills": re.compile(r"\d{1,2}"),
    "assists": re.compile(r"\d{1,2}"),
    "participation": re.compile(r"\d{1,2}"),
    "damage": re.compile(r"\d{1,5}"),
    "rp_delta": re.compile(r"[+-]\d{1,4}|0"),
}


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--crop-manifest",
        type=Path,
        default=Path("out/hud_ocr_crops/crop_manifest.jsonl"),
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("out/hud_ocr_crops/paddle_label_candidates.jsonl"),
    )
    parser.add_argument(
        "--corrections",
        type=Path,
        default=Path("preprocess/assets/manual_label_corrections.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/hud_ocr_crops/ocr_labels.jsonl"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("out/hud_ocr_crops/ocr_labels_summary.json"),
    )
    args = parser.parse_args()

    crops = read_jsonl(args.crop_manifest)
    candidates = read_jsonl(args.candidates)
    candidate_map = {}
    for candidate in candidates:
        key = (candidate["id"], candidate["field"])
        if key in candidate_map:
            raise ValueError(f"Duplicate candidate key: {key}")
        candidate_map[key] = candidate

    corrections_raw = json.loads(args.corrections.read_text(encoding="utf-8"))
    corrections = {}
    for item in corrections_raw.get("corrections", []):
        key = (str(item["id"]), str(item["field"]))
        if key in corrections:
            raise ValueError(f"Duplicate correction key: {key}")
        corrections[key] = item

    missing_candidates = []
    invalid = []
    corrected_count = 0
    field_counts = Counter()
    char_counts = Counter()
    used_corrections: set[tuple[str, str]] = set()
    labels = []

    for crop in crops:
        key = (crop["id"], crop["field"])
        candidate = candidate_map.get(key)
        if candidate is None:
            missing_candidates.append(key)
            continue
        candidate_label = str(candidate.get("label", ""))
        if key in corrections:
            text = str(corrections[key]["text"])
            used_corrections.add(key)
            annotation_source = "manual_correction"
            corrected_count += 1
        else:
            text = candidate_label
            annotation_source = "paddle_reviewed"
        if not VALID_RE[crop["field"]].fullmatch(text):
            invalid.append({"id": crop["id"], "field": crop["field"], "text": text})
            continue
        field_counts[crop["field"]] += 1
        char_counts.update(text)
        labels.append(
            {
                "id": crop["id"],
                "field": crop["field"],
                "crop": crop["crop"],
                "text": text,
                "verified": True,
                "annotation_source": annotation_source,
                "paddle_candidate": candidate_label,
                "width": crop.get("width"),
                "height": crop.get("height"),
                "bbox": crop.get("bbox"),
                "source": crop.get("source"),
                "source_file": crop.get("source_file"),
            }
        )

    missing_corrections = sorted(set(corrections) - used_corrections)
    if missing_candidates:
        raise RuntimeError(f"Missing candidates for {len(missing_candidates)} crops: {missing_candidates[:5]}")
    if missing_corrections:
        raise RuntimeError(f"Corrections not matched to crops: {missing_corrections}")
    if invalid:
        raise RuntimeError(f"Invalid final labels: {invalid[:10]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for label in labels:
            handle.write(json.dumps(label, ensure_ascii=False) + "\n")

    summary = {
        "total": len(labels),
        "verified": True,
        "corrected": corrected_count,
        "fields": dict(sorted(field_counts.items())),
        "char_counts": dict(sorted(char_counts.items())),
        "charset": "".join(sorted(char_counts)),
        "output": str(args.output.resolve()),
    }
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
