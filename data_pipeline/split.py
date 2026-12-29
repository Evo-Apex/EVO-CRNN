#!/usr/bin/env python3
"""Create grouped, field-balanced train/val/test OCR label splits."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

CHARSET = "+-0123456789?"


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def split_loss(
    assignments: dict[str, str],
    groups: dict[str, list[dict]],
    field_totals: Counter,
    char_totals: Counter,
) -> float:
    field_counts = {"train": Counter(), "val": Counter(), "test": Counter()}
    char_counts = {"train": Counter(), "val": Counter(), "test": Counter()}
    image_counts = Counter()
    for match_key, split in assignments.items():
        image_counts[split] += 1
        for row in groups[match_key]:
            field_counts[split][row["field"]] += 1
            char_counts[split].update(row["text"])

    total_images = len(groups)
    total_labels = sum(field_totals.values())
    image_targets = {
        "train": 0.8 * total_images,
        "val": 0.1 * total_images,
        "test": 0.1 * total_images,
    }
    loss = 0.0
    for split in ("train", "val", "test"):
        size_target = image_targets[split]
        loss += 15.0 * ((image_counts[split] - size_target) / max(size_target, 1.0)) ** 2
    for split, ratio in (("val", 0.1), ("test", 0.1)):
        for field, total in field_totals.items():
            target = max(ratio * total, 1.0)
            loss += ((field_counts[split][field] - target) ** 2) / target
            if field_counts[split][field] == 0:
                loss += 1000.0
        for ch in CHARSET:
            target = max(ratio * char_totals[ch], 1.0)
            loss += 0.15 * ((char_counts[split][ch] - target) ** 2) / target
            if char_counts[split][ch] == 0:
                loss += 500.0
        label_total = sum(field_counts[split].values())
        target_labels = 0.1 * total_labels
        loss += ((label_total - target_labels) / max(target_labels, 1.0)) ** 2
    return loss


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path("out/hud_ocr_crops/ocr_labels.jsonl"))
    parser.add_argument("--source-root", type=Path, default=None, help="evo-pool root; defaults to $EVO_POOL or ./evo-pool")
    parser.add_argument("--source-labels", type=Path, default=None, help="Explicit labels.jsonl path")
    parser.add_argument("--output-dir", type=Path, default=Path("out/hud_ocr_crops/splits"))
    parser.add_argument("--seed-search", type=int, default=5000)
    args = parser.parse_args()

    rows = read_jsonl(args.labels)
    if args.source_labels is None:
        source_root = (
            args.source_root.expanduser().resolve()
            if args.source_root is not None
            else Path(os.environ.get("EVO_POOL", "evo-pool")).expanduser().resolve()
        )
        source_labels = source_root / "labels.jsonl"
    else:
        source_labels = args.source_labels.expanduser().resolve()
    source_rows = {str(r["id"]): r for r in read_jsonl(source_labels)}
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        source = source_rows.get(row["id"])
        if source is None:
            raise KeyError(f"Source label not found for id={row['id']}")
        match_key = str(source.get("match_key") or row["id"])
        row = dict(row)
        row["match_key"] = match_key
        groups[match_key].append(row)

    group_keys = sorted(groups)
    field_totals = Counter(row["field"] for row in rows)
    char_totals = Counter(ch for row in rows for ch in row["text"])
    total_images = len(group_keys)
    n_val = round(0.1 * total_images)
    n_test = round(0.1 * total_images)

    best_seed = 0
    best_loss = float("inf")
    best_assignments: dict[str, str] = {}
    for seed in range(args.seed_search):
        shuffled = group_keys[:]
        random.Random(seed).shuffle(shuffled)
        assignments = {}
        for i, key in enumerate(shuffled):
            if i < n_val:
                assignments[key] = "val"
            elif i < n_val + n_test:
                assignments[key] = "test"
            else:
                assignments[key] = "train"
        loss = split_loss(assignments, groups, field_totals, char_totals)
        if loss < best_loss:
            best_loss = loss
            best_seed = seed
            best_assignments = assignments

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    split_rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    split_images: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for key, split in best_assignments.items():
        for row in groups[key]:
            row = dict(row)
            row["split"] = split
            split_rows[split].append(row)
            split_images[split].add(row["id"])

    for split, split_list in split_rows.items():
        split_list.sort(key=lambda r: (r["id"], r["field"]))
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in split_list:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def stats(split_list: list[dict]) -> dict:
        return {
            "labels": len(split_list),
            "images": len({r["id"] for r in split_list}),
            "fields": dict(sorted(Counter(r["field"] for r in split_list).items())),
            "chars": dict(sorted(Counter(ch for r in split_list for ch in r["text"]).items())),
        }

    overlaps = {
        "train_val_ids": len(split_images["train"] & split_images["val"]),
        "train_test_ids": len(split_images["train"] & split_images["test"]),
        "val_test_ids": len(split_images["val"] & split_images["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Split leakage detected: {overlaps}")

    summary = {
        "seed": best_seed,
        "search_candidates": args.seed_search,
        "loss": best_loss,
        "total_images": total_images,
        "total_labels": len(rows),
        "charset": CHARSET,
        "splits": {split: stats(split_rows[split]) for split in ("train", "val", "test")},
        "overlaps": overlaps,
    }
    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
