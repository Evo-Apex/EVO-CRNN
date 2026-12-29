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


def deduplicate_and_group_rows(
    rows: list[dict], source_rows: dict[str, dict]
) -> tuple[list[dict], dict[str, list[dict]], dict[str, set[str]], int]:
    """Deduplicate by physical source file while preserving transitive match_key links.

    If duplicate uploads of the same physical image carry an empty match_key on one ID
    and a non-empty match_key on another (or bridge multiple match_keys), all linked
    files and matches are unioned into one group before splitting.
    """
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(node: tuple[str, str]) -> tuple[str, str]:
        while parent.get(node, node) != node:
            parent[node] = parent.get(parent[node], parent[node])
            node = parent[node]
        return node

    def union(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    sorted_rows = sorted(rows, key=lambda r: (str(r["id"]), str(r["field"])))
    file_to_raw_matches: dict[str, set[str]] = defaultdict(set)
    row_file_keys: list[tuple[dict, str]] = []
    for row in sorted_rows:
        source = source_rows.get(str(row["id"]))
        if source is None:
            raise KeyError(f"Source label not found for id={row['id']}")
        file_key = str(
            source.get("sha256") or source.get("file") or row.get("source_file") or row["id"]
        )
        file_node = ("file", file_key)
        parent.setdefault(file_node, file_node)
        raw_match = str(source.get("match_key") or "").strip()
        if raw_match:
            file_to_raw_matches[file_key].add(raw_match)
            match_node = ("match", raw_match)
            parent.setdefault(match_node, match_node)
            union(file_node, match_node)
        row_file_keys.append((row, file_key))

    comp_matches: dict[tuple[str, str], set[str]] = defaultdict(set)
    comp_files: dict[tuple[str, str], set[str]] = defaultdict(set)
    for file_key, matches in file_to_raw_matches.items():
        root = find(("file", file_key))
        comp_matches[root].update(matches)
    for _, file_key in row_file_keys:
        root = find(("file", file_key))
        comp_files[root].add(file_key)

    comp_group_key: dict[tuple[str, str], str] = {}
    for root, files in comp_files.items():
        matches = comp_matches.get(root)
        comp_group_key[root] = min(matches) if matches else min(files)

    seen_file_canonical_id: dict[str, str] = {}
    deduped_rows: list[dict] = []
    skipped_duplicate_files = 0
    for row, file_key in row_file_keys:
        canonical_id = seen_file_canonical_id.setdefault(file_key, str(row["id"]))
        if str(row["id"]) != canonical_id:
            skipped_duplicate_files += 1
            continue
        root = find(("file", file_key))
        enriched = dict(row)
        enriched["match_key"] = comp_group_key[root]
        enriched["file_key"] = file_key
        deduped_rows.append(enriched)

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in deduped_rows:
        groups[row["match_key"]].append(row)

    return deduped_rows, groups, file_to_raw_matches, skipped_duplicate_files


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
    deduped_rows, groups, file_to_raw_matches, skipped_duplicate_files = (
        deduplicate_and_group_rows(rows, source_rows)
    )

    group_keys = sorted(groups)
    field_totals = Counter(row["field"] for row in deduped_rows)
    char_totals = Counter(ch for row in deduped_rows for ch in row["text"])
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
    split_files: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_matches: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for key, split in best_assignments.items():
        for row in groups[key]:
            row = dict(row)
            row["split"] = split
            split_rows[split].append(row)
            split_images[split].add(row["id"])
            split_files[split].add(row["file_key"])
            split_matches[split].add(row["match_key"])
            split_matches[split].update(file_to_raw_matches.get(row["file_key"], ()))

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
        "train_val_files": len(split_files["train"] & split_files["val"]),
        "train_test_files": len(split_files["train"] & split_files["test"]),
        "val_test_files": len(split_files["val"] & split_files["test"]),
        "train_val_matches": len(split_matches["train"] & split_matches["val"]),
        "train_test_matches": len(split_matches["train"] & split_matches["test"]),
        "val_test_matches": len(split_matches["val"] & split_matches["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Split leakage detected: {overlaps}")

    summary = {
        "seed": best_seed,
        "search_candidates": args.seed_search,
        "loss": best_loss,
        "total_groups": total_images,
        "total_images": len({r["id"] for r in deduped_rows}),
        "total_labels": len(deduped_rows),
        "skipped_duplicate_file_labels": skipped_duplicate_files,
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
