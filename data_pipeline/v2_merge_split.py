#!/usr/bin/env python3
"""Merge HUD v1 splits + V2 dual-verified Summary & XP labels into unified
zero-leakage train/val/test manifests for V2 15-char training.

Key guarantees:
1. Preserves the EXACT locked HUD v1 val (212 imgs / 1,079 crops) and test
   (212 imgs / 1,087 crops) splits so V2 vs v1.1 HUD metrics are 100%
   apples-to-apples comparable.
2. Any Summary or XP image sharing a match_key or physical file with a pinned
   HUD val/test image is automatically pinned to that SAME split (zero
   cross-screen match leakage).
3. All remaining Summary and XP images are grouped by connected component of
   (sha256, match_key) and split 8:1:1 across train/val/test, followed by a
   hard 3-way zero-overlap assertion on ids, files, and raw match_keys.
4. Writes both unified manifests (splits/{train,val,test}.jsonl) AND per-domain
   test manifests (splits/test_{hud,summary,xp}.jsonl) for fine-grained eval.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from model.charset import CHARSET_V2


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hud-data-dir", type=Path, required=True)
    parser.add_argument("--hud-splits-dir", type=Path, required=True)
    parser.add_argument("--v2-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    hud_data_dir = args.hud_data_dir.expanduser().resolve()
    hud_splits_dir = args.hud_splits_dir.expanduser().resolve()
    v2_dir = args.v2_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    splits_dir = out_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    valid_chars = set(CHARSET_V2)

    # 1. Load pinned HUD splits with absolute crop paths and track pinned match/file -> split
    pinned_split_rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    pinned_match_to_split: dict[str, str] = {}
    pinned_file_to_split: dict[str, str] = {}

    for split_name in ("train", "val", "test"):
        for r in read_jsonl(hud_splits_dir / f"{split_name}.jsonl"):
            txt = str(r["text"])
            if not txt or any(c not in valid_chars for c in txt):
                continue
            crop_p = Path(r["crop"])
            abs_crop = str(crop_p if crop_p.is_absolute() else (hud_data_dir / crop_p).resolve())
            mk = str(r.get("match_key") or "").strip()
            fk = str(r.get("file_key") or r.get("sha256") or r["id"]).strip()
            # Keep raw match_key distinct from file fallback where possible
            norm = {
                "id": str(r["id"]),
                "field": str(r["field"]),
                "text": txt,
                "crop": abs_crop,
                "domain": "hud_top",
                "file_key": fk,
                "match_key": mk,
                "split": split_name,
            }
            pinned_split_rows[split_name].append(norm)
            pinned_file_to_split[fk] = split_name
            if mk and mk != fk:
                pinned_match_to_split[mk] = split_name

    # 2. Load dual-verified V2 summary + xp rows
    v2_rows_raw = read_jsonl(v2_dir / "verified_labels.jsonl")
    v2_rows: list[dict] = []
    for r in v2_rows_raw:
        txt = str(r.get("text") or "")
        if not txt or any(c not in valid_chars for c in txt):
            continue
        crop_p = Path(r["crop"])
        abs_crop = str(crop_p if crop_p.is_absolute() else (v2_dir / crop_p).resolve())
        fk = str(r.get("sha256") or r["id"]).strip()
        mk = str(r.get("match_key") or "").strip()
        v2_rows.append(
            {
                "id": str(r["id"]),
                "field": str(r["field"]),
                "text": txt,
                "crop": abs_crop,
                "domain": str(r["event"]),
                "aspect": str(r.get("aspect") or "unknown"),
                "file_key": fk,
                "match_key": mk,
            }
        )

    # 3. Union-find over (file_key, raw match_key) for V2 rows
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

    for r in v2_rows:
        fn = ("file", r["file_key"])
        parent.setdefault(fn, fn)
        if r["match_key"]:
            mn = ("match", r["match_key"])
            parent.setdefault(mn, mn)
            union(fn, mn)

    comp_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    comp_pinned: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in v2_rows:
        root = find(("file", r["file_key"]))
        comp_rows[root].append(r)
        if r["file_key"] in pinned_file_to_split:
            comp_pinned[root].add(pinned_file_to_split[r["file_key"]])
        if r["match_key"] and r["match_key"] in pinned_match_to_split:
            comp_pinned[root].add(pinned_match_to_split[r["match_key"]])

    # 4. Assign each V2 connected component: pinned -> same split; unpinned -> 8:1:1 per domain bucket
    unpinned_summary: list[tuple[str, str]] = []
    unpinned_xp: list[tuple[str, str]] = []
    comp_assign: dict[tuple[str, str], str] = {}

    for root in sorted(comp_rows):
        pins = comp_pinned.get(root)
        if pins:
            # Prefer test > val > train if a multi-match edge ever spans splits (should not happen)
            if "test" in pins:
                comp_assign[root] = "test"
            elif "val" in pins:
                comp_assign[root] = "val"
            else:
                comp_assign[root] = "train"
            continue
        domains = {r["domain"] for r in comp_rows[root]}
        if "xp" in domains:
            unpinned_xp.append(root)
        else:
            unpinned_summary.append(root)

    rng = random.Random(args.seed)
    for bucket in (unpinned_summary, unpinned_xp):
        rng.shuffle(bucket)
        n = len(bucket)
        n_val = max(1, round(0.1 * n)) if n >= 5 else 0
        n_test = max(1, round(0.1 * n)) if n >= 5 else 0
        for i, root in enumerate(bucket):
            if i < n_val:
                comp_assign[root] = "val"
            elif i < n_val + n_test:
                comp_assign[root] = "test"
            else:
                comp_assign[root] = "train"

    merged: dict[str, list[dict]] = {
        k: list(v) for k, v in pinned_split_rows.items()
    }
    for root, rows_list in comp_rows.items():
        sp = comp_assign[root]
        for r in rows_list:
            merged[sp].append({**r, "split": sp})

    # 5. Hard 3-way zero-overlap assertion across ALL 3 domains (ids, file_keys, raw match_keys)
    split_ids: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    split_files: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    split_matches: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}

    for sp, rows_list in merged.items():
        rows_list.sort(key=lambda r: (r["domain"], r["id"], r["field"]))
        for r in rows_list:
            split_ids[sp].add(r["id"])
            split_files[sp].add(r["file_key"])
            if r["match_key"] and r["match_key"] != r["file_key"]:
                split_matches[sp].add(r["match_key"])
        write_jsonl(splits_dir / f"{sp}.jsonl", rows_list)

    overlaps = {
        "train_val_ids": len(split_ids["train"] & split_ids["val"]),
        "train_test_ids": len(split_ids["train"] & split_ids["test"]),
        "val_test_ids": len(split_ids["val"] & split_ids["test"]),
        "train_val_files": len(split_files["train"] & split_files["val"]),
        "train_test_files": len(split_files["train"] & split_files["test"]),
        "val_test_files": len(split_files["val"] & split_files["test"]),
        "train_val_matches": len(split_matches["train"] & split_matches["val"]),
        "train_test_matches": len(split_matches["train"] & split_matches["test"]),
        "val_test_matches": len(split_matches["val"] & split_matches["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"V2 unified split leakage detected: {overlaps}")

    # Also write per-domain val/test splits for surgical evaluation
    for sp in ("val", "test"):
        for dom in ("hud_top", "summary", "xp"):
            sub = [r for r in merged[sp] if r["domain"] == dom]
            write_jsonl(splits_dir / f"{sp}_{dom}.jsonl", sub)

    summary = {
        "charset": CHARSET_V2,
        "overlaps": overlaps,
        "splits": {
            sp: {
                "total_crops": len(rows_list),
                "total_images": len({r["id"] for r in rows_list}),
                "by_domain": dict(Counter(r["domain"] for r in rows_list)),
                "chars": dict(sorted(Counter(ch for r in rows_list for ch in r["text"]).items())),
            }
            for sp, rows_list in merged.items()
        },
    }
    (splits_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
