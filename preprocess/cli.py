from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import cv2

from .layout import load_layout_config
from .pipeline import HudPreprocessor
from .visualize import draw_overlay


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned or "image"


def _read_excluded_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Excluded ID file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return set()
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        values = data.get("exclude_ids", data) if isinstance(data, dict) else data
        return {str(v).strip() for v in values if str(v).strip()}
    return {
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract fixed anchor-based HUD numeric regions with a lightweight "
            "template pipeline."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Process one HUD image")
    source.add_argument(
        "--labels", type=Path, help="Process images referenced by a JSONL manifest"
    )
    parser.add_argument(
        "--root", type=Path, help="Dataset root for relative paths in --labels"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("out/preprocess"), help="Output directory"
    )
    parser.add_argument(
        "--config", type=Path, default=None, help="Optional custom layout JSON"
    )
    parser.add_argument(
        "--save-crops", action="store_true", help="Save present field crops as PNG"
    )
    parser.add_argument(
        "--save-overlays", action="store_true", help="Save ROI/anchor overlay images"
    )
    parser.add_argument(
        "--exclude-ids",
        type=Path,
        default=None,
        help="Text/JSON file containing asset IDs to remove from the dataset",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Only process the first N records"
    )
    return parser


def _save_crop(out_dir: Path, field: str, safe_id: str, image) -> str:
    rel = Path("crops") / field / f"{safe_id}.png"
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Unable to write crop: {path}")
    return rel.as_posix()


def _save_overlay(out_dir: Path, safe_id: str, result, header: str) -> str:
    rel = Path("overlays") / f"{safe_id}.jpg"
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = draw_overlay(result, upscale=2, header=header)
    if not cv2.imwrite(str(path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"Unable to write overlay: {path}")
    return rel.as_posix()


def _corrupt_record(asset_id: str, status: str, source, source_file, reason: str) -> dict:
    return {
        "id": asset_id,
        "status": status,
        "source": source,
        "file": source_file,
        "skip_reason": reason,
    }


def run_preprocess(args: argparse.Namespace) -> dict:
    config = load_layout_config(args.config)
    preprocessor = HudPreprocessor(config)
    excluded_ids = _read_excluded_ids(args.exclude_ids)
    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[tuple[str, Path, str | None, str | None, str | None]] = []
    if args.image is not None:
        path = args.image.expanduser().resolve()
        if path.stem not in excluded_ids:
            records.append((path.stem, path, None, str(path), None))
    else:
        labels_path = args.labels.expanduser().resolve()
        if not labels_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {labels_path}")
        root = (
            args.root.expanduser().resolve()
            if args.root is not None
            else labels_path.parent.resolve()
        )
        included = 0
        for index, row in enumerate(_read_jsonl(labels_path)):
            asset_id = str(row.get("id") or f"item_{index:06d}")
            if asset_id in excluded_ids:
                continue
            if args.limit is not None and included >= args.limit:
                break
            included += 1
            rel = row.get("file") or row.get("path")
            if not isinstance(rel, str) or not rel:
                records.append((asset_id, root, row.get("source"), None, "missing path"))
                continue
            image_path = (root / rel).resolve()
            records.append((asset_id, image_path, row.get("source"), rel, None))

    started = time.perf_counter()
    anchor_present = defaultdict(int)
    anchor_score_sum = defaultdict(float)
    field_present = defaultdict(int)
    status_counts = defaultdict(int)
    ok_count = 0
    crops_saved = 0
    total_records = len(records)
    manifest_path = out_dir / "manifest.jsonl"
    crop_manifest_path = out_dir / "crop_manifest.jsonl"

    crop_manifest_handle = (
        crop_manifest_path.open("w", encoding="utf-8")
        if args.save_crops
        else None
    )

    try:
        with manifest_path.open("w", encoding="utf-8") as manifest_file:
            for index, (asset_id, path, source, source_file, prefailed) in enumerate(
                records, 1
            ):
                safe_id = _safe_name(asset_id)
                if prefailed is not None or not path.is_file():
                    record = _corrupt_record(
                        asset_id,
                        "missing",
                        source,
                        source_file or str(path),
                        prefailed or f"file not found: {path}",
                    )
                    status_counts["missing"] += 1
                    manifest_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    continue

                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if image is None:
                    record = _corrupt_record(
                        asset_id,
                        "read_error",
                        source,
                        source_file or str(path),
                        "cv2.imread returned None",
                    )
                    status_counts["read_error"] += 1
                    manifest_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    continue

                result = preprocessor.process(image)
                status_counts[result.status] += 1
                crop_paths: dict[str, str] = {}
                if result.status == "ok":
                    ok_count += 1
                    for anchor_name, detection in result.anchors.items():
                        anchor_score_sum[anchor_name] += detection.score
                        if detection.accepted:
                            anchor_present[anchor_name] += 1
                    for field_name, crop in result.fields.items():
                        if not crop.present or crop.image is None:
                            continue
                        field_present[field_name] += 1
                        if args.save_crops:
                            crop_rel = _save_crop(
                                out_dir, field_name, safe_id, crop.image
                            )
                            crop_paths[field_name] = crop_rel
                            crops_saved += 1
                            if crop_manifest_handle is not None:
                                crop_record = {
                                    "id": asset_id,
                                    "field": field_name,
                                    "crop": crop_rel,
                                    "width": int(crop.image.shape[1]),
                                    "height": int(crop.image.shape[0]),
                                    "bbox": list(crop.bbox) if crop.bbox else None,
                                    "anchor": crop.anchor,
                                    "anchor_score": round(float(crop.anchor_score), 4),
                                    "source": source,
                                    "source_file": source_file,
                                }
                                crop_manifest_handle.write(
                                    json.dumps(crop_record, ensure_ascii=False) + "\n"
                                )

                if args.save_overlays:
                    header = f"{asset_id} | {path.name} | status={result.status}"
                    _save_overlay(out_dir, safe_id, result, header)

                record = result.to_record(
                    asset_id=asset_id,
                    source_file=source_file,
                    source=source,
                    crop_paths=crop_paths,
                )
                manifest_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                if index % 100 == 0 or index == total_records:
                    print(f"processed {index}/{total_records}")
    finally:
        if crop_manifest_handle is not None:
            crop_manifest_handle.close()

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    anchors_summary = {}
    for spec in config.anchors:
        count = anchor_present.get(spec.name, 0)
        anchors_summary[spec.name] = {
            "present": count,
            "rate_on_ok": round(count / ok_count, 4) if ok_count else 0.0,
            "mean_score_on_ok": (
                round(anchor_score_sum.get(spec.name, 0.0) / ok_count, 4)
                if ok_count
                else None
            ),
            "min_score": spec.min_score,
        }
    fields_summary = {
        spec.name: {
            "present": field_present.get(spec.name, 0),
            "rate_on_ok": round(field_present.get(spec.name, 0) / ok_count, 4)
            if ok_count
            else 0.0,
        }
        for spec in config.fields
    }
    summary = {
        "images_total": total_records,
        "excluded_ids": len(excluded_ids),
        "status_counts": dict(status_counts),
        "ok_images": ok_count,
        "crops_saved": crops_saved,
        "anchors": anchors_summary,
        "fields": fields_summary,
        "elapsed_ms": round(elapsed_ms, 3),
        "ms_per_image": round(elapsed_ms / max(total_records, 1), 3),
        "config": str(config.config_path),
        "out_dir": str(out_dir),
        "crop_manifest": (
            str(crop_manifest_path) if args.save_crops else None
        ),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    summary = run_preprocess(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
