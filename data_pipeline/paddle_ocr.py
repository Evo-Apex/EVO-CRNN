#!/usr/bin/env python3
"""Run PaddleOCR's text recognizer over a flat OCR crop manifest."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("out/hud_ocr_crops/crop_manifest.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("out/hud_ocr_crops/paddle_raw.jsonl"),
    )
    parser.add_argument("--model", default="PP-OCRv6_medium_rec")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from paddleocr import TextRecognition

    manifest_path = args.manifest.expanduser().resolve()
    dataset_dir = manifest_path.parent
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        rows = rows[: args.limit]

    for row in rows:
        crop_path = dataset_dir / row["crop"]
        if not crop_path.is_file():
            raise FileNotFoundError(crop_path)

    print(f"loading {args.model} on {args.device} ...", flush=True)
    started = time.perf_counter()
    recognizer = TextRecognition(model_name=args.model, device=args.device)
    load_s = time.perf_counter() - started
    print(f"loaded in {load_s:.2f}s; recognizing {len(rows)} crops", flush=True)

    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    inference_started = time.perf_counter()
    written = 0

    with output_path.open("w", encoding="utf-8") as output:
        for chunk_start in range(0, len(rows), args.chunk_size):
            chunk = rows[chunk_start : chunk_start + args.chunk_size]
            paths = [str(dataset_dir / row["crop"]) for row in chunk]
            results = list(
                recognizer.predict(input=paths, batch_size=args.batch_size)
            )
            if len(results) != len(chunk):
                raise RuntimeError(
                    f"PaddleOCR returned {len(results)} results for {len(chunk)} images"
                )
            for row, result in zip(chunk, results):
                record = {
                    "id": row["id"],
                    "field": row["field"],
                    "crop": row["crop"],
                    "bbox": row.get("bbox"),
                    "anchor": row.get("anchor"),
                    "anchor_score": row.get("anchor_score"),
                    "source": row.get("source"),
                    "source_file": row.get("source_file"),
                    "model": args.model,
                    "raw_text": str(result.get("rec_text", "")),
                    "score": float(result.get("rec_score", 0.0)),
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
            print(
                f"recognized {min(chunk_start + len(chunk), len(rows))}/{len(rows)}",
                flush=True,
            )

    elapsed = time.perf_counter() - inference_started
    print(
        f"wrote {written} rows to {output_path}; "
        f"{elapsed:.2f}s, {elapsed * 1000 / max(written, 1):.2f} ms/crop",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
