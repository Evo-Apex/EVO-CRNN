#!/usr/bin/env python3
"""Second PaddleOCR pass on tighter left-side crops for suspicious stats fields."""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import cv2

TIGHT_WIDTH = {"kills": 28, "participation": 24}


def is_pure_digits(text: str) -> bool:
    s = unicodedata.normalize("NFKC", str(text)).strip()
    return bool(s) and s.isdigit()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, default=Path("out/hud_ocr_crops/paddle_label_candidates.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("out/hud_ocr_crops/paddle_tight_recheck.jsonl"))
    parser.add_argument("--tight-dir", type=Path, default=Path("out/hud_ocr_crops/tight_ocr"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("out/hud_ocr_crops"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    from paddleocr import TextRecognition

    candidates = [json.loads(x) for x in args.candidates.read_text(encoding="utf-8").splitlines() if x.strip()]
    selected = []
    for row in candidates:
        field = row["field"]
        if field not in TIGHT_WIDTH:
            continue
        v6_raw = row["v6"]["raw"]
        v5_raw = row["v5"]["raw"]
        if (
            not is_pure_digits(v6_raw)
            or not is_pure_digits(v5_raw)
            or len(row["label"]) > 1
            or row["v6"]["clean"] != row["v5"]["clean"]
        ):
            selected.append(row)

    print(f"tight recheck selected {len(selected)} crops", flush=True)
    paths: list[str] = []
    tight_dir = args.tight_dir
    for row in selected:
        image_path = args.dataset_dir / row["crop"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_path)
        h, w = image.shape[:2]
        width = min(w, TIGHT_WIDTH[row["field"]])
        tight = image[3 : max(4, h - 3), 0:width]
        out_path = tight_dir / row["field"] / f"{row['id']}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), tight)
        paths.append(str(out_path))

    models = ["PP-OCRv6_medium_rec", "PP-OCRv5_server_rec"]
    predictions: dict[str, list[dict]] = {}
    for model_name in models:
        print(f"loading {model_name}", flush=True)
        model = TextRecognition(model_name=model_name, device=args.device)
        started = time.perf_counter()
        predictions[model_name] = list(
            model.predict(input=paths, batch_size=args.batch_size)
        )
        print(
            f"{model_name}: {len(paths)} crops in {time.perf_counter() - started:.2f}s",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for i, row in enumerate(selected):
            r6 = predictions[models[0]][i]
            r5 = predictions[models[1]][i]
            record = {
                "id": row["id"],
                "field": row["field"],
                "tight_crop": str(
                    (Path(args.tight_dir) / row["field"] / f"{row['id']}.png")
                ),
                "full_label": row["label"],
                "v6": {
                    "raw": str(r6.get("rec_text", "")),
                    "score": float(r6.get("rec_score", 0.0)),
                },
                "v5": {
                    "raw": str(r5.get("rec_text", "")),
                    "score": float(r5.get("rec_score", 0.0)),
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(selected)} tight recheck rows to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
