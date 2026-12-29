#!/usr/bin/env python3
"""Single-HUD anchor crop + two-channel ONNX Runtime OCR inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from preprocess import HudPreprocessor

from .charset import BLANK_INDEX, INDEX_TO_CHAR


def _crop_to_tensor(crop_bgr: np.ndarray, height: int, width: int) -> np.ndarray:
    """Build the same two-channel tensor used by OCRCTCDataset."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    planes = [gray, crop_bgr.max(axis=2)]
    h, w = gray.shape[:2]
    new_w = max(1, min(width, round(w * height / h)))
    prepared: list[np.ndarray] = []
    for plane in planes:
        small = cv2.resize(
            plane,
            (new_w, height),
            interpolation=cv2.INTER_AREA if h > height else cv2.INTER_LINEAR,
        )
        if new_w < width:
            small = cv2.copyMakeBorder(
                small, 0, 0, 0, width - new_w, cv2.BORDER_REPLICATE
            )
        x = small.astype(np.float32) / 255.0
        lo, hi = np.percentile(x, 2), np.percentile(x, 98)
        prepared.append(
            np.clip((x - lo) / max(float(hi - lo), 0.1), 0.0, 1.0).astype(np.float32)
        )
    return np.stack(prepared, axis=0)


def decode_logits(logits: np.ndarray) -> list[str]:
    """Greedy CTC decode for logits shaped [T, B, C]."""
    indices = logits.argmax(axis=2)  # [T, B]
    outputs: list[str] = []
    for b in range(indices.shape[1]):
        chars: list[str] = []
        previous = None
        for t in range(indices.shape[0]):
            index = int(indices[t, b])
            if index != previous and index != BLANK_INDEX:
                chars.append(INDEX_TO_CHAR[index])
            previous = index
        outputs.append("".join(chars))
    return outputs


class OnnxHudInferencer:
    def __init__(
        self,
        model_path: str | Path,
        layout_config: str | Path | None = None,
        input_height: int = 32,
        input_width: int = 96,
        threads: int = 1,
    ) -> None:
        self.preprocessor = HudPreprocessor(layout_config)
        self.field_order = tuple(field.name for field in self.preprocessor.config.fields)
        self.input_height = int(input_height)
        self.input_width = int(input_width)

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(Path(model_path).expanduser().resolve()),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def infer(self, image_bgr: np.ndarray) -> tuple[dict[str, str], dict]:
        result = self.preprocessor.process(image_bgr)
        names: list[str] = []
        tensors: list[np.ndarray] = []
        for field_name in self.field_order:
            crop = result.fields.get(field_name)
            if crop is None or not crop.present or crop.image is None:
                continue
            names.append(field_name)
            tensors.append(
                _crop_to_tensor(crop.image, self.input_height, self.input_width)
            )
        if not tensors:
            return {}, {"fields_detected": 0}
        batch = np.stack(tensors, axis=0).astype(np.float32)
        logits = self.session.run(None, {self.input_name: batch})[0]
        texts = decode_logits(logits)
        return dict(zip(names, texts)), {"fields_detected": len(names)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("runs/crnn_2ch/model.onnx"),
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input-height", type=int, default=32)
    parser.add_argument("--input-width", type=int, default=96)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--benchmark", type=int, default=0)
    args = parser.parse_args()

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(args.image)
    engine = OnnxHudInferencer(
        args.model,
        args.config,
        input_height=args.input_height,
        input_width=args.input_width,
        threads=args.threads,
    )
    fields, meta = engine.infer(image)
    output = {"image": str(args.image), "fields": fields, **meta}
    if args.benchmark > 0:
        for _ in range(30):
            engine.infer(image)
        started = time.perf_counter()
        for _ in range(args.benchmark):
            engine.infer(image)
        elapsed = time.perf_counter() - started
        output["benchmark"] = {
            "iterations": args.benchmark,
            "ms_per_image": round(elapsed * 1000.0 / args.benchmark, 3),
            "images_per_second": round(args.benchmark / elapsed, 1),
        }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
