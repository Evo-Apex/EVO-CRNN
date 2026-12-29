#!/usr/bin/env python3
"""Single-HUD anchor crop + 1ch/2ch ONNX Runtime OCR inference."""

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
from .preprocess_crop import INPUT_MODES, crop_bgr_to_tensor, default_mode_for_channels


def _crop_to_tensor(
    crop_bgr: np.ndarray,
    height: int,
    width: int,
    input_mode: str = "2ch_aligned",
) -> np.ndarray:
    """Build the exact same tensor used by OCRCTCDataset."""
    return crop_bgr_to_tensor(
        crop_bgr,
        height=height,
        width=width,
        input_mode=input_mode,
        augment_shift=False,
    )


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
        input_height: int | None = None,
        input_width: int | None = None,
        input_mode: str | None = None,
        threads: int = 1,
        fast_early_exit: bool = False,
    ) -> None:
        resolved_model = Path(model_path).expanduser().resolve()
        meta_path = resolved_model.with_suffix(resolved_model.suffix + ".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        self.preprocessor = HudPreprocessor(layout_config, fast_early_exit=fast_early_exit)
        self.field_order = tuple(field.name for field in self.preprocessor.config.fields)

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(resolved_model),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        model_channels = int(shape[1]) if len(shape) >= 2 and isinstance(shape[1], int) else int(meta.get("input_channels", 2))
        self.input_height = int(input_height or meta.get("input_height") or (shape[2] if len(shape) >= 3 and isinstance(shape[2], int) else 32))
        self.input_width = int(input_width or meta.get("input_width") or (shape[3] if len(shape) >= 4 and isinstance(shape[3], int) else 96))
        self.input_mode = str(input_mode or meta.get("input_mode") or default_mode_for_channels(model_channels))

    def infer(self, image_bgr: np.ndarray, profile: bool = False) -> tuple[dict[str, str], dict]:
        t0 = time.perf_counter()
        result = self.preprocessor.process(image_bgr)
        t1 = time.perf_counter()
        names: list[str] = []
        tensors: list[np.ndarray] = []
        for field_name in self.field_order:
            crop = result.fields.get(field_name)
            if crop is None or not crop.present or crop.image is None:
                continue
            names.append(field_name)
            tensors.append(
                _crop_to_tensor(crop.image, self.input_height, self.input_width, self.input_mode)
            )
        t2 = time.perf_counter()
        if not tensors:
            meta = {"fields_detected": 0, "input_mode": self.input_mode}
            if profile:
                meta["timing_ms"] = {
                    "preprocess": (t1 - t0) * 1000.0,
                    "tensorize": (t2 - t1) * 1000.0,
                    "onnx": 0.0,
                    "decode": 0.0,
                    "total": (t2 - t0) * 1000.0,
                }
            return {}, meta
        batch = np.stack(tensors, axis=0).astype(np.float32)
        logits = self.session.run(None, {self.input_name: batch})[0]
        t3 = time.perf_counter()
        texts = decode_logits(logits)
        t4 = time.perf_counter()
        meta: dict = {"fields_detected": len(names), "input_mode": self.input_mode}
        if profile:
            meta["timing_ms"] = {
                "preprocess": (t1 - t0) * 1000.0,
                "tensorize": (t2 - t1) * 1000.0,
                "onnx": (t3 - t2) * 1000.0,
                "decode": (t4 - t3) * 1000.0,
                "total": (t4 - t0) * 1000.0,
            }
        return dict(zip(names, texts)), meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("runs/crnn_2ch/model.onnx"),
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input-height", type=int, default=None)
    parser.add_argument("--input-width", type=int, default=None)
    parser.add_argument("--input-mode", choices=INPUT_MODES, default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fast-match", action="store_true")
    parser.add_argument("--benchmark", type=int, default=0)
    args = parser.parse_args()

    cv2.setNumThreads(int(args.threads))
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(args.image)
    engine = OnnxHudInferencer(
        args.model,
        args.config,
        input_height=args.input_height,
        input_width=args.input_width,
        input_mode=args.input_mode,
        threads=args.threads,
        fast_early_exit=args.fast_match,
    )
    fields, meta = engine.infer(image, profile=True)
    output = {"image": str(args.image), "fields": fields, **meta}
    if args.benchmark > 0:
        for _ in range(30):
            engine.infer(image)
        stage_sums = {"preprocess": 0.0, "tensorize": 0.0, "onnx": 0.0, "decode": 0.0, "total": 0.0}
        started = time.perf_counter()
        for _ in range(args.benchmark):
            _, m = engine.infer(image, profile=True)
            for k in stage_sums:
                stage_sums[k] += m["timing_ms"][k]
        elapsed = time.perf_counter() - started
        output["benchmark"] = {
            "iterations": args.benchmark,
            "ms_per_image": round(elapsed * 1000.0 / args.benchmark, 3),
            "images_per_second": round(args.benchmark / elapsed, 1),
            "stages_ms": {k: round(v / args.benchmark, 4) for k, v in stage_sums.items()},
        }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
