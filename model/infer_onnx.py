#!/usr/bin/env python3
"""Single-HUD / multi-screen ONNX OCR inference supporting BOTH OpenCV cv2.dnn
(zero onnxruntime dependency on OpenCV 5.0!) and ONNX Runtime backends.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - pure cv2.dnn deployment has zero ORT dependency
    ort = None  # type: ignore[assignment]

from preprocess import HudPreprocessor

from .charset import BLANK_INDEX, CHARSET, charset_maps, resolve_charset
from .decode_v2 import DecodedField, decode_batch_v2, normalize_logits_to_tbc
from .preprocess_crop import INPUT_MODES, crop_bgr_to_tensor, default_mode_for_channels

DEFAULT_WIDTH_BUCKETS: tuple[int, ...] = (48, 64, 96, 128)


def select_width_bucket(
    crops_bgr: list[np.ndarray],
    *,
    height: int = 32,
    buckets: tuple[int, ...] = DEFAULT_WIDTH_BUCKETS,
    min_right_pad: int = 8,
    max_width: int = 128,
) -> int:
    """按批量裁片等比缩放后的最大有效宽度自动选择最小宽度桶"""
    if not crops_bgr:
        return int(max_width)
    max_nw = 1
    for crop in crops_bgr:
        if crop is None or crop.size == 0 or crop.shape[0] <= 0:
            continue
        nw = max(1, round(int(crop.shape[1]) * int(height) / int(crop.shape[0])))
        if nw > max_nw:
            max_nw = nw
    need_w = max_nw + max(0, int(min_right_pad))
    for b in buckets:
        if b >= need_w and b <= max_width:
            return int(b)
    return int(max_width)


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


def decode_logits(logits: np.ndarray, charset: str = CHARSET) -> list[str]:
    """Greedy CTC decode for logits shaped [T, B, C] or [B, C, 1, T]."""
    tbc = normalize_logits_to_tbc(logits)
    _, i2c = charset_maps(charset)
    indices = tbc.argmax(axis=2)  # [T, B]
    outputs: list[str] = []
    for b in range(indices.shape[1]):
        chars: list[str] = []
        previous = None
        for t in range(indices.shape[0]):
            index = int(indices[t, b])
            if index != previous and index != BLANK_INDEX:
                chars.append(i2c[index])
            previous = index
        outputs.append("".join(chars))
    return outputs


def decode_logits_with_confidence(
    logits: np.ndarray, charset: str = CHARSET
) -> list[tuple[str, float]]:
    """Greedy CTC decode returning (text, min_char_confidence) for [T, B, C] or [B, C, 1, T]."""
    tbc = normalize_logits_to_tbc(logits)
    _, i2c = charset_maps(charset)
    shifted = tbc - tbc.max(axis=2, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.maximum(exp.sum(axis=2, keepdims=True), 1e-12)
    indices = tbc.argmax(axis=2)  # [T, B]
    outputs: list[tuple[str, float]] = []
    for b in range(indices.shape[1]):
        chars: list[str] = []
        char_confs: list[float] = []
        previous = None
        run_max = 0.0
        for t in range(indices.shape[0]):
            index = int(indices[t, b])
            p = float(probs[t, b, index])
            if index != previous:
                if previous is not None and previous != BLANK_INDEX:
                    char_confs.append(run_max)
                if index != BLANK_INDEX:
                    chars.append(i2c[index])
                    run_max = p
                else:
                    run_max = 0.0
            elif index != BLANK_INDEX and p > run_max:
                run_max = p
            previous = index
        if previous is not None and previous != BLANK_INDEX:
            char_confs.append(run_max)
        conf = float(min(char_confs)) if char_confs else 0.0
        outputs.append(("".join(chars), conf))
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
        backend: str = "auto",
    ) -> None:
        resolved_model = Path(model_path).expanduser().resolve()
        meta_path = resolved_model.with_suffix(resolved_model.suffix + ".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

        self.model_path = resolved_model
        self.meta = meta
        self.preprocessor = HudPreprocessor(layout_config, fast_early_exit=fast_early_exit)
        self.field_order = tuple(field.name for field in self.preprocessor.config.fields)
        self.has_valid_head = bool(meta.get("has_valid_head", False))
        self.charset = resolve_charset(str(meta.get("charset") or CHARSET))
        self.dynamic_width = bool(meta.get("dynamic_width", False))
        cal = meta.get("calibrated_thresholds") or {}
        self.default_min_conf = float(cal.get("min_conf", 0.72))
        self.default_min_valid_prob = float(cal.get("min_valid_prob", 0.45))

        chosen = str(backend).lower()
        if chosen == "auto":
            chosen = "ort" if ort is not None else "cv2"
        if chosen not in ("ort", "cv2"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'ort', or 'cv2'")
        if chosen == "ort" and ort is None:
            raise ImportError("onnxruntime is not installed; pass backend='cv2' for OpenCV cv2.dnn")
        self.backend = chosen

        self.session = None
        self.input_name = "input"
        self.output_names = ["logits", "valid_logit"] if self.has_valid_head else ["logits"]
        self._cv2_nets: dict[int, cv2.dnn.Net] = {}

        if self.backend == "ort":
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
            self.output_names = [o.name for o in self.session.get_outputs()]
            shape = inp.shape
            model_channels = (
                int(shape[1])
                if len(shape) >= 2 and isinstance(shape[1], int)
                else int(meta.get("input_channels", 2))
            )
            self.input_height = int(
                input_height
                or meta.get("input_height")
                or (shape[2] if len(shape) >= 3 and isinstance(shape[2], int) else 32)
            )
            self.input_width = int(
                input_width
                or meta.get("input_width")
                or (shape[3] if len(shape) >= 4 and isinstance(shape[3], int) else 96)
            )
        else:
            cv2.setNumThreads(int(threads))
            model_channels = int(meta.get("input_channels", 1))
            self.input_height = int(input_height or meta.get("input_height") or 32)
            self.input_width = int(input_width or meta.get("input_width") or 96)
            # Pre-load warm net for default width; additional width buckets load lazily once
            self._get_cv2_net(self.input_width)

        self.input_mode = str(
            input_mode or meta.get("input_mode") or default_mode_for_channels(model_channels)
        )

    def _get_cv2_net(self, width: int) -> cv2.dnn.Net:
        """Keep one warm cv2.dnn.Net per width bucket (e.g. 96, 128) to avoid shape reallocs."""
        net = self._cv2_nets.get(width)
        if net is None:
            raw_u8 = np.frombuffer(self.model_path.read_bytes(), dtype=np.uint8)
            try:
                net = cv2.dnn.readNetFromONNX(raw_u8)
            except Exception:
                net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self._cv2_nets[width] = net
        return net

    def _run_batch(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if self.backend == "ort":
            assert self.session is not None
            outs = self.session.run(None, {self.input_name: batch})
            logits = outs[0]
            valid_logit = outs[1] if len(outs) > 1 else None
            return logits, valid_logit
        w = int(batch.shape[3])
        net = self._get_cv2_net(w)
        net.setInput(batch)
        if self.has_valid_head:
            outs = net.forward(self.output_names)
            return outs[0], outs[1]
        return net.forward(), None

    def infer_crops(
        self,
        crops_bgr: list[np.ndarray],
        *,
        width: int | None = None,
        with_confidence: bool = False,
    ) -> list[str] | list[tuple[str, float]]:
        """Run batched OCR inference directly on raw BGR crops (HUD, Summary, or XP)."""
        if not crops_bgr:
            return []
        target_w = int(width) if (width is not None and self.dynamic_width) else self.input_width
        tensors = [
            _crop_to_tensor(crop, self.input_height, target_w, self.input_mode)
            for crop in crops_bgr
        ]
        batch = np.stack(tensors, axis=0).astype(np.float32)
        logits, _ = self._run_batch(batch)
        if with_confidence:
            return decode_logits_with_confidence(logits, charset=self.charset)
        return decode_logits(logits, charset=self.charset)

    def _resolve_target_width(
        self,
        crops_bgr: list[np.ndarray],
        width: int | str | None,
    ) -> int:
        if not self.dynamic_width:
            return self.input_width
        if isinstance(width, str) and width.lower() == "auto":
            return select_width_bucket(
                crops_bgr,
                height=self.input_height,
                max_width=self.input_width,
            )
        if width is not None:
            return int(width)
        return self.input_width

    def infer_crops_v2_raw(
        self,
        crops_bgr: list[np.ndarray],
        *,
        width: int | str | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """批量前向推理并返回原始四维或三维对数几率与合法性打分"""
        if not crops_bgr:
            return np.zeros((0, 0, len(self.charset) + 1), dtype=np.float32), None, self.input_width
        target_w = self._resolve_target_width(crops_bgr, width)
        tensors = [
            _crop_to_tensor(crop, self.input_height, target_w, self.input_mode)
            for crop in crops_bgr
        ]
        batch = np.stack(tensors, axis=0).astype(np.float32)
        logits, valid_logits = self._run_batch(batch)
        return logits, valid_logits, target_w

    def infer_crops_v2(
        self,
        crops_bgr: list[np.ndarray],
        *,
        fields: list[str | None] | None = None,
        width: int | str | None = None,
        temp_ctc: float = 1.0,
        temp_valid: float = 1.0,
        min_conf: float | None = None,
        min_valid_prob: float | None = None,
        enforce_grammar: bool = True,
    ) -> list[DecodedField]:
        """执行带字段掩码与合法性拒识的批量推理 支持自动宽度分桶"""
        if not crops_bgr:
            return []
        eff_conf = self.default_min_conf if min_conf is None else float(min_conf)
        eff_valid = self.default_min_valid_prob if min_valid_prob is None else float(min_valid_prob)
        logits, valid_logits, _ = self.infer_crops_v2_raw(crops_bgr, width=width)
        return decode_batch_v2(
            logits,
            fields=fields,
            valid_logits=valid_logits,
            charset=self.charset,
            temp_ctc=temp_ctc,
            temp_valid=temp_valid,
            min_conf=eff_conf,
            min_valid_prob=eff_valid,
            enforce_grammar=enforce_grammar,
        )

    def infer(self, image_bgr: np.ndarray, profile: bool = False) -> tuple[dict[str, str], dict]:
        t0 = time.perf_counter()
        result = self.preprocessor.process(image_bgr)
        t1 = time.perf_counter()
        names: list[str] = []
        tensors: list[np.ndarray] = []
        hud_w = 96 if self.dynamic_width else self.input_width
        for field_name in self.field_order:
            crop = result.fields.get(field_name)
            if crop is None or not crop.present or crop.image is None:
                continue
            names.append(field_name)
            tensors.append(
                _crop_to_tensor(crop.image, self.input_height, hud_w, self.input_mode)
            )
        t2 = time.perf_counter()
        if not tensors:
            meta = {"fields_detected": 0, "input_mode": self.input_mode, "backend": self.backend}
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
        logits, _ = self._run_batch(batch)
        t3 = time.perf_counter()
        texts = decode_logits(logits, charset=self.charset)
        t4 = time.perf_counter()
        meta: dict = {"fields_detected": len(names), "input_mode": self.input_mode, "backend": self.backend}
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
    parser.add_argument("--model", type=Path, default=Path("runs/crnn_2ch/model.onnx"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--input-height", type=int, default=None)
    parser.add_argument("--input-width", type=int, default=None)
    parser.add_argument("--input-mode", choices=INPUT_MODES, default=None)
    parser.add_argument("--backend", choices=("auto", "ort", "cv2"), default="auto")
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
        backend=args.backend,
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
