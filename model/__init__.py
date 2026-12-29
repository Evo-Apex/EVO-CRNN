"""CRNN + CTC OCR backbone for fixed HUD numeric fields."""

from __future__ import annotations

from .charset import BLANK_INDEX, CHARSET, NUM_CLASSES, decode_text, encode_text
from .preprocess_crop import INPUT_MODES, crop_bgr_to_tensor, input_channels_for_mode

__all__ = [
    "BLANK_INDEX",
    "CHARSET",
    "INPUT_MODES",
    "NUM_CLASSES",
    "CRNN",
    "OCRCTCDataset",
    "build_crnn",
    "crop_bgr_to_tensor",
    "ctc_collate_fn",
    "decode_text",
    "encode_text",
    "input_channels_for_mode",
]


def __getattr__(name: str):
    # Lazy-load PyTorch-dependent symbols so ONNX deployment (model.infer_onnx) works without torch.
    if name in ("CRNN", "build_crnn"):
        from .crnn import CRNN, build_crnn

        return CRNN if name == "CRNN" else build_crnn
    if name in ("OCRCTCDataset", "ctc_collate_fn"):
        from .dataset import OCRCTCDataset, ctc_collate_fn

        return OCRCTCDataset if name == "OCRCTCDataset" else ctc_collate_fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
