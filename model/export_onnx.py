#!/usr/bin/env python3
"""Export a trained CRNN or ConvCTC checkpoint to deployment ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .charset import CHARSET, NUM_CLASSES
from .conv_ctc import ConvCTC
from .crnn import CRNN
from .preprocess_crop import default_mode_for_channels


def load_model_from_checkpoint(checkpoint: dict) -> tuple[torch.nn.Module, str]:
    arch = str(checkpoint.get("arch", "crnn"))
    mk = checkpoint.get("model_kwargs", {})
    channels = int(mk.get("in_channels", checkpoint.get("input_channels", 2)))
    if arch == "conv_ctc":
        model: torch.nn.Module = ConvCTC(
            num_classes=int(mk.get("num_classes", NUM_CLASSES)),
            in_channels=channels,
            channels=tuple(mk.get("channels", checkpoint.get("cnn_channels", (24, 48, 80, 96)))),
            dropout=float(mk.get("dropout", checkpoint.get("dropout", 0.1))),
        )
    else:
        model = CRNN(
            num_classes=int(mk.get("num_classes", NUM_CLASSES)),
            in_channels=channels,
            channels=tuple(mk.get("channels", checkpoint.get("cnn_channels", (24, 56, 96, 80, 80)))),
            rnn_hidden=int(mk.get("rnn_hidden", checkpoint.get("hidden_size", 64))),
            dropout=float(mk.get("dropout", checkpoint.get("dropout", 0.1))),
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, arch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/crnn_2ch/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/crnn_2ch/model.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint.expanduser().resolve(), map_location="cpu", weights_only=False
    )
    model, arch = load_model_from_checkpoint(checkpoint)

    height = int(checkpoint.get("input_height", 32))
    width = int(checkpoint.get("input_width", 96))
    channels = int(checkpoint.get("input_channels", 2))
    input_mode = str(checkpoint.get("input_mode") or default_mode_for_channels(channels))
    dummy = torch.zeros(1, channels, height, width)

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(output),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {1: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    params = sum(p.numel() for p in model.parameters())
    size = output.stat().st_size
    meta = {
        "arch": arch,
        "input_mode": input_mode,
        "input_channels": channels,
        "input_height": height,
        "input_width": width,
        "charset": str(checkpoint.get("charset", CHARSET)),
        "num_classes": int(checkpoint.get("num_classes", NUM_CLASSES)),
        "parameters": params,
        "onnx_bytes": size,
        "onnx_mib": round(size / 1048576.0, 4),
    }
    meta_path = output.with_suffix(output.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"exported {output} (arch={arch}, mode={input_mode}, ch={channels}): "
        f"params={params:,} size={size} bytes ({size / 1048576:.3f} MiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
