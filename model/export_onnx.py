#!/usr/bin/env python3
"""Export a trained two-channel CRNN checkpoint to deployment ONNX."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from .crnn import CRNN
from .charset import NUM_CLASSES


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/crnn_2ch/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/crnn_2ch/model.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint.expanduser().resolve(), map_location="cpu", weights_only=False
    )
    model_kwargs = checkpoint.get("model_kwargs", {})
    model = CRNN(
        num_classes=int(model_kwargs.get("num_classes", NUM_CLASSES)),
        in_channels=int(model_kwargs.get("in_channels", checkpoint.get("input_channels", 2))),
        channels=tuple(
            model_kwargs.get("channels", checkpoint.get("cnn_channels", (24, 56, 96, 80, 80)))
        ),
        rnn_hidden=int(model_kwargs.get("rnn_hidden", checkpoint.get("hidden_size", 64))),
        dropout=float(model_kwargs.get("dropout", checkpoint.get("dropout", 0.1))),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    height = int(checkpoint.get("input_height", 32))
    width = int(checkpoint.get("input_width", 96))
    channels = int(checkpoint.get("input_channels", 2))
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
    print(
        f"exported {output}: params={params:,} size={size} bytes ({size / 1048576:.3f} MiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
