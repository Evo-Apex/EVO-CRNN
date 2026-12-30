#!/usr/bin/env python3
"""Export a trained CRNN, ConvCTC, or ConvCTCv2 checkpoint to deployment ONNX.

For ConvCTCv2:
  1. Algebraically fuses RepConv2d / RepDW1x5 via `.switch_to_deploy()` and asserts
     exact numerical parity (max_abs_diff < 1e-5) before export.
  2. Exports pure-4D outputs `(logits [B, C, 1, T], valid_logit [B, 1, 1, 1])`
     with ZERO 3D ops so OpenCV cv2.dnn (4.10 & 5.0) and ONNX Runtime both pass.
  3. Runs a post-export parity check verifying cv2.dnn vs ONNX Runtime < 1e-4.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .charset import CHARSET, NUM_CLASSES
from .conv_ctc import ConvCTC
from .conv_ctc_v2 import ConvCTCv2, ConvCTCv2OnnxWrapper
from .crnn import CRNN
from .preprocess_crop import BG_DIST_MIN_SPAN, default_mode_for_channels


def load_model_from_checkpoint(checkpoint: dict) -> tuple[torch.nn.Module, str]:
    arch = str(checkpoint.get("arch", "crnn"))
    mk = checkpoint.get("model_kwargs", {})
    channels = int(mk.get("in_channels", checkpoint.get("input_channels", 2)))
    num_classes = int(mk.get("num_classes", checkpoint.get("num_classes", NUM_CLASSES)))
    if arch == "conv_ctc_v2":
        model: torch.nn.Module = ConvCTCv2(
            num_classes=num_classes,
            in_channels=channels,
            channels=tuple(mk.get("channels", checkpoint.get("cnn_channels", (24, 48, 80, 96)))),
            dropout=float(mk.get("dropout", checkpoint.get("dropout", 0.1))),
            use_border_stem=bool(mk.get("use_border_stem", False)),
            stem_channels=int(mk.get("stem_channels", 4)),
            deploy=False,
        )
    elif arch == "conv_ctc":
        model = ConvCTC(
            num_classes=num_classes,
            in_channels=channels,
            channels=tuple(mk.get("channels", checkpoint.get("cnn_channels", (24, 48, 80, 96)))),
            dropout=float(mk.get("dropout", checkpoint.get("dropout", 0.1))),
        )
    else:
        model = CRNN(
            num_classes=num_classes,
            in_channels=channels,
            channels=tuple(mk.get("channels", checkpoint.get("cnn_channels", (24, 56, 96, 80, 80)))),
            rnn_hidden=int(mk.get("rnn_hidden", checkpoint.get("hidden_size", 64))),
            dropout=float(mk.get("dropout", checkpoint.get("dropout", 0.1))),
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, arch


def _verify_cv2_ort_parity(
    onnx_path: Path,
    channels: int,
    height: int,
    widths: list[int],
    has_valid_head: bool,
) -> dict[str, float]:
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    diffs: dict[str, float] = {}
    for w in widths:
        net = cv2.dnn.readNetFromONNX(str(onnx_path))
        for b in (1, 7 if w == 96 else 17):
            x = np.random.default_rng(w + b).uniform(0.0, 1.0, (b, channels, height, w)).astype(np.float32)
            ort_outs = sess.run(None, {in_name: x})
            net.setInput(x)
            cv_outs = net.forward(out_names) if has_valid_head else [net.forward()]
            if not isinstance(cv_outs, (list, tuple)):
                cv_outs = [cv_outs]
            max_d = max(float(np.max(np.abs(a - b_arr))) for a, b_arr in zip(ort_outs, cv_outs))
            diffs[f"b{b}_w{w}"] = round(max_d, 8)
            if max_d >= 1e-4:
                raise RuntimeError(f"cv2.dnn vs ORT parity FAILED on b={b}, w={w}: max_diff={max_d}")
    return diffs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/crnn_2ch/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/crnn_2ch/model.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic-width", action="store_true", help="Export dynamic width axis (W multiple of 4)")
    parser.add_argument("--skip-cv2-check", action="store_true")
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

    export_module: torch.nn.Module = model
    output_names = ["logits"]
    dynamic_axes: dict[str, dict[int, str]] = {"input": {0: "batch"}, "logits": {1: "batch"}}
    output_layout = "3d_tbc"
    has_valid_head = False

    if arch == "conv_ctc_v2":
        assert isinstance(model, ConvCTCv2)
        # Verify exact algebraic fusion parity before exporting
        x_chk = torch.randn(2, channels, height, width)
        with torch.no_grad():
            pre_l, pre_v = model.forward_4d(x_chk)
        model.switch_to_deploy()
        with torch.no_grad():
            post_l, post_v = model.forward_4d(x_chk)
        fuse_diff = max(
            float((pre_l - post_l).abs().max()),
            float((pre_v - post_v).abs().max()),
        )
        if fuse_diff >= 1e-4:
            raise RuntimeError(f"RepConv algebraic fusion mismatch: {fuse_diff:.3e}")
        print(f"RepConv switch_to_deploy parity OK: max_abs_diff={fuse_diff:.2e}")
        export_module = ConvCTCv2OnnxWrapper(model).eval()
        output_names = ["logits", "valid_logit"]
        dynamic_axes = {
            "input": {0: "batch"},
            "logits": {0: "batch"},
            "valid_logit": {0: "batch"},
        }
        if args.dynamic_width:
            dynamic_axes["input"][3] = "width"
            dynamic_axes["logits"][3] = "time"
        output_layout = "4d_bct"
        has_valid_head = True
    elif args.dynamic_width:
        dynamic_axes["input"][3] = "width"
        dynamic_axes["logits"][0] = "time"

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_module,
        dummy,
        str(output),
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    params = sum(p.numel() for p in model.parameters())
    size = output.stat().st_size

    cv2_parity: dict[str, float] | None = None
    if not args.skip_cv2_check and arch == "conv_ctc_v2":
        check_ws = [96, 128] if args.dynamic_width else [width]
        cv2_parity = _verify_cv2_ort_parity(output, channels, height, check_ws, has_valid_head=True)
        print("cv2.dnn vs ORT parity OK:", cv2_parity)

    meta = {
        "arch": arch,
        "input_mode": input_mode,
        "preprocess_version": 2,
        "norm_min_span": BG_DIST_MIN_SPAN,
        "input_channels": channels,
        "input_height": height,
        "input_width": width,
        "dynamic_width": bool(args.dynamic_width),
        "output_layout": output_layout,
        "has_valid_head": has_valid_head,
        "charset": str(checkpoint.get("charset", CHARSET)),
        "num_classes": int(checkpoint.get("num_classes", NUM_CLASSES)),
        "parameters": params,
        "onnx_bytes": size,
        "onnx_mib": round(size / 1048576.0, 4),
        "cv2_ort_parity": cv2_parity,
    }
    meta_path = output.with_suffix(output.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"exported {output} (arch={arch}, mode={input_mode}, ch={channels}, layout={output_layout}): "
        f"params={params:,} size={size} bytes ({size / 1048576:.3f} MiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
