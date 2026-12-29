"""V2 pure-4D ConvCTC with Asymmetric RepConv2d, optional BorderChromaStem,
and auxiliary valid_crop rejection head.

Engineered for universal OpenCV 4.10 / OpenCV 5.0 (cv2.dnn DNN_ENGINE_NEW)
and ONNX Runtime 1-thread CPU execution:
  - ZERO 3D Conv1d / Squeeze / Transpose ops (pure 4D Conv2d/AvgPool2d/ReLU)
  - ZERO InstanceNormalization or negative-index ONNX Slice ops
  - Asymmetric RepConv2d (3x3 + 1x3 + 3x1 + 1x1 + Identity) algebraically fused
    into a single plain Conv2d(3,3) via `.switch_to_deploy()` (+0 bytes, +0 ms)
  - Pure-4D dilated separable sequence blocks Conv2d(1, 5) with Rep fusion
  - 97-param auxiliary `valid_head` separates global crop validity from CTC
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .charset import NUM_CLASSES

DEFAULT_CONV_CTC_V2_CHANNELS: tuple[int, ...] = (24, 48, 80, 96)


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    kernel = conv.weight
    running_mean = bn.running_mean
    running_var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    eps = bn.eps
    std = (running_var + eps).sqrt()
    scale = (gamma / std).reshape(-1, 1, 1, 1)
    fused_w = kernel * scale
    fused_b = beta - running_mean * gamma / std
    if conv.bias is not None:
        fused_b = fused_b + conv.bias * gamma / std
    return fused_w, fused_b


class RepConv2d(nn.Module):
    """Asymmetric multi-branch 3x3 Conv2d (3x3 + 1x3 + 3x1 + 1x1 + optional Identity)
    that folds algebraically into a single plain 3x3 Conv2d at deploy time.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        groups: int = 1,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.groups = int(groups)
        self.deploy = bool(deploy)

        if self.deploy:
            self.rbr_reparam = nn.Conv2d(
                in_channels, out_channels, kernel_size=3, padding=1, groups=groups, bias=True
            )
            self.rbr_3x3 = None
            self.rbr_1x3 = None
            self.rbr_3x1 = None
            self.rbr_1x1 = None
            self.rbr_identity = None
        else:
            self.rbr_reparam = None
            self.rbr_3x3 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, groups=groups, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.rbr_1x3 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, (1, 3), padding=(0, 1), groups=groups, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.rbr_3x1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, (3, 1), padding=(1, 0), groups=groups, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.rbr_1x1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, padding=0, groups=groups, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            self.rbr_identity = (
                nn.BatchNorm2d(in_channels) if in_channels == out_channels else None
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rbr_reparam is not None:
            return self.rbr_reparam(x)
        out = self.rbr_3x3(x) + self.rbr_1x3(x) + self.rbr_3x1(x) + self.rbr_1x1(x)
        if self.rbr_identity is not None:
            out = out + self.rbr_identity(x)
        return out

    def get_equivalent_kernel_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        k3, b3 = _fuse_conv_bn(self.rbr_3x3[0], self.rbr_3x3[1])
        k13, b13 = _fuse_conv_bn(self.rbr_1x3[0], self.rbr_1x3[1])
        k31, b31 = _fuse_conv_bn(self.rbr_3x1[0], self.rbr_3x1[1])
        k11, b11 = _fuse_conv_bn(self.rbr_1x1[0], self.rbr_1x1[1])

        k13_pad = F.pad(k13, [0, 0, 1, 1])
        k31_pad = F.pad(k31, [1, 1, 0, 0])
        k11_pad = F.pad(k11, [1, 1, 1, 1])

        kernel = k3 + k13_pad + k31_pad + k11_pad
        bias = b3 + b13 + b31 + b11

        if self.rbr_identity is not None:
            in_per_group = self.in_channels // self.groups
            id_k = torch.zeros(
                (self.in_channels, in_per_group, 3, 3),
                dtype=kernel.dtype,
                device=kernel.device,
            )
            for i in range(self.in_channels):
                id_k[i, i % in_per_group, 1, 1] = 1.0
            bn = self.rbr_identity
            std = (bn.running_var + bn.eps).sqrt()
            t = (bn.weight / std).reshape(-1, 1, 1, 1)
            kernel = kernel + id_k * t
            bias = bias + (bn.bias - bn.running_mean * bn.weight / std)
        return kernel, bias

    def switch_to_deploy(self) -> None:
        if self.rbr_reparam is not None:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        reparam = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            padding=1,
            groups=self.groups,
            bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        reparam.weight.data.copy_(kernel)
        reparam.bias.data.copy_(bias)
        self.rbr_reparam = reparam
        self.rbr_3x3 = None
        self.rbr_1x3 = None
        self.rbr_3x1 = None
        self.rbr_1x1 = None
        self.rbr_identity = None
        self.deploy = True


class RepDW1x5(nn.Module):
    """Pure-4D dilated depthwise (1, 5) + (1, 3) + (1, 1) block that fuses into one (1, 5) Conv2d."""

    def __init__(self, channels: int, dilation: int = 1, deploy: bool = False) -> None:
        super().__init__()
        self.channels = int(channels)
        self.dilation = int(dilation)
        self.deploy = bool(deploy)
        d = self.dilation

        if self.deploy:
            self.rbr_reparam = nn.Conv2d(
                channels,
                channels,
                kernel_size=(1, 5),
                padding=(0, 2 * d),
                dilation=(1, d),
                groups=channels,
                bias=True,
            )
            self.rbr_1x5 = None
            self.rbr_1x3 = None
            self.rbr_1x1 = None
        else:
            self.rbr_reparam = None
            self.rbr_1x5 = nn.Sequential(
                nn.Conv2d(
                    channels, channels, (1, 5), padding=(0, 2 * d), dilation=(1, d), groups=channels, bias=False
                ),
                nn.BatchNorm2d(channels),
            )
            self.rbr_1x3 = nn.Sequential(
                nn.Conv2d(
                    channels, channels, (1, 3), padding=(0, d), dilation=(1, d), groups=channels, bias=False
                ),
                nn.BatchNorm2d(channels),
            )
            self.rbr_1x1 = nn.Sequential(
                nn.Conv2d(channels, channels, 1, padding=0, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rbr_reparam is not None:
            return self.rbr_reparam(x)
        return self.rbr_1x5(x) + self.rbr_1x3(x) + self.rbr_1x1(x)

    def switch_to_deploy(self) -> None:
        if self.rbr_reparam is not None:
            return
        k5, b5 = _fuse_conv_bn(self.rbr_1x5[0], self.rbr_1x5[1])
        k3, b3 = _fuse_conv_bn(self.rbr_1x3[0], self.rbr_1x3[1])
        k1, b1 = _fuse_conv_bn(self.rbr_1x1[0], self.rbr_1x1[1])
        # Same dilation d means (1,3) taps {-d,0,+d} align exactly with indices [1,2,3] of (1,5)
        kernel = k5 + F.pad(k3, [1, 1, 0, 0]) + F.pad(k1, [2, 2, 0, 0])
        bias = b5 + b3 + b1
        d = self.dilation
        reparam = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=(1, 5),
            padding=(0, 2 * d),
            dilation=(1, d),
            groups=self.channels,
            bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        reparam.weight.data.copy_(kernel)
        reparam.bias.data.copy_(bias)
        self.rbr_reparam = reparam
        self.rbr_1x5 = None
        self.rbr_1x3 = None
        self.rbr_1x1 = None
        self.deploy = True


class _RepResSepSeq4D(nn.Module):
    """Pure-4D residual dilated separable sequence block [B, C, 1, T] -> [B, C, 1, T]."""

    def __init__(self, channels: int, dilation: int = 1, deploy: bool = False) -> None:
        super().__init__()
        self.dw = RepDW1x5(channels, dilation=dilation, deploy=deploy)
        self.act1 = nn.ReLU(inplace=True)
        self.pw = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw(self.act1(self.dw(x)))
        return self.act2(x + out)

    def switch_to_deploy(self) -> None:
        self.dw.switch_to_deploy()


class BorderChromaStem(nn.Module):
    """Pure-4D OpenCV-safe in-graph colorblind-invariant stem (zero Slice/InstanceNorm/Expand).

    Samples ONLY the top-2 and bottom-2 border rows via a frozen depthwise (32x1) conv,
    smooths horizontally across columns (1x15), broadcasts back via frozen ConvTranspose2d,
    and computes half-wave signed/unsigned border contrast + 3x3 micro-edge cue.
    Safe for both thin 2px HUD digits and bold 8px Summary/XP digits (zero hollowing).
    """

    def __init__(self, out_channels: int = 4) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.border_v = nn.Conv2d(3, 3, kernel_size=(32, 1), stride=1, padding=0, groups=3, bias=False)
        wv = torch.zeros(3, 1, 32, 1)
        wv[:, :, [0, 1, 30, 31], 0] = 0.25
        self.border_v.weight = nn.Parameter(wv, requires_grad=False)

        self.pool_col = nn.AvgPool2d(kernel_size=(1, 15), stride=1, padding=(0, 7))
        self.broadcast_v = nn.ConvTranspose2d(3, 3, kernel_size=(32, 1), stride=1, padding=0, groups=3, bias=False)
        wb = torch.ones(3, 1, 32, 1)
        self.broadcast_v.weight = nn.Parameter(wb, requires_grad=False)

        self.pool_3x3 = nn.AvgPool2d(kernel_size=(3, 3), stride=1, padding=(1, 1))
        self.proj = nn.Sequential(
            nn.Conv2d(15, self.out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, 32, W] in [0, 1]
        bg_row = self.pool_col(self.border_v(x))  # [B, 3, 1, W]
        bg = self.broadcast_v(bg_row)             # [B, 3, 32, W]
        p3 = self.pool_3x3(x)
        diff_bg = x - bg
        diff_p3 = x - p3
        feats = torch.cat(
            [
                x,
                F.relu(diff_bg),
                F.relu(-diff_bg),
                F.relu(diff_p3),
                F.relu(-diff_p3),
            ],
            dim=1,
        )
        return self.proj(feats)


class ConvCTCv2(nn.Module):
    """V2 Pure-4D RepConv CTC recognizer with optional BorderChromaStem & valid_crop head.

    - Supports fixed or dynamic widths (W=96 -> T=24, W=128 -> T=32).
    - `.switch_to_deploy()` folds all RepConv2d / RepDW1x5 branches into single Conv2d ops.
    - `forward_4d(x)` outputs pure 4D `(logits_4d [B, C, 1, T], valid_logit [B, 1, 1, 1])`
      with ZERO 3D ops for universal OpenCV 4.10 / 5.0 cv2.dnn + ONNX Runtime parity.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        in_channels: int = 1,
        channels: tuple[int, ...] = DEFAULT_CONV_CTC_V2_CHANNELS,
        dropout: float = 0.1,
        use_border_stem: bool = False,
        stem_channels: int = 4,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("ConvCTCv2 channels must contain exactly 4 widths")
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.channels = tuple(int(c) for c in channels)
        self.rnn_hidden = 0
        self.use_border_stem = bool(use_border_stem)
        self.stem_channels = int(stem_channels)
        self.deploy = bool(deploy)

        if self.use_border_stem:
            if self.in_channels != 3:
                raise ValueError("use_border_stem=True requires in_channels=3")
            self.stem: nn.Module = BorderChromaStem(out_channels=self.stem_channels)
            c0 = self.stem_channels
        else:
            self.stem = nn.Identity()
            c0 = self.in_channels

        c1, c2, c3, c4 = self.channels
        self.stage1 = nn.Sequential(
            RepConv2d(c0, c1, deploy=deploy),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),          # 16 x W/2
        )
        self.stage2 = nn.Sequential(
            RepConv2d(c1, c2, deploy=deploy),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),          # 8 x W/4
        )
        self.stage3 = nn.Sequential(
            RepConv2d(c2, c3, deploy=deploy),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 4 x W/4
        )
        self.stage4 = nn.Sequential(
            RepConv2d(c3, c3, groups=c3, deploy=deploy),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c4, kernel_size=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 2 x W/4
            nn.Conv2d(c4, c4, kernel_size=(2, 1), groups=c4, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),                            # 1 x W/4
        )
        self.seq1 = _RepResSepSeq4D(c4, dilation=1, deploy=deploy)
        self.seq2 = _RepResSepSeq4D(c4, dilation=2, deploy=deploy)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Conv2d(c4, self.num_classes, kernel_size=1)
        self.valid_head = nn.Sequential(
            nn.Conv2d(c4, 16, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1, bias=True),
        )

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        for mod in self.modules():
            if mod is not self and hasattr(mod, "switch_to_deploy"):
                mod.switch_to_deploy()
        self.deploy = True

    def forward_4d(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.stem(x)
        feat = self.stage4(self.stage3(self.stage2(self.stage1(feat))))
        feat = self.seq2(self.seq1(feat))                   # [B, C4, 1, T]
        # 97% stop-grad shields CTC digit prototypes while allowing 3% signal for severe clips.
        # GlobalMaxPool (F.adaptive_max_pool2d) is strictly invariant to right-zero-padding width!
        feat_v = (0.03 * feat + 0.97 * feat.detach()) if self.training else feat
        pooled = F.adaptive_max_pool2d(feat_v, (1, 1))      # [B, C4, 1, 1] -> ONNX GlobalMaxPool
        valid_logit = self.valid_head(pooled)               # [B, 1, 1, 1]
        logits_4d = self.classifier(self.dropout(feat))     # [B, num_classes, 1, T]
        return logits_4d, valid_logit

    def forward(
        self, x: torch.Tensor, *, return_valid: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        logits_4d, valid_logit = self.forward_4d(x)
        # [B, C, 1, T] -> [T, B, C] for PyTorch CTCLoss compatibility
        logits_tbc = logits_4d.squeeze(2).permute(2, 0, 1)
        if return_valid:
            return logits_tbc, valid_logit.reshape(-1)
        return logits_tbc


class ConvCTCv2OnnxWrapper(nn.Module):
    """Thin export wrapper exposing pure 4D (logits_4d, valid_logit) outputs."""

    def __init__(self, core: ConvCTCv2) -> None:
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.core.forward_4d(x)
