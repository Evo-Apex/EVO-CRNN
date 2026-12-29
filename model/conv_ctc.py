from __future__ import annotations

import torch
from torch import nn

from .charset import NUM_CLASSES

DEFAULT_CONV_CTC_CHANNELS: tuple[int, ...] = (24, 48, 80, 96)


class _ResSepConv1d(nn.Module):
    """Residual depthwise-separable 1D sequence block replacing sequential RNN steps."""

    def __init__(self, channels: int, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ConvCTC(nn.Module):
    """Ultra-lightweight pure-CNN + 1D-Conv CTC recognizer (zero RNN loop).

    Designed for single-core CPU ONNX Runtime SIMD execution and <0.35 MiB FP32 size:
      - Standard 3x3 stems preserve thin 1px HUD glyph strokes
      - Depthwise-separable stage 4 + learned (2x1) vertical collapse preserves top/bottom asymmetry
      - Two residual dilated 1D-Conv blocks (RF=13 steps ~= 52px) replace BiGRU completely

    Input:  [B, C, 32, 96]
    Output: [T, B, num_classes] raw logits (T=24).
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        in_channels: int = 1,
        channels: tuple[int, ...] = DEFAULT_CONV_CTC_CHANNELS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("ConvCTC channels must contain exactly 4 widths")
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.channels = tuple(int(c) for c in channels)
        self.rnn_hidden = 0  # kept for checkpoint metadata compatibility

        c1, c2, c3, c4 = self.channels

        def std_block(cin: int, cout: int, pool) -> list[nn.Module]:
            return [
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=pool, stride=pool),
            ]

        self.cnn = nn.Sequential(
            *std_block(in_channels, c1, 2),          # 16 x 48
            *std_block(c1, c2, 2),                   # 8  x 24
            *std_block(c2, c3, (2, 1)),              # 4  x 24
            # Stage 4: depthwise-separable 3x3
            nn.Conv2d(c3, c3, kernel_size=3, padding=1, groups=c3, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c4, kernel_size=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # 2 x 24
            # Learned vertical collapse (preserves top vs bottom geometry such as 6/9 and '?')
            nn.Conv2d(c4, c4, kernel_size=(2, 1), groups=c4, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),                   # 1 x 24
        )
        self.seq = nn.Sequential(
            _ResSepConv1d(c4, kernel_size=5, dilation=1),
            _ResSepConv1d(c4, kernel_size=5, dilation=2),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Conv1d(c4, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[2] < 32:
            raise ValueError(f"ConvCTC requires input height >= 32, got {x.shape[2]}")
        feat = self.cnn(x)                   # [B, C4, H', T] (H'=1 when H=32)
        feat = feat.squeeze(2) if feat.shape[2] == 1 else feat.mean(dim=2)
        feat = self.seq(feat)                # [B, C4, T]
        feat = self.dropout(feat)
        logits = self.classifier(feat)       # [B, num_classes, T]
        return logits.permute(2, 0, 1)       # [T, B, num_classes]
