from __future__ import annotations

import torch
from torch import nn

from .charset import NUM_CLASSES

DEFAULT_CHANNELS: tuple[int, ...] = (24, 56, 96, 80, 80)


class CRNN(nn.Module):
    """Compact two-channel CNN + BiGRU backbone with a CTC output head.

    Input:  [B, 2, 32, 96]
            channel 0 = grayscale
            channel 1 = per-pixel brightest RGB channel
    Output: [T, B, num_classes] raw logits. For 32x96 input, T=24.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        in_channels: int = 2,
        channels: tuple[int, ...] = DEFAULT_CHANNELS,
        rnn_hidden: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(channels) != 5:
            raise ValueError("channels must contain exactly 5 convolution widths")
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.channels = tuple(int(c) for c in channels)
        self.rnn_hidden = int(rnn_hidden)

        def block(input_channels: int, output_channels: int, pool) -> list[nn.Module]:
            layers: list[nn.Module] = [
                nn.Conv2d(
                    input_channels,
                    output_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            ]
            if pool is not None:
                layers.append(nn.MaxPool2d(kernel_size=pool, stride=pool))
            return layers

        c1, c2, c3, c4, c5 = self.channels
        self.cnn = nn.Sequential(
            *block(in_channels, c1, 2),          # H/2, W/2
            *block(c1, c2, 2),                  # H/4, W/4
            *block(c2, c3, (2, 1)),              # H/8, W/4
            *block(c3, c4, (2, 1)),              # H/16, W/4
            *block(c4, c5, None),                # H/16, W/4
        )
        self.rnn = nn.GRU(
            input_size=c5,
            hidden_size=self.rnn_hidden,
            num_layers=1,
            bidirectional=True,
            batch_first=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.rnn_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x)  # [B, C, H', T]
        features = features.mean(dim=2, keepdim=True)  # collapse height
        features = features.squeeze(2).permute(2, 0, 1)  # [T, B, C]
        sequence, _ = self.rnn(features)  # [T, B, 2*hidden]
        sequence = self.dropout(sequence)
        return self.classifier(sequence)  # [T, B, num_classes]


def build_crnn(num_classes: int = NUM_CLASSES, **kwargs) -> CRNN:
    return CRNN(num_classes=num_classes, **kwargs)
