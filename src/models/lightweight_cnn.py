"""Model B: Lightweight 1D ResNet-style CNN for regulatory DNA sequence analysis.

Designed for low-compute environments (Kaggle CPU/GPU and local CPU inference)
with a wide motif-scanning first layer (k=15) and depthwise-separable residual
blocks to minimize parameter count while preserving motif sensitivity.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableResBlock(nn.Module):
    """Residual 1D depthwise-separable conv block with dilation support."""

    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.dw = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.pw = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dw(x)
        h = self.pw(h)
        h = self.bn(h)
        h = F.gelu(h)
        h = self.drop(h)
        return x + h


class LightweightRegCNN(nn.Module):
    """Compact 1D CNN with motif-scanning stem and dilated residual blocks."""

    def __init__(
        self,
        n_classes: int = 3,
        seq_length: int = 300,
        stem_channels: int = 96,
        stem_kernel: int = 15,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.n_classes = n_classes

        # Odd kernel (15) avoids PyTorch padding='same' even-kernel warning.
        self.stem = nn.Sequential(
            nn.Conv1d(4, stem_channels, kernel_size=stem_kernel, padding=stem_kernel // 2, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.blocks = nn.Sequential(
            DepthwiseSeparableResBlock(stem_channels, kernel_size=7, dilation=1, dropout=dropout * 0.5),
            nn.MaxPool1d(2),
            DepthwiseSeparableResBlock(stem_channels, kernel_size=7, dilation=2, dropout=dropout * 0.5),
            nn.MaxPool1d(2),
        )
        self.head = nn.Sequential(
            nn.Linear(stem_channels * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """Args: seq of shape (B, L, 4) float32 one-hot DNA."""
        x = seq.permute(0, 2, 1)  # (B, 4, L)
        x = self.stem(x)
        x = self.blocks(x)
        avg_pool = x.mean(dim=2)
        max_pool = x.max(dim=2).values
        return self.head(torch.cat([avg_pool, max_pool], dim=1))
