"""Sequence-only adapter for scGRAM's RegulatoryClassifier (CNN) and FocalLoss.

Preserves original_scgram/unmodified and imports its ConvBlock / FocalLoss
definitions directly via importlib.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn


def _load_scgram_model_module():
    scgram_path = (
        Path(__file__).resolve().parents[2]
        / "original_scgram"
        / "pipeline"
        / "03_model.py"
    )
    if not scgram_path.exists():
        raise FileNotFoundError(f"Expected original scGRAM model at {scgram_path}")
    spec = importlib.util.spec_from_file_location("scgram_03_model", scgram_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_SCGRAM_MOD = _load_scgram_model_module()
FocalLoss = _SCGRAM_MOD.FocalLoss
ConvBlock = _SCGRAM_MOD.ConvBlock


class SequenceOnlyScGRAMCNN(nn.Module):
    """Sequence-only adaptation of scGRAM's RegulatoryClassifier.

    Reuses scGRAM's exact 3-layer 1D ConvBlock backbone (channels=(320, 256, 128),
    kernels=(8, 8, 4), pools=(4, 4, 4)) + global avg/max pooling, removing the
    snATAC-seq TF-footprint and tabular branches so raw DNA sequences (B, L, 4)
    can be classified into Background / Promoter / Enhancer.
    """

    def __init__(
        self,
        n_classes: int = 3,
        seq_length: int = 300,
        conv_channels: Tuple[int, ...] = (320, 256, 128),
        kernel_sizes: Tuple[int, ...] = (8, 8, 4),
        pool_sizes: Tuple[int, ...] = (4, 4, 4),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.n_classes = n_classes

        layers = []
        in_ch = 4
        for out_ch, ks, ps in zip(conv_channels, kernel_sizes, pool_sizes):
            layers.append(ConvBlock(in_ch, out_ch, ks, ps))
            in_ch = out_ch
        self.seq_conv = nn.Sequential(*layers)

        pool_dim = conv_channels[-1] * 2  # global avg + max
        self.head = nn.Sequential(
            nn.Linear(pool_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """Args: seq of shape (B, L, 4) float32 one-hot DNA."""
        x = seq.permute(0, 2, 1)  # (B, 4, L)
        x = self.seq_conv(x)
        avg_pool = x.mean(dim=2)
        max_pool = x.max(dim=2).values
        x = torch.cat([avg_pool, max_pool], dim=1)
        return self.head(x)


def count_parameters(model: nn.Module) -> int:
    """Return number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
