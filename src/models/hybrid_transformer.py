"""Model C: Sequence-only Hybrid CNN-Transformer adapted from scGRAM's architecture."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.scgram_adapter import _SCGRAM_MOD

PositionalEncoding = _SCGRAM_MOD.PositionalEncoding


class SequenceOnlyHybridTransformer(nn.Module):
    """CNN motif stem + TransformerEncoder for sequence-only DNA classification.

    Adapts scGRAM's HybridCNNTransformer (CNN front-end -> PositionalEncoding ->
    [CLS] + TransformerEncoder) without requiring TF-footprint or tabular inputs.
    """

    def __init__(
        self,
        n_classes: int = 3,
        seq_length: int = 300,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.seq_length = seq_length
        self.n_classes = n_classes

        self.cnn_front = nn.Sequential(
            nn.Conv1d(4, d_model, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.MaxPool1d(2),  # L / 2
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.MaxPool1d(2),  # L / 4
        )

        reduced_len = max(1, seq_length // 4)
        self.pos_encoding = PositionalEncoding(d_model, max_len=reduced_len + 4)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """Args: seq of shape (B, L, 4) float32 one-hot DNA."""
        b = seq.size(0)
        x = self.cnn_front(seq.permute(0, 2, 1))  # (B, d_model, L/4)
        x = x.permute(0, 2, 1)  # (B, L/4, d_model)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        x = self.norm(x)
        return self.head(x[:, 0])
