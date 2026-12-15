"""Unified model registry for ReguLens (Models A, B, and C)."""

from __future__ import annotations

import torch.nn as nn

from src.models.hybrid_transformer import SequenceOnlyHybridTransformer
from src.models.lightweight_cnn import LightweightRegCNN
from src.models.scgram_adapter import SequenceOnlyScGRAMCNN, count_parameters

MODEL_REGISTRY = {
    "scgram_cnn": SequenceOnlyScGRAMCNN,
    "lightweight_cnn": LightweightRegCNN,
    "hybrid_transformer": SequenceOnlyHybridTransformer,
}


def build_sequence_model(model_name: str, n_classes: int = 3, seq_length: int = 300) -> nn.Module:
    """Instantiate a registered sequence-only model by name."""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model {model_name!r}. Available: {sorted(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_name](n_classes=n_classes, seq_length=seq_length)


__all__ = [
    "MODEL_REGISTRY",
    "SequenceOnlyScGRAMCNN",
    "LightweightRegCNN",
    "SequenceOnlyHybridTransformer",
    "build_sequence_model",
    "count_parameters",
]
