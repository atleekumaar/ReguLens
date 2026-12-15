"""Unit tests for Phase 5 explainability, motif extraction, JASPAR matching, and logos."""

from __future__ import annotations

import numpy as np
import torch

from src.explainability.attributions import (
    explain_sequence,
    in_silico_mutagenesis,
    integrated_gradients,
    saliency_input_x_grad,
)
from src.models.registry import build_sequence_model
from src.motifs.jaspar import extract_important_regions, match_subsequence_to_jaspar
from src.preprocessing.sequence import one_hot_encode
from src.visualization.logos import plot_attribution_logo


def test_attributions_and_ism_shapes():
    model = build_sequence_model("lightweight_cnn", n_classes=3, seq_length=64)
    seq = ("TATAAAAGGGCGG" * 5)[:64]
    x = torch.from_numpy(one_hot_encode(seq, 64)).unsqueeze(0)

    ig = integrated_gradients(model, x, target_class=1, steps=8)
    sal = saliency_input_x_grad(model, x, target_class=1)
    ism = in_silico_mutagenesis(model, x, target_class=1, batch_size=32)

    assert ig.shape == (1, 64, 4)
    assert sal.shape == (1, 64, 4)
    assert ism.shape == (64, 4)

    exp = explain_sequence(model, x, target_class=1, ig_steps=8, run_ism=True)
    assert exp["ig_pos"].shape == (64,)
    assert exp["ism_max_drop"].shape == (64,)


def test_motif_extraction_and_jaspar_matching():
    seq = "A" * 20 + "TATATAAA" + "C" * 20
    scores = np.zeros(len(seq), dtype=np.float32)
    scores[20:28] = 1.5
    regions = extract_important_regions(seq, scores, window=8, top_k=2)
    assert len(regions) >= 1
    assert regions[0]["subsequence"] == "TATATAAA"

    matches = match_subsequence_to_jaspar(regions[0]["subsequence"], top_n=2)
    assert len(matches) == 2
    assert matches[0]["tf_name"] == "TBP (TATA-box)"
    assert matches[0]["pearson_r"] > 0.7


def test_plot_attribution_logo(tmp_path):
    attr = np.random.randn(20, 4).astype(np.float32)
    out = tmp_path / "logo.png"
    plot_attribution_logo(attr, title="Test Logo", save_path=out)
    assert out.exists()
