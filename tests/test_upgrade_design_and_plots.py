"""Unit tests for constrained NL-guided DNA design and verification."""

from __future__ import annotations

import torch

from src.design.nl_designer import (
    compute_gc_fraction,
    design_sequence_with_oracle,
    parse_nl_design_prompt,
)
from src.models.registry import build_sequence_model


def test_parse_nl_design_prompt_constraints():
    spec = parse_nl_design_prompt(
        "Design an enhancer sequence with AP-1 and ETS1 motifs without promoter activity around 55% GC"
    )
    assert spec["target_class"] == "enhancer"
    assert spec["suppress_class"] == "promoter"
    assert spec["target_gc"] == 0.55
    assert "MA0099.3_AP1" in spec["requested_motifs"]
    assert "MA0098.3_ETS1" in spec["requested_motifs"]


def test_gc_fraction():
    assert compute_gc_fraction("GGCCAA") == 4 / 6


def test_design_sequence_ensemble_with_ig_verification():
    m1 = build_sequence_model("lightweight_cnn", n_classes=3, seq_length=60)
    m2 = build_sequence_model("hybrid_transformer", n_classes=3, seq_length=60)
    seed_seq = "ACGT" * 15
    res = design_sequence_with_oracle(
        model=[m1, m2],
        seed_sequence=seed_seq,
        nl_prompt="Optimize promoter with SP1 motif without enhancer activity",
        device=torch.device("cpu"),
        seq_length=60,
        temperature=[1.0, 1.0],
        n_ism_steps=2,
        candidate_positions=10,
        ig_steps=4,
    )
    assert res["n_oracle_models"] == 2
    assert len(res["designed_sequence"]) == 60
    assert "ig_verification" in res
    assert set(res["final_probs"].keys()) == {"background", "promoter", "enhancer"}
