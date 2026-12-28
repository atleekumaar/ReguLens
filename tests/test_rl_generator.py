"""Unit tests for Phase 2 GRPO/RL DNA sequence generator."""

from __future__ import annotations

import torch

from src.design.diffusion_generator import design_cell_type_with_diffusion
from src.design.nl_designer import translate_nl_prompt_with_llm
from src.design.rl_generator import design_cell_type_with_rl
from src.models.registry import build_sequence_model


def test_rl_generator_runs_and_preserves_length():
    device = torch.device("cpu")
    oracle = build_sequence_model("lightweight_cnn", n_classes=3, seq_length=200).to(device)
    oracle.eval()

    prompt = "Design a HepG2-specific enhancer with HNF4A and ETS1 motifs, low K562 activity, around 50% GC"
    spec = translate_nl_prompt_with_llm(prompt)
    seed_seq = ("ACGT" * 50)[:200]

    res = design_cell_type_with_rl(
        oracles=[oracle],
        seed_sequence=seed_seq,
        spec=spec,
        device=device,
        seq_length=200,
        n_steps=4,
        batch_size=4,
        use_xai_reward=True,
        seed=42,
    )
    assert len(res["best_seq"]) == 200
    assert len(res["top_seqs"]) <= 5
    assert res["n_oracle_evals"] == 16
    assert 0.0 <= res["final_gc"] <= 1.0
    assert len(res["history"]) == 4


def test_diffusion_generator_runs_and_preserves_length():
    device = torch.device("cpu")
    oracle = build_sequence_model("lightweight_cnn", n_classes=3, seq_length=200).to(device)
    oracle.eval()

    prompt = "Design a HepG2-specific enhancer with HNF4A and ETS1 motifs, low K562 activity, around 50% GC"
    spec = translate_nl_prompt_with_llm(prompt)
    seed_seq = ("ACGT" * 30)[:120]  # shorter than seq_length=200 to test padding safety

    res = design_cell_type_with_diffusion(
        oracles=[oracle],
        seed_sequence=seed_seq,
        spec=spec,
        device=device,
        seq_length=200,
        n_steps=4,
        batch_size=4,
        seed=42,
    )
    assert len(res["best_seq"]) == 200
    assert len(res["top_seqs"]) <= 5
    assert res["n_oracle_evals"] == 16
    assert 0.0 <= res["final_gc"] <= 1.0
    assert len(res["history"]) == 4
