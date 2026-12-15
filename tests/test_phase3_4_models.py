"""Unit tests for Phase 3 & 4 models, trainer checkpointing, and resume."""

from __future__ import annotations

import numpy as np
import torch

from src.models.registry import build_sequence_model, count_parameters
from src.training.trainer import train_and_evaluate


def test_all_models_forward_and_param_budget():
    x = torch.randn((4, 300, 4), dtype=torch.float32)
    params = {}
    for name in ("scgram_cnn", "lightweight_cnn", "hybrid_transformer"):
        m = build_sequence_model(name, n_classes=3, seq_length=300)
        out = m(x)
        assert out.shape == (4, 3)
        params[name] = count_parameters(m)

    assert params["lightweight_cnn"] < params["scgram_cnn"]


def test_trainer_checkpoint_and_resume_cpu(tmp_path):
    # Create tiny synthetic .npz splits to test trainer & resume deterministically
    rng = np.random.default_rng(0)
    bases = np.array(list("ACGT"))
    for split, n in (("train", 18), ("val", 9), ("test", 9)):
        seqs = np.array(
            ["".join(rng.choice(bases, size=300)) for _ in range(n)], dtype=object
        )
        labels = np.array([i % 3 for i in range(n)], dtype=np.int64)
        np.savez_compressed(tmp_path / f"{split}.npz", sequences=seqs, labels=labels)

    cfg = {
        "seed": 42,
        "data": {"seq_length": 300},
        "training": {
            "batch_size": 6,
            "epochs": 1,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "num_workers": 0,
            "use_amp": False,
            "checkpoint_dir": str(tmp_path / "ckpts"),
        },
    }
    res1 = train_and_evaluate(
        "lightweight_cnn",
        cfg,
        torch.device("cpu"),
        tmp_path,
        epochs_override=1,
        resume=False,
    )
    assert res1["epochs"] == 1
    assert (tmp_path / "ckpts" / "lightweight_cnn" / "last.pt").exists()
    assert (tmp_path / "ckpts" / "lightweight_cnn" / "best.pt").exists()
    assert (tmp_path / "ckpts" / "lightweight_cnn" / "preds.npz").exists()

    res2 = train_and_evaluate(
        "lightweight_cnn",
        cfg,
        torch.device("cpu"),
        tmp_path,
        epochs_override=2,
        resume=True,
    )
    assert len(res2["history"]) == 2
