"""Statistical significance (Bootstrap 95% CI, McNemar's test) and XAI sanity check."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explainability.attributions import integrated_gradients, nucleotide_importance_scores
from src.models.registry import build_sequence_model
from src.preprocessing.sequence import one_hot_encode
from src.utils.device import resolve_device, set_seed


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    """Compute bootstrap 95% CIs for Test Macro-F1 and OvR Macro-AUROC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_pred = y_prob.argmax(axis=1)
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    f1s, aurocs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1s.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
        aurocs.append(roc_auc_score(y_bin[idx], y_prob[idx], multi_class="ovr", average="macro"))
    return {
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
        "auroc_mean": round(float(np.mean(aurocs)), 4),
        "auroc_ci95": [round(float(np.percentile(aurocs, 2.5)), 4), round(float(np.percentile(aurocs, 97.5)), 4)],
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact two-sided McNemar's test comparing correctness of two models."""
    ok_a = pred_a == y_true
    ok_b = pred_b == y_true
    n01 = int(np.sum((~ok_a) & ok_b))
    n10 = int(np.sum(ok_a & (~ok_b)))
    n_disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    return {"a_only_correct": n10, "b_only_correct": n01, "p_value": round(p_val, 6)}


def xai_weight_randomization_check(
    ckpt_path: Path,
    test_npz_path: Path,
    device: torch.device,
    n_samples: int = 20,
) -> dict:
    """Compare IG attributions between trained and weight-randomized lightweight_cnn."""
    trained = build_sequence_model("lightweight_cnn", n_classes=3, seq_length=300).to(device)
    st = torch.load(ckpt_path, map_location=device, weights_only=True)
    trained.load_state_dict(st["model_state_dict"])
    trained.eval()

    randomized = build_sequence_model("lightweight_cnn", n_classes=3, seq_length=300).to(device)
    randomized.eval()

    d = np.load(test_npz_path, allow_pickle=True)
    seqs = [str(s) for s in d["sequences"][:n_samples]]

    corrs = []
    for seq in seqs:
        x = torch.from_numpy(one_hot_encode(seq, 300)).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = int(trained(x).argmax(dim=1).item())
        a1 = nucleotide_importance_scores(integrated_gradients(trained, x, pred, steps=16)[0])
        a2 = nucleotide_importance_scores(integrated_gradients(randomized, x, pred, steps=16)[0])
        a1c, a2c = a1 - a1.mean(), a2 - a2.mean()
        denom = float(np.linalg.norm(a1c) * np.linalg.norm(a2c))
        corrs.append(float(np.dot(a1c, a2c) / denom) if denom > 1e-8 else 0.0)

    return {
        "n_samples": n_samples,
        "mean_pearson_r_trained_vs_random": round(float(np.mean(corrs)), 4),
        "std_pearson_r": round(float(np.std(corrs)), 4),
        "passed_sanity_check": bool(abs(float(np.mean(corrs))) < 0.15),
    }


def main() -> None:
    set_seed(42)
    device = resolve_device({"environment": "local", "device": "cpu", "allow_cuda": False})
    kaggle_root = ROOT / "results" / "kaggle_run" / "ReguLens"
    ckpt_root = kaggle_root / "results" / "checkpoints" / "kaggle_gpu"

    models = ["scgram_cnn", "lightweight_cnn", "hybrid_transformer"]
    preds = {}
    cis = {}
    y_true = None
    for m in models:
        p = np.load(ckpt_root / m / "preds.npz")
        y_true = p["test_labels"]
        preds[m] = p["test_prob"]
        cis[m] = bootstrap_ci(y_true, p["test_prob"])

    assert y_true is not None
    pairwise = {
        "hybrid_vs_scgram": mcnemar_test(y_true, preds["hybrid_transformer"].argmax(1), preds["scgram_cnn"].argmax(1)),
        "hybrid_vs_lightweight": mcnemar_test(y_true, preds["hybrid_transformer"].argmax(1), preds["lightweight_cnn"].argmax(1)),
        "scgram_vs_lightweight": mcnemar_test(y_true, preds["scgram_cnn"].argmax(1), preds["lightweight_cnn"].argmax(1)),
    }

    sanity = xai_weight_randomization_check(
        ckpt_root / "lightweight_cnn" / "best.pt",
        kaggle_root / "data" / "processed" / "test.npz",
        device=device,
        n_samples=20,
    )

    out = {"bootstrap_ci": cis, "mcnemar_tests": pairwise, "xai_randomization_sanity": sanity}
    out_path = ROOT / "results" / "stats_and_sanity.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
