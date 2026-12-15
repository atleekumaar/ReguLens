"""Phase 6: Chromosome-level generalization, LOCO-CV integration, and calibration.

Reuses original_scgram/evaluation/10_loco_cv_folds.py for size-balanced
chromosome-rotation folds without modifying original_scgram/.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from src.data.hf_stream import CLASS_NAMES
from src.evaluation.metrics import compute_classification_metrics


def load_scgram_loco_module():
    """Import original_scgram/evaluation/10_loco_cv_folds.py dynamically."""
    path = (
        Path(__file__).resolve().parents[2]
        / "original_scgram"
        / "evaluation"
        / "10_loco_cv_folds.py"
    )
    spec = importlib.util.spec_from_file_location("scgram_10_loco", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def get_loco_fold_split(fold: int) -> Tuple[List[str], List[str], List[str]]:
    """Return (train_chroms, val_chroms, test_chroms) for LOCO fold k."""
    mod = load_scgram_loco_module()
    return mod.fold_split(fold)


def fit_temperature_scaling(val_probs: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on validation probabilities to minimize NLL."""
    eps = 1e-7
    log_probs = np.log(np.clip(val_probs, eps, 1.0))

    def nll(temp: float) -> float:
        scaled = softmax(log_probs / temp, axis=1)
        p_true = np.clip(scaled[np.arange(len(val_labels)), val_labels], eps, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply fitted temperature T to probabilities."""
    eps = 1e-7
    log_probs = np.log(np.clip(probs, eps, 1.0))
    return softmax(log_probs / temperature, axis=1)


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) on top-class confidence."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(labels)) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def per_chromosome_metrics(
    test_probs: np.ndarray,
    test_labels: np.ndarray,
    test_chroms: np.ndarray,
) -> Dict[str, Dict[str, Any]]:
    """Compute held-out evaluation metrics broken down by chromosome."""
    out: Dict[str, Dict[str, Any]] = {}
    for chrom in sorted({str(c) for c in test_chroms}):
        mask = np.array([str(c) == chrom for c in test_chroms])
        if mask.sum() < 10:
            continue
        y_t = test_labels[mask]
        y_p = test_probs[mask]
        y_hat = y_p.argmax(axis=1)
        m = compute_classification_metrics(y_t, y_hat, y_p, CLASS_NAMES)
        out[chrom] = {
            "n_samples": int(mask.sum()),
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "auroc_macro": m["auroc_macro"],
            "auprc_macro": m["auprc_macro"],
        }
    return out
