"""Evaluation metrics for multi-class regulatory DNA classification."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute Accuracy, Macro-F1, AUROC, AUPRC, Confusion Matrix, and per-class report."""
    n_classes = len(class_names)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    try:
        auroc_macro = float(
            roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
        )
    except ValueError:
        auroc_macro = 0.0

    auprc_per_class = {}
    for i, name in enumerate(class_names):
        if y_bin[:, i].sum() > 0:
            auprc_per_class[name] = float(
                average_precision_score(y_bin[:, i], y_prob[:, i])
            )
        else:
            auprc_per_class[name] = 0.0
    auprc_macro = float(np.mean(list(auprc_per_class.values())))

    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "auroc_macro": auroc_macro,
        "auprc_macro": auprc_macro,
        "auprc_per_class": auprc_per_class,
        "confusion_matrix": cm.tolist(),
        "per_class": {name: report[name] for name in class_names},
    }
