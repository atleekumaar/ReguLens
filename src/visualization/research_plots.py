"""Publication-ready research figures generated from verified ReguLens JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_model_efficiency_pareto(phase4_json: Path, out_path: Path) -> None:
    """Plot Test Macro-F1 & AUROC vs. Parameter Count (log-scale)."""
    data = _load_json(phase4_json)["models"]
    names = list(data.keys())
    params = [data[n]["n_params"] for n in names]
    f1s = [data[n]["test"]["macro_f1"] for n in names]
    aurocs = [data[n]["test"]["auroc_macro"] for n in names]
    vrams = [data[n]["peak_memory_mb"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)

    ax = axes[0]
    sc = ax.scatter(params, f1s, s=[v * 1.8 for v in vrams], c=["#1f77b4", "#2ca02c", "#ff7f0e"], alpha=0.85, edgecolors="black")
    for n, p, f1 in zip(names, params, f1s):
        ax.annotate(f"{n}\n({p:,})", (p, f1), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable Parameters (log scale)")
    ax.set_ylabel("Held-Out Test Macro-F1")
    ax.set_title("Accuracy vs. Parameter Budget (Bubble = Peak VRAM)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_ylim(min(f1s) - 0.02, max(f1s) + 0.03)

    ax2 = axes[1]
    x = np.arange(len(names))
    w = 0.34
    ax2.bar(x - w / 2, f1s, width=w, label="Macro-F1", color="#2ca02c")
    ax2.bar(x + w / 2, aurocs, width=w, label="AUROC (OvR)", color="#1f77b4")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=12)
    ax2.set_ylim(0.5, 0.92)
    ax2.set_ylabel("Score")
    ax2.set_title("Held-Out Chromosome Test Performance")
    ax2.legend()
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_generalization_and_calibration(
    phase6_json: Path,
    loco_json: Path,
    out_path: Path,
) -> None:
    """Plot per-chromosome Macro-F1, 3-fold LOCO-CV, and Calibration ECE."""
    p6 = _load_json(phase6_json)["models"]
    loco = _load_json(loco_json)["loco_cv"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)

    # Panel 1: Per-chromosome Macro-F1
    chroms = ["chr20", "chr21", "chrX", "chrY"]
    x = np.arange(len(chroms))
    w = 0.25
    for idx, (m_name, color) in enumerate(
        [("scgram_cnn", "#1f77b4"), ("lightweight_cnn", "#2ca02c"), ("hybrid_transformer", "#ff7f0e")]
    ):
        vals = [p6[m_name]["per_chromosome"][c]["macro_f1"] for c in chroms]
        axes[0].bar(x + (idx - 1) * w, vals, width=w, label=m_name, color=color)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(chroms)
    axes[0].set_ylim(0.0, 0.8)
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_title("Unseen Chromosome Generalization")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Panel 2: 3-Fold LOCO-CV
    folds = list(loco["folds"].keys())
    f1s = [loco["folds"][k]["test_macro_f1"] for k in folds]
    axes[1].bar(folds, f1s, color="#2ca02c", alpha=0.85)
    axes[1].axhline(loco["mean_macro_f1"], color="black", linestyle="--", label=f"Mean={loco['mean_macro_f1']:.4f}")
    axes[1].set_ylim(0.55, 0.75)
    axes[1].set_ylabel("Test Macro-F1")
    axes[1].set_title("3-Fold LOCO-CV (lightweight_cnn)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    # Panel 3: Calibration ECE before vs after temperature scaling
    m_names = ["scgram_cnn", "lightweight_cnn", "hybrid_transformer"]
    ece_b = [p6[m]["test_ece_before"] for m in m_names]
    ece_a = [p6[m]["test_ece_after"] for m in m_names]
    xm = np.arange(len(m_names))
    axes[2].bar(xm - 0.18, ece_b, width=0.35, label="Before Temp Scaling", color="#d62728")
    axes[2].bar(xm + 0.18, ece_a, width=0.35, label="After Temp Scaling", color="#1f77b4")
    axes[2].set_xticks(xm)
    axes[2].set_xticklabels(m_names, rotation=12)
    axes[2].set_ylabel("Expected Calibration Error (lower is better)")
    axes[2].set_title("Validation-Fitted Calibration")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cross_model_motif_enrichment(xai_json: Path, out_path: Path) -> None:
    """Plot class-specific JASPAR motif hypothesis counts for lightweight_cnn & hybrid_transformer."""
    data = _load_json(xai_json)["class_motif_counts"]
    motifs = ["SP1 (GC-box)", "ETS1", "AP-1 (FOS::JUN)", "YY1", "TBP (TATA-box)", "NRF1"]
    classes = ["background", "promoter", "enhancer"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160, sharey=True)
    for ax, m_name in zip(axes, ["lightweight_cnn", "hybrid_transformer"]):
        mat = np.zeros((len(classes), len(motifs)), dtype=np.int32)
        for i, cls in enumerate(classes):
            for j, mot in enumerate(motifs):
                mat[i, j] = int(data[m_name][cls].get(mot, 0))
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(np.arange(len(motifs)))
        ax.set_xticklabels(motifs, rotation=25, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(classes)))
        ax.set_yticklabels(classes)
        ax.set_title(f"{m_name}: Top Motif Hypotheses")
        for i in range(len(classes)):
            for j in range(len(motifs)):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Count in Top-2 IG Windows")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
