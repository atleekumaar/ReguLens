"""Sequence logo and nucleotide attribution visualization."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_BASE_COLORS = {"A": "#2ca02c", "C": "#1f77b4", "G": "#ff7f0e", "T": "#d62728"}


def plot_attribution_logo(
    attr_matrix: np.ndarray,
    title: str = "Nucleotide Attribution Logo",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render a sequence attribution logo of shape (L, 4) ordered (A, C, G, T).

    Uses `logomaker` if installed, otherwise falls back to a clean matplotlib
    bar/letter representation so visualization works in minimal environments.
    """
    if attr_matrix.ndim == 3:
        attr_matrix = attr_matrix[0]

    df = pd.DataFrame(attr_matrix, columns=["A", "C", "G", "T"])
    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.16), 2.8), dpi=140)

    try:
        import logomaker

        logomaker.Logo(df, ax=ax, color_scheme="classic", flip_below=False)
    except ImportError:
        x = np.arange(len(df))
        vals = df.values
        pos = vals.sum(axis=1)
        dominant = np.argmax(np.abs(vals), axis=1)
        bases = ["A", "C", "G", "T"]
        colors = [_BASE_COLORS[bases[i]] for i in dominant]
        ax.bar(x, pos, color=colors, width=0.8)
        ax.axhline(0.0, color="black", linewidth=0.8)

    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Nucleotide Position")
    ax.set_ylabel("Attribution")
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig
