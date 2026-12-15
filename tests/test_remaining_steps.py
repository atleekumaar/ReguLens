"""Unit tests for BH-FDR, Fisher motif enrichment, and variant disruption helper."""

from __future__ import annotations

from collections import Counter

import numpy as np

from scripts.run_jaspar_fdr_enrichment import benjamini_hochberg, compute_fisher_fdr
from scripts.run_variant_effect_eval import _ablate_span


def test_bh_fdr_and_fisher():
    q = benjamini_hochberg([0.001, 0.04, 0.5])
    assert len(q) == 3
    assert q[0] < q[1] <= q[2] <= 1.0

    fg = Counter({"SP1": 30, "AP-1": 2})
    bg = Counter({"SP1": 3, "AP-1": 10})
    rows = compute_fisher_fdr(fg, bg, n_fg=40, n_bg=40)
    sp1 = [r for r in rows if r["tf_name"] == "SP1"][0]
    assert sp1["significant_fdr_05"] is True


def test_ablate_span_changes_only_target():
    rng = np.random.default_rng(0)
    seq = "A" * 30
    mut = _ablate_span(seq, 10, 20, rng)
    assert len(mut) == 30
    assert mut[:10] == "A" * 10
    assert mut[20:] == "A" * 10
    assert "A" not in mut[10:20]
