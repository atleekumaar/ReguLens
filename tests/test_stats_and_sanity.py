"""Unit tests for statistical tests and dinucleotide JSD realism metric."""

from __future__ import annotations

import numpy as np

from scripts.run_stats_and_xai_sanity import mcnemar_test
from src.design.nl_designer import dinucleotide_jsd


def test_mcnemar_and_dinucleotide_jsd():
    y = np.array([0, 1, 2, 0, 1, 2])
    a = np.array([0, 1, 2, 0, 1, 0])
    b = np.array([0, 1, 2, 0, 0, 0])
    res = mcnemar_test(y, a, b)
    assert res["a_only_correct"] == 1
    assert res["b_only_correct"] == 0
    assert 0.0 <= res["p_value"] <= 1.0

    assert dinucleotide_jsd("ACGTACGT", "ACGTACGT") < 1e-6
    assert dinucleotide_jsd("AAAAAAAA", "GCGCGCGC") > 0.3
