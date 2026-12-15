"""Unit tests for Phase 6 generalization and calibration."""

from __future__ import annotations

import numpy as np

from src.evaluation.generalization import (
    apply_temperature_scaling,
    expected_calibration_error,
    fit_temperature_scaling,
    get_loco_fold_split,
    per_chromosome_metrics,
)


def test_loco_fold_split_disjoint():
    tr, va, te = get_loco_fold_split(0)
    assert set(tr).isdisjoint(set(va))
    assert set(tr).isdisjoint(set(te))
    assert set(va).isdisjoint(set(te))


def test_temperature_scaling_and_per_chrom():
    rng = np.random.default_rng(42)
    val_labels = rng.integers(0, 3, size=60)
    val_probs = rng.dirichlet([1.0, 1.0, 1.0], size=60)
    temp = fit_temperature_scaling(val_probs, val_labels)
    assert 0.2 <= temp <= 5.0

    cal_probs = apply_temperature_scaling(val_probs, temp)
    assert np.allclose(cal_probs.sum(axis=1), 1.0, atol=1e-5)

    ece = expected_calibration_error(cal_probs, val_labels)
    assert 0.0 <= ece <= 1.0

    chroms = np.array(["chr20"] * 30 + ["chr21"] * 30)
    by_chr = per_chromosome_metrics(cal_probs, val_labels, chroms)
    assert "chr20" in by_chr and "chr21" in by_chr
