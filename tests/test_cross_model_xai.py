"""Unit tests for cross-model XAI consistency helper."""

from __future__ import annotations

import numpy as np

from scripts.run_cross_model_xai import _pearson


def test_pearson_consistency():
    a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert np.isclose(_pearson(a, a * 2.0), 1.0)
    assert np.isclose(_pearson(a, -a), -1.0)
    assert _pearson(np.zeros(4), a) == 0.0
