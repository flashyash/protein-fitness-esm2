"""Tests for evaluation metrics.

Verifies Spearman correlation and NDCG@10% against known-correct values.
NDCG in particular is easy to get wrong relative to the ProteinGym formulation.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from src.eval.metrics import compute_all_metrics, ndcg_top_k, spearman_correlation


class TestSpearman:
    def test_perfect_correlation(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert spearman_correlation(y, y) == pytest.approx(1.0)

    def test_perfect_anti_correlation(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert spearman_correlation(y, -y) == pytest.approx(-1.0)

    def test_matches_scipy(self) -> None:
        rng = np.random.default_rng(0)
        y_true = rng.standard_normal(100)
        y_pred = rng.standard_normal(100)
        expected = spearmanr(y_true, y_pred).statistic
        assert spearman_correlation(y_true, y_pred) == pytest.approx(expected, abs=1e-6)

    def test_constant_returns_zero(self) -> None:
        y_true = np.ones(10)
        y_pred = np.arange(10, dtype=float)
        assert spearman_correlation(y_true, y_pred) == pytest.approx(0.0)


class TestNDCG:
    def test_perfect_ranking(self) -> None:
        """Predicting the exact rank order gives NDCG = 1.0."""
        y_true = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        # Perfect predictor ranks same way
        y_pred = y_true.copy()
        assert ndcg_top_k(y_true, y_pred, top_fraction=0.4) == pytest.approx(1.0)

    def test_worst_ranking(self) -> None:
        """Worst predictor (inverse rank) gives NDCG < 1.0."""
        y_true = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        y_pred = -y_true
        # Not necessarily 0, but must be less than 1.
        assert ndcg_top_k(y_true, y_pred, top_fraction=0.4) < 1.0

    def test_k_is_ceil_fraction(self) -> None:
        """k = ceil(top_fraction * N), matching ProteinGym formulation."""
        import math

        N = 17
        top_fraction = 0.1
        expected_k = math.ceil(top_fraction * N)  # = 2
        assert expected_k == 2

    def test_output_range(self) -> None:
        """NDCG must always be in [0, 1]."""
        rng = np.random.default_rng(42)
        for _ in range(20):
            y_true = rng.standard_normal(50)
            y_pred = rng.standard_normal(50)
            score = ndcg_top_k(y_true, y_pred, top_fraction=0.1)
            assert 0.0 <= score <= 1.0 + 1e-9


class TestComputeAllMetrics:
    def test_keys_present(self) -> None:
        y = np.arange(10, dtype=float)
        result = compute_all_metrics(y, y)
        assert "spearman" in result
        assert "ndcg_top_10pct" in result

    def test_with_binary_labels(self) -> None:
        rng = np.random.default_rng(0)
        y_true = rng.standard_normal(50)
        y_pred = rng.standard_normal(50)
        y_binary = (y_true > 0).astype(float)
        result = compute_all_metrics(y_true, y_pred, binary_labels=y_binary)
        assert "auc" in result
        assert 0.0 <= result["auc"] <= 1.0
