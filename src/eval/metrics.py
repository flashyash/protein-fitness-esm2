"""Evaluation metrics for protein fitness prediction.

All metrics are implemented from scratch to match the ProteinGym formulation.
Do not use sklearn's NDCG — it does not match ProteinGym's definition.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def spearman_correlation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Spearman rank correlation between predicted and experimental fitness.

    Args:
        y_true: Experimental fitness values, shape [N].
        y_pred: Predicted fitness scores, shape [N].

    Returns:
        Spearman rho in [-1, 1]. Returns 0.0 if the inputs are constant.
    """
    raise NotImplementedError


def ndcg_top_k(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_fraction: float = 0.1,
) -> float:
    """Normalized Discounted Cumulative Gain at top_fraction of the ranked list.

    Matches the ProteinGym formulation: k = ceil(top_fraction * N).
    Relevance = experimental fitness values (real-valued, not binary).

    Args:
        y_true: Experimental fitness values, shape [N].
        y_pred: Predicted fitness scores, shape [N].
        top_fraction: Fraction of mutations to consider (default: top 10%).

    Returns:
        NDCG@(top_fraction * N) in [0, 1].
    """
    raise NotImplementedError


def auc_binary(
    y_true_binary: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Area under the ROC curve for assays with binary clinical labels.

    Args:
        y_true_binary: Binary labels (0/1), shape [N].
        y_pred: Predicted fitness scores, shape [N].

    Returns:
        AUC in [0, 1].
    """
    raise NotImplementedError


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_true_binary: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute all metrics for a single assay fold.

    Args:
        y_true: Experimental fitness values.
        y_pred: Predicted fitness scores.
        y_true_binary: Optional binary labels for AUC computation.

    Returns:
        Dict with keys: spearman, ndcg_top10, and optionally auc.
    """
    raise NotImplementedError
