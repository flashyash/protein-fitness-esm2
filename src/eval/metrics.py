"""Evaluation metrics for protein fitness prediction.

Spearman, NDCG@10%, and AUC — the three metrics ProteinGym reports for the
supervised DMS substitution benchmark. NDCG is implemented from scratch to
match ProteinGym's formulation; sklearn's ``ndcg_score`` uses a different
gain/normalization convention and does not agree with the published numbers.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import spearmanr

NDCG_KEY = "ndcg_top_10pct"


def spearman_correlation(y_true, y_pred) -> float:
    """Spearman rank correlation between predicted and experimental fitness.

    Args:
        y_true: Experimental fitness values, shape ``[N]``.
        y_pred: Predicted fitness scores, shape ``[N]``.

    Returns:
        Spearman rho in ``[-1, 1]``. Returns ``0.0`` if either input is constant
        (rho is undefined there; ``0.0`` is the conventional degenerate value).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0 or np.ptp(y_true) == 0 or np.ptp(y_pred) == 0:
        return 0.0
    rho = spearmanr(y_true, y_pred).statistic
    return float(rho) if np.isfinite(rho) else 0.0


def ndcg_top_k(y_true, y_pred, top_fraction: float = 0.1) -> float:
    """Normalized Discounted Cumulative Gain over the top-``k`` predictions.

    Follows the ProteinGym formulation (Notin et al. 2023, "ProteinGym: Large-Scale
    Benchmarks for Protein Fitness Prediction and Design"): relevance is the raw
    experimental fitness ``y_true`` (real-valued, not binary), ``k = ceil(f * N)``,
    and discounting uses ``log2(rank + 1)`` with 1-indexed ranks::

        DCG  = sum_{r=1..k} y_true[order_pred[r]] / log2(r + 1)
        IDCG = sum_{r=1..k} y_true[order_true[r]] / log2(r + 1)
        NDCG = DCG / IDCG

    where ``order_pred`` sorts by predicted score (desc) and ``order_true`` sorts
    by true fitness (desc).

    Args:
        y_true: Experimental fitness values, shape ``[N]``.
        y_pred: Predicted fitness scores, shape ``[N]``.
        top_fraction: Fraction of the ranked list to score (default top 10%).

    Returns:
        NDCG in ``[0, 1]``; ``0.0`` when the ideal DCG is 0.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = y_true.size
    if n == 0:
        return 0.0

    k = math.ceil(top_fraction * n)
    k = max(1, min(k, n))

    # Gains must be non-negative for NDCG to be well behaved; DMS scores can be
    # negative, so shift both DCG and IDCG by the same minimum (order-preserving).
    shift = min(0.0, float(y_true.min()))
    gains = y_true - shift

    def _dcg(order: np.ndarray) -> float:
        top = order[:k]
        discounts = np.log2(np.arange(2, k + 2))  # log2(rank + 1), rank = 1..k
        return float(np.sum(gains[top] / discounts))

    pred_order = np.argsort(-y_pred, kind="stable")
    ideal_order = np.argsort(-gains, kind="stable")

    idcg = _dcg(ideal_order)
    if idcg == 0:
        return 0.0
    return _dcg(pred_order) / idcg


def auc_binary(y_true, y_pred) -> float:
    """Area under the ROC curve for assays with binary clinical labels.

    Args:
        y_true: Binary labels (0/1), shape ``[N]``.
        y_pred: Predicted fitness scores, shape ``[N]``.

    Returns:
        ROC AUC in ``[0, 1]``, or ``float('nan')`` when only one class is present.
    """
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred, dtype=float)
    if np.unique(y_true[~pd_isna(y_true)]).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_pred))


def pd_isna(arr: np.ndarray) -> np.ndarray:
    """NaN mask that tolerates non-float dtypes (labels may be ints/objects)."""
    try:
        return np.isnan(arr.astype(float))
    except (TypeError, ValueError):
        return np.array([x is None for x in arr])


def compute_all_metrics(y_true, y_pred, binary_labels=None) -> dict[str, float]:
    """Compute all applicable metrics for a single assay/fold.

    Args:
        y_true: Experimental fitness values.
        y_pred: Predicted fitness scores.
        binary_labels: Optional binary labels; when provided, AUC is included.

    Returns:
        Dict with keys ``spearman`` and ``ndcg_top_10pct`` (the NDCG key), plus
        ``auc`` when ``binary_labels`` is given.
    """
    metrics = {
        "spearman": spearman_correlation(y_true, y_pred),
        NDCG_KEY: ndcg_top_k(y_true, y_pred, top_fraction=0.1),
    }
    if binary_labels is not None:
        metrics["auc"] = auc_binary(binary_labels, y_pred)
    return metrics
