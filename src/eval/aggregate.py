"""Aggregate per-fold metrics to per-assay, per-UniProt, and per-category summaries.

ProteinGym reports results three ways (per the original paper):
  1. Per-assay: one row per DMS study.
  2. Per-UniProt: average across assays sharing a UniProt ID, preventing
     over-represented proteins from dominating the aggregate.
  3. Per-category: mean within each functional category, then mean across
     categories (equal weight to Stability, Activity, Binding, Expression,
     OrganismalFitness).
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def aggregate_folds(
    fold_results: list[dict[str, float]],
    metric: str = "spearman",
) -> float:
    """Average a metric across CV folds for one assay.

    Args:
        fold_results: List of per-fold metric dicts, one per fold.
        metric: Which metric key to aggregate.

    Returns:
        Mean of the metric across folds.
    """
    raise NotImplementedError


def aggregate_per_assay(
    results: list[dict],
) -> pd.DataFrame:
    """Collect per-assay mean metrics into a summary DataFrame.

    Args:
        results: List of dicts, each with keys: assay_name, uniprot_id,
            category, and per-metric values (spearman, ndcg_top10, ...).

    Returns:
        DataFrame with one row per assay.
    """
    raise NotImplementedError


def aggregate_per_uniprot(
    per_assay_df: pd.DataFrame,
) -> pd.DataFrame:
    """Average per-assay metrics within each UniProt group.

    Args:
        per_assay_df: Output of aggregate_per_assay().

    Returns:
        DataFrame with one row per UniProt ID, metrics averaged across assays.
    """
    raise NotImplementedError


def aggregate_per_category(
    per_assay_df: pd.DataFrame,
) -> pd.DataFrame:
    """Average per-assay metrics within each functional category.

    Args:
        per_assay_df: Output of aggregate_per_assay().

    Returns:
        DataFrame with one row per category.
    """
    raise NotImplementedError


def build_summary_table(
    per_assay_df: pd.DataFrame,
    method: str,
    split_type: str,
) -> pd.DataFrame:
    """Build the final results table row for one (method, split_type) combination.

    Computes per-assay mean, per-UniProt mean, and per-category mean Spearman.

    Args:
        per_assay_df: Output of aggregate_per_assay().
        method: Model name (e.g. 'zero_shot', 'linear_probe', 'lora').
        split_type: CV scheme (e.g. 'random', 'modulo', 'contiguous').

    Returns:
        Single-row DataFrame with columns:
            Method, CV Split, Per-Assay Mean Spearman,
            Per-UniProt Mean, Per-Category Mean, NDCG@10%.
    """
    raise NotImplementedError
