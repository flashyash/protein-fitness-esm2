"""Aggregate per-fold metrics to per-assay, per-UniProt, and per-category summaries.

ProteinGym reports results three ways (per the original paper):
  1. Per-assay: one row per DMS study.
  2. Per-UniProt: average across assays sharing a UniProt ID, preventing
     over-represented proteins from dominating the aggregate.
  3. Per-category: mean within each functional category, then mean across
     categories (equal weight to Stability, Activity, Binding, Expression,
     OrganismalFitness).

Every aggregation is a plain mean of already-computed per-group metrics, so the
functions here are deterministic and model-agnostic — they consume metric frames
produced by the run scripts and emit summary frames for the final results table.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Human-readable column names for the final summary table.
SUMMARY_COLUMNS = [
    "Method",
    "CV Split",
    "Per-Assay Mean Spearman",
    "Per-UniProt Mean",
    "Per-Category Mean",
    "NDCG@10%",
]


def aggregate_folds(
    fold_results: list[dict[str, float]],
    metric: str = "spearman",
) -> float:
    """Average a metric across CV folds for one assay.

    Args:
        fold_results: List of per-fold metric dicts, one per fold.
        metric: Which metric key to aggregate.

    Returns:
        Mean of the metric across folds (``float('nan')`` if there are none).
    """
    values = [r[metric] for r in fold_results if metric in r and pd.notna(r[metric])]
    if not values:
        return float("nan")
    return float(sum(values) / len(values))


def aggregate_per_assay(results: list[dict]) -> pd.DataFrame:
    """Collect per-assay mean metrics into a summary DataFrame.

    Args:
        results: List of dicts, each with keys ``assay_id``, ``uniprot_id``,
            ``selection_type``, and per-metric values (``spearman``,
            ``ndcg_top_10pct``, ...). One dict per assay (already fold-averaged).

    Returns:
        DataFrame with one row per assay, deduplicated on ``assay_id``.
    """
    if not results:
        return pd.DataFrame(columns=["assay_id", "uniprot_id", "selection_type"])
    df = pd.DataFrame(results)
    return df.drop_duplicates("assay_id").reset_index(drop=True)


def _metric_columns(per_assay_df: pd.DataFrame) -> list[str]:
    """Numeric metric columns (everything that isn't an identifier)."""
    id_cols = {"assay_id", "uniprot_id", "selection_type", "n_mutations"}
    return [
        c
        for c in per_assay_df.columns
        if c not in id_cols and pd.api.types.is_numeric_dtype(per_assay_df[c])
    ]


def aggregate_per_uniprot(per_assay_df: pd.DataFrame) -> pd.DataFrame:
    """Average per-assay metrics within each UniProt group.

    Args:
        per_assay_df: Output of :func:`aggregate_per_assay`.

    Returns:
        DataFrame with one row per UniProt ID, metrics averaged across assays.
    """
    if per_assay_df.empty:
        return per_assay_df.copy()
    metrics = _metric_columns(per_assay_df)
    return per_assay_df.groupby("uniprot_id", as_index=False)[metrics].mean()


def aggregate_per_category(per_assay_df: pd.DataFrame) -> pd.DataFrame:
    """Average per-assay metrics within each functional category.

    Args:
        per_assay_df: Output of :func:`aggregate_per_assay`.

    Returns:
        DataFrame with one row per ``selection_type``.
    """
    if per_assay_df.empty:
        return per_assay_df.copy()
    metrics = _metric_columns(per_assay_df)
    return per_assay_df.groupby("selection_type", as_index=False)[metrics].mean()


def build_summary_table(
    per_assay_df: pd.DataFrame,
    method: str,
    split_type: str,
) -> pd.DataFrame:
    """Build the final results-table row for one (method, split_type) combination.

    Computes per-assay mean, per-UniProt mean (mean of the per-UniProt means),
    and per-category mean (mean of the per-category means) for Spearman, plus the
    per-assay mean NDCG@10%.

    Args:
        per_assay_df: Output of :func:`aggregate_per_assay`.
        method: Model name (e.g. ``zero_shot``, ``linear_probe``, ``lora``).
        split_type: CV scheme (e.g. ``random``, ``modulo``, ``contiguous``).

    Returns:
        Single-row DataFrame with columns :data:`SUMMARY_COLUMNS`.
    """
    ndcg_col = "ndcg_top_10pct"

    def _safe_mean(series: pd.Series) -> float:
        return float(series.mean()) if len(series) else float("nan")

    per_uniprot = aggregate_per_uniprot(per_assay_df)
    per_category = aggregate_per_category(per_assay_df)

    row = {
        "Method": method,
        "CV Split": split_type,
        "Per-Assay Mean Spearman": _safe_mean(per_assay_df.get("spearman", pd.Series(dtype=float))),
        "Per-UniProt Mean": _safe_mean(per_uniprot.get("spearman", pd.Series(dtype=float))),
        "Per-Category Mean": _safe_mean(per_category.get("spearman", pd.Series(dtype=float))),
        "NDCG@10%": _safe_mean(per_assay_df.get(ndcg_col, pd.Series(dtype=float))),
    }
    return pd.DataFrame([row], columns=SUMMARY_COLUMNS)
