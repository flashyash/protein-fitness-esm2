"""Tests for per-assay / per-UniProt / per-category aggregation."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.eval.aggregate import (
    SUMMARY_COLUMNS,
    aggregate_folds,
    aggregate_per_assay,
    aggregate_per_category,
    aggregate_per_uniprot,
    build_summary_table,
)


def _per_assay_frame() -> pd.DataFrame:
    # Two UniProts (UP1 x2, UP2 x1); two categories (Stability x2, Activity x1).
    return aggregate_per_assay(
        [
            {
                "assay_id": "A",
                "uniprot_id": "UP1",
                "selection_type": "Stability",
                "spearman": 0.6,
                "ndcg_top_10pct": 0.8,
            },
            {
                "assay_id": "B",
                "uniprot_id": "UP1",
                "selection_type": "Stability",
                "spearman": 0.4,
                "ndcg_top_10pct": 0.6,
            },
            {
                "assay_id": "C",
                "uniprot_id": "UP2",
                "selection_type": "Activity",
                "spearman": 0.9,
                "ndcg_top_10pct": 1.0,
            },
        ]
    )


class TestAggregateFolds:
    def test_mean_of_folds(self) -> None:
        folds = [{"spearman": 0.2}, {"spearman": 0.4}, {"spearman": 0.6}]
        assert aggregate_folds(folds, "spearman") == pytest.approx(0.4)

    def test_empty_is_nan(self) -> None:
        assert math.isnan(aggregate_folds([], "spearman"))

    def test_ignores_nan(self) -> None:
        folds = [{"spearman": 0.5}, {"spearman": float("nan")}]
        assert aggregate_folds(folds, "spearman") == pytest.approx(0.5)


class TestPerAssay:
    def test_dedup(self) -> None:
        df = aggregate_per_assay(
            [
                {"assay_id": "A", "uniprot_id": "U", "selection_type": "S", "spearman": 0.5},
                {"assay_id": "A", "uniprot_id": "U", "selection_type": "S", "spearman": 0.7},
            ]
        )
        assert len(df) == 1

    def test_empty(self) -> None:
        assert aggregate_per_assay([]).empty


class TestPerUniprotAndCategory:
    def test_per_uniprot_mean(self) -> None:
        df = aggregate_per_uniprot(_per_assay_frame())
        got = df.set_index("uniprot_id")["spearman"].to_dict()
        assert got["UP1"] == pytest.approx(0.5)  # (0.6 + 0.4) / 2
        assert got["UP2"] == pytest.approx(0.9)

    def test_per_category_mean(self) -> None:
        df = aggregate_per_category(_per_assay_frame())
        got = df.set_index("selection_type")["spearman"].to_dict()
        assert got["Stability"] == pytest.approx(0.5)
        assert got["Activity"] == pytest.approx(0.9)


class TestBuildSummaryTable:
    def test_columns_and_values(self) -> None:
        row = build_summary_table(_per_assay_frame(), method="linear_probe", split_type="random")
        assert list(row.columns) == SUMMARY_COLUMNS
        assert len(row) == 1
        r = row.iloc[0]
        assert r["Method"] == "linear_probe"
        assert r["CV Split"] == "random"
        # Per-assay mean = mean(0.6, 0.4, 0.9) = 0.6333
        assert r["Per-Assay Mean Spearman"] == pytest.approx((0.6 + 0.4 + 0.9) / 3)
        # Per-UniProt mean = mean(0.5, 0.9) = 0.7
        assert r["Per-UniProt Mean"] == pytest.approx(0.7)
        # Per-category mean = mean(0.5, 0.9) = 0.7
        assert r["Per-Category Mean"] == pytest.approx(0.7)
        assert r["NDCG@10%"] == pytest.approx((0.8 + 0.6 + 1.0) / 3)

    def test_empty_is_nan_not_crash(self) -> None:
        row = build_summary_table(aggregate_per_assay([]), "zero_shot", "modulo")
        assert math.isnan(row.iloc[0]["Per-Assay Mean Spearman"])
