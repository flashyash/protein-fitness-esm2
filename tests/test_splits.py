"""Tests for train/test split correctness.

Non-negotiable principle #1: no silent leakage.
These tests assert the three key properties of ProteinGym CV splits:
  1. No mutation appears in both train and test for any fold.
  2. Fold sizes are within expected tolerance (20% ± 5% for 5-fold).
  3. Contiguous splits have contiguous test positions.

Run with: pytest tests/test_splits.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.splits import FoldSplit, SplitType, get_fold_split, iter_folds


def make_synthetic_mutations(n: int, seq_len: int, seed: int = 0) -> pd.DataFrame:
    """Generate a synthetic mutations DataFrame for testing.

    Args:
        n: Number of mutations.
        seq_len: Protein sequence length.
        seed: Random seed.

    Returns:
        DataFrame with columns [mutant, position, DMS_score].
    """
    rng = np.random.default_rng(seed)
    positions = rng.integers(0, seq_len, size=n)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    wt_aas = [aas[i % 20] for i in range(n)]
    mt_aas = [aas[(i + 1) % 20] for i in range(n)]
    mutants = [f"{wt}{pos + 1}{mt}" for wt, pos, mt in zip(wt_aas, positions, mt_aas)]
    scores = rng.standard_normal(n)
    return pd.DataFrame({"mutant": mutants, "position": positions, "DMS_score": scores})


def make_random_fold_assignments(n: int, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Generate random fold assignments for testing get_fold_split."""
    rng = np.random.default_rng(seed)
    mutations = [f"A{i + 1}G" for i in range(n)]
    folds = rng.integers(0, n_folds, size=n)
    return pd.DataFrame({"mutant": mutations, "fold": folds})


def make_contiguous_fold_assignments(
    mutations: pd.DataFrame, n_folds: int = 5
) -> pd.DataFrame:
    """Generate contiguous fold assignments based on position."""
    sorted_positions = np.sort(mutations["position"].unique())
    n_pos = len(sorted_positions)
    block_size = int(np.ceil(n_pos / n_folds))
    pos_to_fold = {pos: min(i // block_size, n_folds - 1) for i, pos in enumerate(sorted_positions)}
    folds = mutations["position"].map(pos_to_fold).values
    return pd.DataFrame({"mutant": mutations["mutant"], "fold": folds})


class TestNoLeakage:
    """Assert no mutation appears in both train and test for any fold."""

    def test_no_overlap_random(self) -> None:
        """Random splits must have zero overlap between train and test."""
        n = 500
        mutations = make_synthetic_mutations(n, seq_len=100)
        fold_assignments = make_random_fold_assignments(n)
        # Align mutant columns
        mutations = mutations.copy()
        mutations["mutant"] = fold_assignments["mutant"]

        folds = iter_folds(mutations, fold_assignments, SplitType.RANDOM)
        for fold in folds:
            train_mutants = set(fold.train["mutant"])
            test_mutants = set(fold.test["mutant"])
            assert len(train_mutants & test_mutants) == 0, (
                f"Fold {fold.fold_idx}: {len(train_mutants & test_mutants)} "
                f"mutations appear in both train and test."
            )

    def test_no_overlap_contiguous(self) -> None:
        """Contiguous splits must also have zero mutation overlap."""
        mutations = make_synthetic_mutations(300, seq_len=100)
        fold_assignments = make_contiguous_fold_assignments(mutations)

        folds = iter_folds(mutations, fold_assignments, SplitType.CONTIGUOUS)
        for fold in folds:
            train_mutants = set(fold.train["mutant"])
            test_mutants = set(fold.test["mutant"])
            assert len(train_mutants & test_mutants) == 0


class TestFoldSizes:
    """Assert fold sizes are within expected tolerance."""

    def test_fold_sizes_approx_equal(self) -> None:
        """Each fold should be roughly 20% of total mutations."""
        n = 1000
        mutations = make_synthetic_mutations(n, seq_len=200)
        fold_assignments = make_random_fold_assignments(n)
        mutations["mutant"] = fold_assignments["mutant"]

        folds = iter_folds(mutations, fold_assignments, SplitType.RANDOM)
        expected_test_size = n / 5
        tolerance = 0.05 * n  # 5% of total

        for fold in folds:
            actual_test_size = len(fold.test)
            assert abs(actual_test_size - expected_test_size) < tolerance, (
                f"Fold {fold.fold_idx} test size {actual_test_size} deviates "
                f"more than {tolerance:.0f} from expected {expected_test_size:.0f}"
            )

    def test_train_plus_test_equals_total(self) -> None:
        """Train + test must cover all mutations for every fold."""
        n = 200
        mutations = make_synthetic_mutations(n, seq_len=50)
        fold_assignments = make_random_fold_assignments(n)
        mutations["mutant"] = fold_assignments["mutant"]

        folds = iter_folds(mutations, fold_assignments, SplitType.RANDOM)
        for fold in folds:
            assert len(fold.train) + len(fold.test) == n, (
                f"Fold {fold.fold_idx}: train ({len(fold.train)}) + "
                f"test ({len(fold.test)}) != total ({n})"
            )


class TestContiguousPositions:
    """Assert contiguous splits have contiguous test positions."""

    def test_test_positions_are_contiguous(self) -> None:
        """In a contiguous split, test mutations must come from a single
        contiguous block of sequence positions."""
        mutations = make_synthetic_mutations(500, seq_len=100)
        fold_assignments = make_contiguous_fold_assignments(mutations)

        folds = iter_folds(mutations, fold_assignments, SplitType.CONTIGUOUS)
        for fold in folds:
            if len(fold.test) == 0:
                continue
            test_positions = np.sort(fold.test["position"].unique())
            # Contiguous means all positions form an unbroken range.
            gaps = np.diff(test_positions)
            assert np.all(gaps == 1) or len(test_positions) == 1, (
                f"Fold {fold.fold_idx}: test positions are not contiguous. "
                f"Gaps: {gaps[gaps != 1]}"
            )
