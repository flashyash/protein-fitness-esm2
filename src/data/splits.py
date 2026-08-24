"""ProteinGym cross-validation splits: random, modulo, and contiguous.

ProteinGym ships published fold-assignment files for every DMS assay
(``<DMS_id>_fold_random_5.csv``, ``_fold_modulo_5.csv``, ``_fold_contiguous_5.csv``).
Using their assignments — rather than inventing our own — is what makes our
numbers comparable to the published leaderboard (PROJECT_SPEC.md, "Splits").

A fold assignment maps each mutant to a fold index ``0 .. n_folds-1``. For a
given held-out fold ``k`` the *test* set is every mutation with ``fold == k`` and
the *train* set is everything else. This module never modifies fold membership;
it only slices a mutations frame according to an assignment table.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class SplitType(StrEnum):
    """The three ProteinGym supervised CV schemes."""

    RANDOM = "random"
    MODULO = "modulo"
    CONTIGUOUS = "contiguous"

    @property
    def fold_file_suffix(self) -> str:
        """ProteinGym fold-file suffix for this scheme (5-fold)."""
        return {
            SplitType.RANDOM: "_fold_random_5.csv",
            SplitType.MODULO: "_fold_modulo_5.csv",
            SplitType.CONTIGUOUS: "_fold_contiguous_5.csv",
        }[self]

    @property
    def fold_column(self) -> str:
        """Column name ProteinGym uses for this scheme's fold index."""
        return {
            SplitType.RANDOM: "fold_random_5",
            SplitType.MODULO: "fold_modulo_5",
            SplitType.CONTIGUOUS: "fold_contiguous_5",
        }[self]


@dataclass
class FoldSplit:
    """A single train/test partition for one held-out fold.

    Attributes:
        fold_idx: The held-out fold index (the test fold).
        train: Mutations frame for training (all folds except ``fold_idx``).
        test: Mutations frame for testing (only ``fold_idx``).
        split_type: Which CV scheme produced this split.
    """

    fold_idx: int
    train: pd.DataFrame
    test: pd.DataFrame
    split_type: SplitType


def load_fold_assignments(path: str | Path) -> pd.DataFrame:
    """Load a ProteinGym fold-assignment CSV and normalize its columns.

    ProteinGym fold files carry the mutant column plus a scheme-specific fold
    column (e.g. ``fold_random_5``). This normalizes whichever fold column is
    present to a single ``fold`` column so downstream code is scheme-agnostic.

    Args:
        path: Path to a ``*_fold_*_5.csv`` file.

    Returns:
        DataFrame with at least ``mutant`` and ``fold`` columns.
    """
    df = pd.read_csv(path)
    fold_cols = [c for c in df.columns if c.startswith("fold_")]
    if "fold" not in df.columns:
        if not fold_cols:
            raise ValueError(f"No fold column found in {path} (columns: {list(df.columns)})")
        df = df.rename(columns={fold_cols[0]: "fold"})
    return df


def fold_assignments_from_frame(fold_df: pd.DataFrame, split_type: SplitType) -> pd.DataFrame:
    """Extract a ``[mutant, fold]`` assignment for one scheme from a ProteinGym fold CSV.

    ProteinGym ships one fold CSV per assay carrying all three scheme columns
    (``fold_random_5``, ``fold_modulo_5``, ``fold_contiguous_5``). This selects the
    column for ``split_type`` and normalizes it to ``fold``.

    Args:
        fold_df: The assay's fold table (must contain ``mutant`` and the scheme column).
        split_type: Which CV scheme to extract.

    Returns:
        DataFrame with columns ``mutant`` and ``fold``.
    """
    col = split_type.fold_column
    if col not in fold_df.columns:
        raise ValueError(
            f"Fold column {col!r} not in fold table (columns: {list(fold_df.columns)})"
        )
    return fold_df[["mutant", col]].rename(columns={col: "fold"})


def _merge_folds(mutations: pd.DataFrame, fold_assignments: pd.DataFrame) -> pd.DataFrame:
    """Attach a ``fold`` column to ``mutations`` by joining on ``mutant``.

    If ``mutations`` already carries a ``fold`` column it is used directly.
    """
    if "fold" in mutations.columns:
        return mutations

    # Fast path: row-aligned assignment (same mutants, same order). This is the
    # common case when a fold table is sliced from the same frame, and it is the
    # only correct interpretation when mutant strings are not unique.
    if (
        len(fold_assignments) == len(mutations)
        and (mutations["mutant"].to_numpy() == fold_assignments["mutant"].to_numpy()).all()
    ):
        merged = mutations.copy()
        merged["fold"] = fold_assignments["fold"].to_numpy()
        return merged

    # General path: join on the (unique) mutant key.
    folds = fold_assignments[["mutant", "fold"]].drop_duplicates("mutant")
    merged = mutations.merge(folds, on="mutant", how="inner")
    if len(merged) != len(mutations):
        logger.warning(
            "Fold merge dropped %d of %d mutations without a fold assignment",
            len(mutations) - len(merged),
            len(mutations),
        )
    return merged


def get_fold_split(
    mutations: pd.DataFrame,
    fold_assignments: pd.DataFrame,
    fold_idx: int,
    split_type: SplitType,
) -> FoldSplit:
    """Build the train/test partition for a single held-out fold.

    Args:
        mutations: Mutations frame (must contain a ``mutant`` column).
        fold_assignments: Fold table mapping ``mutant`` to ``fold``.
        fold_idx: The fold to hold out as the test set.
        split_type: Which CV scheme this assignment represents.

    Returns:
        A :class:`FoldSplit` with disjoint ``train`` and ``test`` frames.
    """
    merged = _merge_folds(mutations, fold_assignments)
    test_mask = merged["fold"] == fold_idx
    return FoldSplit(
        fold_idx=fold_idx,
        train=merged[~test_mask].reset_index(drop=True),
        test=merged[test_mask].reset_index(drop=True),
        split_type=split_type,
    )


def iter_folds(
    mutations: pd.DataFrame,
    fold_assignments: pd.DataFrame,
    split_type: SplitType,
) -> Iterator[FoldSplit]:
    """Iterate over every held-out fold in a CV scheme.

    Args:
        mutations: Mutations frame (must contain a ``mutant`` column).
        fold_assignments: Fold table mapping ``mutant`` to ``fold``.
        split_type: Which CV scheme this assignment represents.

    Yields:
        One :class:`FoldSplit` per fold, in ascending fold order.
    """
    merged = _merge_folds(mutations, fold_assignments)
    for fold_idx in sorted(merged["fold"].unique()):
        yield get_fold_split(merged, fold_assignments, int(fold_idx), split_type)
