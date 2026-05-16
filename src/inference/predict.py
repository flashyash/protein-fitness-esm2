"""Score (sequence, mutation) pairs using a trained model.

Supports three prediction modes:
  1. Single mutation: returns one score.
  2. All mutations at a position: returns a 20-row DataFrame.
  3. All single mutations across the whole protein: returns an [L x 20] heatmap.

Used by both the Gradio app and batch evaluation scripts.
"""

from __future__ import annotations

import logging
from enum import Enum

import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)

AMINO_ACIDS: list[str] = list("ACDEFGHIKLMNPQRSTVWY")


class PredictionMode(str, Enum):
    SINGLE = "single"
    POSITION = "position"
    FULL_HEATMAP = "full_heatmap"


def parse_mutation(mutation_str: str) -> tuple[int, str, str]:
    """Parse a mutation string in the format 'A123G'.

    Convention: {wt_aa}{1_indexed_position}{mt_aa}

    Args:
        mutation_str: Mutation in standard notation, e.g. 'A123G'.

    Returns:
        Tuple of (0_indexed_position, wt_aa, mt_aa).

    Raises:
        ValueError: If mutation_str does not match the expected format.
    """
    raise NotImplementedError


def score_single_mutation(
    sequence: str,
    mutation_str: str,
    model: object,
) -> float:
    """Score a single substitution mutation.

    Args:
        sequence: Wild-type amino acid sequence.
        mutation_str: Mutation in format 'A123G'.
        model: Trained model (LinearProbe, LoRAFitnessModel, or MaskedMarginalsScorer).

    Returns:
        Predicted fitness score (higher = more fit by convention).
    """
    raise NotImplementedError


def score_position(
    sequence: str,
    position_1indexed: int,
    model: object,
) -> pd.DataFrame:
    """Score all 20 possible amino acids at a single position.

    Args:
        sequence: Wild-type amino acid sequence.
        position_1indexed: 1-indexed position to scan.
        model: Trained model.

    Returns:
        DataFrame with columns [amino_acid, score], 20 rows sorted by score descending.
    """
    raise NotImplementedError


def score_full_heatmap(
    sequence: str,
    model: object,
) -> np.ndarray:
    """Score all L x 20 single substitutions for a protein sequence.

    Args:
        sequence: Wild-type amino acid sequence of length L.
        model: Trained model.

    Returns:
        Float array of shape [L, 20] where axis 1 is ordered by AMINO_ACIDS.
        Wild-type positions have score 0 by convention.
    """
    raise NotImplementedError
