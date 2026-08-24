"""ESM-2 zero-shot fitness scoring via masked-marginals.

Implements the scoring method from Meier et al. 2021:
  "Language models enable zero-shot prediction of the effects of mutations on protein function"

For a single substitution at position i (wild-type wt -> mutant mt):

    score = log P(mt | seq_masked_at_i) - log P(wt | seq_masked_at_i)

where seq_masked_at_i is the wild-type sequence with position i replaced by <mask>.

One forward pass per position; mutations at the same position share a forward pass.
All per-position logits are cached so the full mutation matrix [L x 20] costs
only L forward passes.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from transformers import EsmForMaskedLM, EsmTokenizer

from src.data.proteingym import DMSAssay
from src.data.tokenize import EsmTokenizer  # noqa: F811 (re-export for type hints)

logger = logging.getLogger(__name__)

# Standard 20 amino acids in alphabetical order.
AMINO_ACIDS: list[str] = list("ACDEFGHIKLMNPQRSTVWY")


class MaskedMarginalsScorer:
    """Scores single-substitution mutations via ESM-2 masked-marginal log-likelihoods."""

    def __init__(
        self,
        model: EsmForMaskedLM,
        tokenizer: EsmTokenizer,
        device: torch.device,
    ) -> None:
        """
        Args:
            model: ESM-2 masked language model (EsmForMaskedLM).
            tokenizer: Matching ESM-2 tokenizer.
            device: Device to run inference on.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        device: torch.device | None = None,
    ) -> "MaskedMarginalsScorer":
        """Load model and tokenizer from a HuggingFace model ID or local path.

        Args:
            model_name: HuggingFace model ID or path to local checkpoint.
            device: Target device. Defaults to CUDA if available.

        Returns:
            Initialized MaskedMarginalsScorer.
        """
        raise NotImplementedError

    @torch.no_grad()
    def score_sequence(
        self,
        sequence: str,
    ) -> torch.Tensor:
        """Compute the full [L x 20] masked-marginal score matrix for a sequence.

        For each position i and each of the 20 standard amino acids aa:
            scores[i, aa] = log P(aa | masked_at_i) - log P(wt[i] | masked_at_i)

        This requires L forward passes (one per position). Results are cached
        in memory; call clear_cache() to free memory between proteins.

        Args:
            sequence: Wild-type single-letter amino acid sequence of length L.

        Returns:
            Float tensor of shape [L, 20], where axis 1 is ordered by AMINO_ACIDS.
        """
        raise NotImplementedError

    def score_mutations(
        self,
        sequence: str,
        mutations: list[tuple[int, str, str]],
    ) -> list[float]:
        """Score a list of single-substitution mutations.

        Args:
            sequence: Wild-type sequence.
            mutations: List of (position_0indexed, wt_aa, mt_aa) tuples.

        Returns:
            List of log-likelihood difference scores, one per mutation.
        """
        raise NotImplementedError

    def score_assay(
        self,
        assay: DMSAssay,
    ) -> "pd.DataFrame":
        """Score all mutations in a DMSAssay and return predictions alongside labels.

        Args:
            assay: DMSAssay with mutations and wild-type sequence.

        Returns:
            DataFrame with columns [mutant, DMS_score, zero_shot_score].
        """
        raise NotImplementedError

    def clear_cache(self) -> None:
        """Free any cached per-position logits from the last scored sequence."""
        raise NotImplementedError
