"""Tests for zero-shot masked-marginals scoring.

Two categories of tests:
  1. Unit tests: verify correctness of the scoring formula, token offset handling,
     and per-position caching — no model weights required (use a tiny random model).
  2. Integration test (skipped by default): computes Spearman on one real assay
     and asserts it's within 0.02 of the published ESM-2 zero-shot number.
     Enable with: pytest -m integration

The <cls> token offset test is the most important one here. Getting it wrong
means every score references the wrong residue.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.tokenize import (
    mask_position,
    protein_pos_to_token_idx,
    token_idx_to_protein_pos,
)


class TestTokenOffset:
    """Verify that protein position ↔ token index conversion is correct."""

    def test_position_0_maps_to_token_1(self) -> None:
        """Protein position 0 must map to token index 1 (after <cls>)."""
        assert protein_pos_to_token_idx(0) == 1

    def test_position_L_minus_1_maps_to_token_L(self) -> None:
        """Last protein position (L-1) maps to token index L (before <eos>)."""
        L = 50
        assert protein_pos_to_token_idx(L - 1) == L

    def test_roundtrip(self) -> None:
        """token_idx_to_protein_pos(protein_pos_to_token_idx(i)) == i for all i."""
        for i in range(100):
            assert token_idx_to_protein_pos(protein_pos_to_token_idx(i)) == i

    def test_cls_token_raises(self) -> None:
        """token_idx_to_protein_pos(0) must raise — index 0 is <cls>."""
        with pytest.raises(ValueError):
            token_idx_to_protein_pos(0)


class TestMaskPosition:
    """Verify that mask_position modifies the correct token and leaves others unchanged."""

    @pytest.fixture()
    def dummy_tokenizer(self):
        """Minimal tokenizer-like object with mask_token_id = 32."""
        class DummyTokenizer:
            mask_token_id = 32
        return DummyTokenizer()

    def test_masked_token_is_mask_id(self, dummy_tokenizer) -> None:
        """The target position must become mask_token_id."""
        input_ids = torch.arange(10).unsqueeze(0)  # shape [1, 10]
        masked = mask_position(input_ids, protein_pos=3, tokenizer=dummy_tokenizer)
        # protein_pos=3 → token_idx=4
        assert masked[0, 4].item() == dummy_tokenizer.mask_token_id

    def test_other_positions_unchanged(self, dummy_tokenizer) -> None:
        """All tokens except the masked position must be unchanged."""
        input_ids = torch.arange(10).unsqueeze(0)
        masked = mask_position(input_ids, protein_pos=3, tokenizer=dummy_tokenizer)
        for i in range(10):
            if i != 4:  # 4 = protein_pos 3 + 1 offset
                assert masked[0, i].item() == input_ids[0, i].item()

    def test_original_not_modified(self, dummy_tokenizer) -> None:
        """mask_position must return a new tensor; original must be unmodified."""
        input_ids = torch.arange(10).unsqueeze(0)
        original_values = input_ids.clone()
        _ = mask_position(input_ids, protein_pos=3, tokenizer=dummy_tokenizer)
        assert torch.equal(input_ids, original_values)


class TestScoringFormula:
    """Verify the masked-marginals log-likelihood difference formula."""

    def test_score_is_log_ratio(self) -> None:
        """score(mt) - score(wt) should equal log P(mt) - log P(wt) at the masked position."""
        # This test uses a hand-crafted logit tensor, not a real model.
        # We verify that MaskedMarginalsScorer.score_sequence computes the right values
        # once implemented — stub test for now (will xfail until implementation).
        pytest.skip("Implement after MaskedMarginalsScorer is implemented.")

    def test_wildtype_score_is_zero(self) -> None:
        """score(wt → wt) should always be 0 by definition of the log-ratio."""
        pytest.skip("Implement after MaskedMarginalsScorer is implemented.")


@pytest.mark.integration
class TestZeroShotCalibration:
    """Integration test: compare our zero-shot scores to published ESM-2 numbers.

    Requires downloaded ProteinGym data. Skip with -m 'not integration'.
    Published Spearman values from ProteinGym leaderboard (ESM-2 150M zero-shot):
      BLAT_ECOLX_Stiffler_2015: ~0.68
    """

    def test_blat_spearman_within_tolerance(self) -> None:
        """Spearman on BLAT_ECOLX must be within 0.02 of the published ESM-2 value."""
        pytest.skip("Enable with --data-dir flag once data is downloaded.")
