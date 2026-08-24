"""Tests for zero-shot masked-marginals scoring.

Three categories:
  1. Token-offset / masking unit tests — no model weights (pure index arithmetic).
  2. Scoring-machinery tests — a *tiny random* ESM-2 model built locally (no network
     download), so the masked-marginals formula, <cls> offset, log_softmax, caching,
     batching, and WT-mismatch handling are all exercised end-to-end offline.
  3. Integration calibration (``-m integration``) — real ESM-2 on BLAT_ECOLX,
     asserted within ±0.02 of ProteinGym's published Spearman. Requires network
     access to HuggingFace + downloaded ProteinGym data; skips cleanly otherwise.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch

from src.data.tokenize import (
    mask_position,
    protein_pos_to_token_idx,
    token_idx_to_protein_pos,
)

# Standard ESM-2 vocabulary (ids 0..32). mask_token_id == 32, cls == 0, eos == 2.
ESM_VOCAB = [
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "L",
    "A",
    "G",
    "V",
    "S",
    "E",
    "R",
    "T",
    "I",
    "D",
    "P",
    "K",
    "Q",
    "N",
    "F",
    "Y",
    "M",
    "H",
    "W",
    "C",
    "X",
    "B",
    "U",
    "Z",
    "O",
    ".",
    "-",
    "<null_1>",
    "<mask>",
]


class TestTokenOffset:
    """Verify that protein position ↔ token index conversion is correct."""

    def test_position_0_maps_to_token_1(self) -> None:
        assert protein_pos_to_token_idx(0) == 1

    def test_position_L_minus_1_maps_to_token_L(self) -> None:
        L = 50
        assert protein_pos_to_token_idx(L - 1) == L

    def test_roundtrip(self) -> None:
        for i in range(100):
            assert token_idx_to_protein_pos(protein_pos_to_token_idx(i)) == i

    def test_cls_token_raises(self) -> None:
        with pytest.raises(ValueError):
            token_idx_to_protein_pos(0)


class TestMaskPosition:
    """Verify that mask_position modifies the correct token and leaves others unchanged."""

    @pytest.fixture()
    def dummy_tokenizer(self):
        class DummyTokenizer:
            mask_token_id = 32

        return DummyTokenizer()

    def test_masked_token_is_mask_id(self, dummy_tokenizer) -> None:
        input_ids = torch.arange(10).unsqueeze(0)
        masked = mask_position(input_ids, protein_pos=3, tokenizer=dummy_tokenizer)
        assert masked[0, 4].item() == dummy_tokenizer.mask_token_id

    def test_other_positions_unchanged(self, dummy_tokenizer) -> None:
        input_ids = torch.arange(10).unsqueeze(0)
        masked = mask_position(input_ids, protein_pos=3, tokenizer=dummy_tokenizer)
        for i in range(10):
            if i != 4:
                assert masked[0, i].item() == input_ids[0, i].item()

    def test_original_not_modified(self, dummy_tokenizer) -> None:
        input_ids = torch.arange(10).unsqueeze(0)
        original_values = input_ids.clone()
        _ = mask_position(input_ids, protein_pos=3, tokenizer=dummy_tokenizer)
        assert torch.equal(input_ids, original_values)


# --------------------------------------------------------------------------- #
# Tiny-model fixtures (built locally, no network).                            #
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory) -> str:
    """Create a tiny random ESM-2 model + tokenizer on disk (no HF download)."""
    pytest.importorskip("transformers")
    from transformers import EsmConfig, EsmForMaskedLM, EsmTokenizer

    model_dir = tmp_path_factory.mktemp("tiny_esm")

    vocab_file = model_dir / "vocab.txt"
    vocab_file.write_text("\n".join(ESM_VOCAB) + "\n")
    tokenizer = EsmTokenizer(str(vocab_file))
    tokenizer.save_pretrained(str(model_dir))

    torch.manual_seed(0)
    config = EsmConfig(
        vocab_size=len(ESM_VOCAB),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        pad_token_id=1,
        mask_token_id=32,
    )
    model = EsmForMaskedLM(config)
    model.save_pretrained(str(model_dir))
    return str(model_dir)


@pytest.fixture(scope="module")
def scorer(tiny_model_dir):
    from src.models.zero_shot import MaskedMarginalsScorer

    return MaskedMarginalsScorer(tiny_model_dir, device="cpu", batch_size=4)


class TestScoringFormula:
    """Verify the masked-marginals log-likelihood difference formula end-to-end."""

    SEQ = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"  # 33 residues

    def test_score_position_returns_20_aas(self, scorer) -> None:
        d = scorer.score_position(self.SEQ, protein_pos=5)
        assert set(d.keys()) == set("ACDEFGHIKLMNPQRSTVWY")
        assert all(isinstance(v, float) for v in d.values())

    def test_score_position_matches_manual_log_softmax(self, scorer) -> None:
        """score_position must equal log_softmax of the masked-model logits."""
        import torch.nn.functional as F

        from src.data.tokenize import tokenize_sequence

        pos0 = 7
        ids = tokenize_sequence(scorer.tokenizer, self.SEQ)
        masked = mask_position(ids, pos0, scorer.tokenizer)
        with torch.inference_mode():
            logits = scorer.model(masked).logits[0, protein_pos_to_token_idx(pos0)]
        expected = F.log_softmax(logits, dim=-1)

        got = scorer.score_position(self.SEQ, pos0)
        for aa in "ACDEFGHIKLMNPQRSTVWY":
            aa_id = scorer.tokenizer.convert_tokens_to_ids(aa)
            assert got[aa] == pytest.approx(expected[aa_id].item(), abs=1e-5)

    def test_wildtype_score_is_zero(self, scorer) -> None:
        """A wt→wt 'mutation' has score log P(wt) - log P(wt) == 0."""
        wt = self.SEQ[9]  # 0-indexed 9 -> 1-indexed position 10
        mut = f"{wt}10{wt}"
        preds = scorer.score_sequence(self.SEQ, pd.DataFrame({"mutant": [mut]}))
        assert preds[mut] == pytest.approx(0.0, abs=1e-6)

    def test_score_is_log_ratio(self, scorer) -> None:
        """score(A->B) == log P(B) - log P(A) at the masked position."""
        pos0 = 3
        wt = self.SEQ[pos0]
        mt = "W" if wt != "W" else "A"
        mut = f"{wt}{pos0 + 1}{mt}"
        preds = scorer.score_sequence(self.SEQ, pd.DataFrame({"mutant": [mut]}))
        lp = scorer.score_position(self.SEQ, pos0)
        assert preds[mut] == pytest.approx(lp[mt] - lp[wt], abs=1e-6)

    def test_batching_is_deterministic(self, tiny_model_dir) -> None:
        """Different batch sizes must yield identical scores."""
        from src.models.zero_shot import MaskedMarginalsScorer

        muts = pd.DataFrame(
            {"mutant": [f"{self.SEQ[i]}{i + 1}A" for i in range(0, 20) if self.SEQ[i] != "A"]}
        )
        s1 = MaskedMarginalsScorer(tiny_model_dir, device="cpu", batch_size=1)
        s8 = MaskedMarginalsScorer(tiny_model_dir, device="cpu", batch_size=8)
        p1 = s1.score_sequence(self.SEQ, muts)
        p8 = s8.score_sequence(self.SEQ, muts)
        pd.testing.assert_series_equal(p1.sort_index(), p8.sort_index(), atol=1e-6)

    def test_wt_mismatch_is_skipped(self, scorer) -> None:
        """A mutant whose stated WT disagrees with the sequence is skipped, not crashed."""
        wrong_wt = "A" if self.SEQ[4] != "A" else "G"
        muts = pd.DataFrame({"mutant": [f"{wrong_wt}5G", f"{self.SEQ[4]}5G"]})
        preds = scorer.score_sequence(self.SEQ, muts)
        assert f"{wrong_wt}5G" not in preds.index
        assert f"{self.SEQ[4]}5G" in preds.index

    def test_cache_reuse(self, tiny_model_dir) -> None:
        """Scoring two mutations at the same position runs only one forward pass."""
        from src.models.zero_shot import MaskedMarginalsScorer

        s = MaskedMarginalsScorer(tiny_model_dir, device="cpu", batch_size=4)
        calls = {"n": 0}
        real_forward = s.model.forward

        def counting_forward(*args, **kwargs):
            calls["n"] += 1
            return real_forward(*args, **kwargs)

        s.model.forward = counting_forward  # type: ignore[method-assign]
        pos0 = 6
        wt = self.SEQ[pos0]
        others = [a for a in "ACDG" if a != wt][:2]
        muts = pd.DataFrame({"mutant": [f"{wt}{pos0 + 1}{m}" for m in others]})
        s.score_sequence(self.SEQ, muts)
        assert calls["n"] == 1, f"expected 1 forward pass for one position, got {calls['n']}"


# --------------------------------------------------------------------------- #
# Integration calibration (real ESM-2 on a real assay).                        #
# --------------------------------------------------------------------------- #

_DMS_LEVEL_URL = (
    "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/"
    "benchmarks/DMS_zero_shot/substitutions/Spearman/"
    "DMS_substitutions_Spearman_DMS_level.csv"
)


def load_proteingym_published_spearman(dms_id: str, model_column: str) -> float:
    """Look up a published ProteinGym zero-shot Spearman value.

    Reads the DMS-level Spearman table from the ProteinGym repo (not a hardcoded
    number). The id column is ``DMS ID``; model columns are e.g. ``ESM2 (150M)``.

    Args:
        dms_id: ProteinGym ``DMS ID`` (e.g. ``BLAT_ECOLX_Stiffler_2015``).
        model_column: Exact model column name (e.g. ``ESM2 (150M)``).

    Returns:
        The published Spearman value.
    """
    df = pd.read_csv(_DMS_LEVEL_URL)
    row = df[df["DMS ID"] == dms_id]
    if row.empty:
        raise KeyError(f"{dms_id} not in {_DMS_LEVEL_URL}")
    return float(row.iloc[0][model_column])


@pytest.mark.integration
def test_blat_calibration() -> None:
    """ESM-2 150M zero-shot on BLAT_ECOLX within ±0.02 of ProteinGym's published number.

    Column and id verified against the DMS-level Spearman CSV:
        DMS ID = BLAT_ECOLX_Stiffler_2015, "ESM2 (150M)" = 0.661.

    Requires: network access to HuggingFace (for facebook/esm2_t30_150M_UR50D)
    and downloaded ProteinGym data under data/proteingym. Skips cleanly if either
    is unavailable (e.g. a sandbox whose egress policy blocks HuggingFace).
    """
    from src.data.proteingym import load_assay
    from src.eval.metrics import spearman_correlation
    from src.models.zero_shot import MaskedMarginalsScorer

    try:
        published = load_proteingym_published_spearman(
            dms_id="BLAT_ECOLX_Stiffler_2015",
            model_column="ESM2 (150M)",
        )
    except Exception as exc:  # network to GitHub unavailable
        pytest.skip(f"Could not fetch published Spearman: {exc}")

    data_dir = Path("data/proteingym")
    if not (data_dir / "assays" / "BLAT_ECOLX_Stiffler_2015.csv").exists():
        pytest.skip("ProteinGym data not downloaded (run scripts/download_data.py)")

    try:
        assay = load_assay("BLAT_ECOLX_Stiffler_2015", data_dir=data_dir)
        scorer = MaskedMarginalsScorer("facebook/esm2_t30_150M_UR50D")  # auto device
    except Exception as exc:  # HF download blocked
        pytest.skip(f"Could not load model/assay (HuggingFace unreachable?): {exc}")

    preds = scorer.score_sequence(assay.target_seq, assay.mutations_df)
    scored = assay.mutations_df[assay.mutations_df["mutant"].astype(str).isin(preds.index)]
    spearman = spearman_correlation(
        scored["DMS_score"].to_numpy(),
        scored["mutant"].astype(str).map(preds).to_numpy(),
    )
    assert abs(spearman - published) < 0.02, (
        f"Calibration failed: got {spearman:.4f}, published {published:.4f}, "
        f"diff {abs(spearman - published):.4f}. Likely bugs (in order of probability):\n"
        f"  1. <cls> token offset (verify protein_pos_to_token_idx is used)\n"
        f"  2. log_softmax vs softmax-then-log\n"
        f"  3. wt-marginals vs masked-marginals\n"
        f"  4. Position indexing: ProteinGym mutants are 1-indexed\n"
        f"  5. MPS silent-CPU-fallback on an op that changes numerics\n"
    )
