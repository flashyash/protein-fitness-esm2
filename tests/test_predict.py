"""Tests for inference (predict.py) and the Gradio-agnostic app helpers."""

from __future__ import annotations

import tempfile

import pytest
import torch

from tests.synthetic import build_tiny_esm

pytest.importorskip("transformers")

from src.inference.predict import (  # noqa: E402
    parse_mutation,
    score_full_heatmap,
    score_position,
    score_single_mutation,
)
from src.models.zero_shot import AMINO_ACIDS  # noqa: E402

SEQ = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIE"  # 31 residues, standard AAs


@pytest.fixture(scope="module")
def zero_shot_scorer():
    from src.models.zero_shot import MaskedMarginalsScorer

    model_dir = build_tiny_esm(tempfile.mkdtemp(), masked_lm=True)
    return MaskedMarginalsScorer(str(model_dir), device="cpu", batch_size=8)


@pytest.fixture(scope="module")
def probe():
    from transformers import EsmModel, EsmTokenizer

    from src.models.linear_probe import LinearProbe, MLPHead

    model_dir = build_tiny_esm(tempfile.mkdtemp(), masked_lm=False)
    backbone = EsmModel.from_pretrained(str(model_dir), torch_dtype=torch.float32)
    tokenizer = EsmTokenizer.from_pretrained(str(model_dir))
    head = MLPHead(backbone.config.hidden_size + 40, [16], dropout=0.0)
    return LinearProbe(backbone, head, tokenizer=tokenizer)


class TestParseMutation:
    def test_valid(self) -> None:
        assert parse_mutation("A123G") == (122, "A", "G")

    def test_invalid(self) -> None:
        with pytest.raises(ValueError):
            parse_mutation("123")


@pytest.mark.parametrize("model_fixture", ["zero_shot_scorer", "probe"])
class TestScoring:
    def test_single_wt_is_zero(self, model_fixture, request) -> None:
        model = request.getfixturevalue(model_fixture)
        wt = SEQ[9]
        assert score_single_mutation(SEQ, f"{wt}10{wt}", model) == 0.0

    def test_single_mismatch_raises(self, model_fixture, request) -> None:
        model = request.getfixturevalue(model_fixture)
        wrong = "A" if SEQ[9] != "A" else "G"
        with pytest.raises(ValueError):
            score_single_mutation(SEQ, f"{wrong}10G", model)

    def test_position_returns_20_rows(self, model_fixture, request) -> None:
        model = request.getfixturevalue(model_fixture)
        df = score_position(SEQ, 10, model)
        assert len(df) == 20
        assert set(df["amino_acid"]) == set(AMINO_ACIDS)
        # Sorted descending by score.
        assert list(df["score"]) == sorted(df["score"], reverse=True)
        # Wild-type row present with score 0.
        assert float(df[df["amino_acid"] == SEQ[9]]["score"].iloc[0]) == 0.0

    def test_heatmap_shape_and_wt_zero(self, model_fixture, request) -> None:
        model = request.getfixturevalue(model_fixture)
        hm = score_full_heatmap(SEQ, model)
        assert hm.shape == (len(SEQ), 20)
        # Each wild-type entry is exactly 0.
        for i, wt in enumerate(SEQ):
            assert hm[i, AMINO_ACIDS.index(wt)] == 0.0


class TestAppHelpers:
    def test_predict_helpers(self, probe) -> None:
        from app.app import predict_heatmap, predict_position, predict_single

        wt = SEQ[9]
        msg = predict_single(probe, SEQ, f"{wt}10G")
        assert "score" in msg
        assert len(predict_position(probe, SEQ, 10)) == 20
        assert predict_heatmap(probe, SEQ).shape == (len(SEQ), 20)

    def test_predict_single_handles_whitespace(self, probe) -> None:
        from app.app import predict_single

        spaced = SEQ[:10] + " " + SEQ[10:]
        wt = SEQ[9]
        assert isinstance(predict_single(probe, spaced, f"{wt}10G"), str)
