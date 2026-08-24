"""Tests for the linear probe (frozen ESM-2 + MLP head), using a tiny local model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.splits import FoldSplit, SplitType
from src.models.linear_probe import N_AMINO_ACIDS, LinearProbe, MLPHead, MutationRepresentation
from src.train.trainer import AA_TO_IDX, Trainer, TrainerConfig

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
AAS = "ACDEFGHIKLMNPQRSTVWY"
HIDDEN = 16


@pytest.fixture(scope="module")
def probe():
    pytest.importorskip("transformers")
    import tempfile

    from transformers import EsmConfig, EsmModel, EsmTokenizer

    d = tempfile.mkdtemp()
    (open(f"{d}/vocab.txt", "w")).write("\n".join(ESM_VOCAB) + "\n")
    tokenizer = EsmTokenizer(f"{d}/vocab.txt")
    torch.manual_seed(0)
    config = EsmConfig(
        vocab_size=len(ESM_VOCAB),
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
        pad_token_id=1,
        mask_token_id=32,
    )
    backbone = EsmModel(config)
    head = MLPHead(HIDDEN + 40, [24, 8], dropout=0.0)
    return LinearProbe(backbone, head, embed_layer="last", tokenizer=tokenizer)


class TestComponents:
    def test_representation_shape(self) -> None:
        rep = MutationRepresentation(HIDDEN)
        emb = torch.randn(10, HIDDEN)
        out = rep(emb, torch.tensor([0, 3]), torch.tensor([1, 2]), torch.tensor([4, 5]))
        assert out.shape == (2, HIDDEN + 2 * N_AMINO_ACIDS)

    def test_head_maps_to_scalar(self) -> None:
        head = MLPHead(HIDDEN + 40, [16, 4], dropout=0.0)
        out = head(torch.randn(7, HIDDEN + 40))
        assert out.shape == (7,)


class TestLinearProbe:
    SEQ = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIE"  # 31 residues

    def test_embeddings_strip_cls(self, probe) -> None:
        emb = probe.extract_embeddings(self.SEQ)
        assert emb.shape == (len(self.SEQ), HIDDEN)

    def test_backbone_frozen_head_trainable(self, probe) -> None:
        assert all(not p.requires_grad for p in probe.backbone.parameters())
        assert all(p.requires_grad for p in probe.head.parameters())
        assert probe.recompute_embeddings_each_step is False

    def test_forward_batch(self, probe) -> None:
        emb = probe.extract_embeddings(self.SEQ)
        preds = probe(emb, torch.tensor([0, 5]), torch.tensor([1, 2]), torch.tensor([3, 4]))
        assert preds.shape == (2,)

    def test_overfits_learnable_assay(self, probe) -> None:
        """With a frozen backbone, the head should fit a target that is linear in
        its representation — a real end-to-end train/eval through the Trainer."""
        rng = np.random.default_rng(0)
        seq = self.SEQ
        rows = []
        for _ in range(200):
            pos0 = int(rng.integers(0, len(seq)))
            wt = seq[pos0]
            mt = rng.choice([a for a in AAS if a != wt])
            rows.append({"mutant": f"{wt}{pos0 + 1}{mt}"})
        df = pd.DataFrame(rows).drop_duplicates("mutant").reset_index(drop=True)

        emb = probe.extract_embeddings(seq)
        pos = torch.tensor([int(m[1:-1]) - 1 for m in df["mutant"]])
        wt_i = torch.tensor([AA_TO_IDX[m[0]] for m in df["mutant"]])
        mt_i = torch.tensor([AA_TO_IDX[m[-1]] for m in df["mutant"]])
        with torch.no_grad():
            rep = probe.representation(emb, pos, wt_i, mt_i)
            w = torch.randn(rep.shape[1])
            df["DMS_score"] = (rep @ w + 0.01 * torch.randn(len(df))).numpy()

        n_test = len(df) // 5
        split = FoldSplit(
            0,
            df.iloc[n_test:].reset_index(drop=True),
            df.iloc[:n_test].reset_index(drop=True),
            SplitType.RANDOM,
        )
        cfg = TrainerConfig(
            max_epochs=60,
            batch_size=64,
            early_stopping_patience=15,
            early_stopping_metric="val_spearman",
            early_stopping_mode="max",
            seed=0,
            log_every_n_steps=100,
            checkpoint_dir=probe_tmp(),
        )
        opt = torch.optim.Adam(probe.head.parameters(), lr=0.03)
        result = Trainer(probe, cfg, split, seq, "learnable", opt).fit()
        assert result["spearman"] > 0.7


def probe_tmp():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp())
