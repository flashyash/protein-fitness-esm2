"""Tests for the model-agnostic Trainer and training callbacks.

Uses a trivial ``FitnessModel`` (fixed random per-residue embeddings + a linear
head) so the training loop, early stopping, checkpointing, and reproducibility
are exercised without any transformer backbone or downloads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.data.splits import FoldSplit, SplitType
from src.train.callbacks import CheckpointCallback, EarlyStoppingCallback, WandbCallback
from src.train.trainer import AA_TO_IDX, Trainer, TrainerConfig

AAS = "ACDEFGHIKLMNPQRSTVWY"


class TinyFitnessModel(nn.Module):
    """Fixed random embeddings + linear head over [emb[pos], onehot(wt), onehot(mt)]."""

    recompute_embeddings_each_step = False

    def __init__(self, seq_len: int, hidden: int = 8) -> None:
        super().__init__()
        self.register_buffer("_emb", torch.randn(seq_len, hidden))
        self.head = nn.Linear(hidden + 40, 1)

    def extract_embeddings(self, sequence: str) -> torch.Tensor:  # noqa: ARG002
        return self._emb

    def _rep(self, emb, positions, wt_indices, mt_indices) -> torch.Tensor:
        wt_oh = torch.nn.functional.one_hot(wt_indices, 20).float()
        mt_oh = torch.nn.functional.one_hot(mt_indices, 20).float()
        return torch.cat([emb[positions], wt_oh, mt_oh], dim=-1)

    def forward(self, emb, positions, wt_indices, mt_indices) -> torch.Tensor:
        return self.head(self._rep(emb, positions, wt_indices, mt_indices)).squeeze(-1)


def _make_split(seq_len: int = 20, n: int = 300, seed: int = 0):
    """Build a sequence, a learnable synthetic assay, and a train/test FoldSplit."""
    rng = np.random.default_rng(seed)
    sequence = "".join(rng.choice(list(AAS), size=seq_len))
    model = TinyFitnessModel(seq_len)

    rows = []
    for _ in range(n):
        pos0 = int(rng.integers(0, seq_len))
        wt = sequence[pos0]
        mt = rng.choice([a for a in AAS if a != wt])
        rows.append({"mutant": f"{wt}{pos0 + 1}{mt}"})
    df = pd.DataFrame(rows).drop_duplicates("mutant").reset_index(drop=True)

    # Target = linear function of the model's own representation (so a linear head
    # can fit it) + small noise.
    pos = torch.tensor([int(m[1:-1]) - 1 for m in df["mutant"]])
    wt_i = torch.tensor([AA_TO_IDX[m[0]] for m in df["mutant"]])
    mt_i = torch.tensor([AA_TO_IDX[m[-1]] for m in df["mutant"]])
    with torch.no_grad():
        rep = model._rep(model._emb, pos, wt_i, mt_i)
        w_true = torch.randn(rep.shape[1])
        target = rep @ w_true + 0.01 * torch.randn(len(df))
    df["DMS_score"] = target.numpy()

    n_test = len(df) // 5
    test = df.iloc[:n_test].reset_index(drop=True)
    train = df.iloc[n_test:].reset_index(drop=True)
    split = FoldSplit(fold_idx=0, train=train, test=test, split_type=SplitType.RANDOM)
    return sequence, model, split


def _config(tmp_path: Path, **overrides) -> TrainerConfig:
    base = dict(
        max_epochs=40,
        batch_size=64,
        early_stopping_patience=10,
        early_stopping_metric="val_spearman",
        early_stopping_mode="max",
        seed=0,
        log_every_n_steps=100,
        checkpoint_dir=tmp_path,
    )
    base.update(overrides)
    return TrainerConfig(**base)


class TestTrainer:
    def test_learns_and_returns_metrics(self, tmp_path) -> None:
        sequence, model, split = _make_split()
        opt = torch.optim.Adam(model.head.parameters(), lr=0.05)
        trainer = Trainer(model, _config(tmp_path), split, sequence, "assayX", opt)
        result = trainer.fit()
        assert set(result) == {"spearman", "ndcg_top_10pct", "loss"}
        # Data is linearly separable, so a linear head should rank the test set well.
        assert result["spearman"] > 0.8

    def test_checkpoint_saved(self, tmp_path) -> None:
        sequence, model, split = _make_split()
        opt = torch.optim.Adam(model.head.parameters(), lr=0.05)
        trainer = Trainer(model, _config(tmp_path), split, sequence, "assayX", opt)
        trainer.fit()
        assert trainer._checkpoint.best_checkpoint_path is not None
        assert trainer._checkpoint.best_checkpoint_path.exists()

    def test_reproducible(self, tmp_path) -> None:
        r = []
        for _ in range(2):
            torch.manual_seed(123)  # seed before model init so both runs are identical
            sequence, model, split = _make_split(seed=7)
            opt = torch.optim.Adam(model.head.parameters(), lr=0.05)
            trainer = Trainer(model, _config(tmp_path, seed=123), split, sequence, "a", opt)
            r.append(trainer.fit()["spearman"])
        assert r[0] == pytest.approx(r[1], abs=1e-9)


class TestEarlyStopping:
    def test_stops_after_patience(self) -> None:
        es = EarlyStoppingCallback("val_spearman", "max", patience=3)
        # One improvement, then a plateau.
        es.on_epoch_end(0, {}, {"val_spearman": 0.5})
        assert not es.should_stop
        for e in range(1, 4):
            es.on_epoch_end(e, {}, {"val_spearman": 0.4})
        assert es.should_stop

    def test_improvement_resets_counter(self) -> None:
        es = EarlyStoppingCallback("val_spearman", "max", patience=2)
        es.on_epoch_end(0, {}, {"val_spearman": 0.5})
        es.on_epoch_end(1, {}, {"val_spearman": 0.4})
        es.on_epoch_end(2, {}, {"val_spearman": 0.6})  # new best
        es.on_epoch_end(3, {}, {"val_spearman": 0.5})
        assert not es.should_stop


class TestCheckpointCallback:
    def test_saves_and_loads_best(self, tmp_path) -> None:
        model = nn.Linear(4, 1)
        cb = CheckpointCallback(tmp_path, "val_spearman", "max", model)
        cb.on_epoch_end(0, {}, {"val_spearman": 0.3})
        with torch.no_grad():
            model.weight.mul_(5.0)  # corrupt weights after the good checkpoint
        cb.on_epoch_end(1, {}, {"val_spearman": 0.1})  # not an improvement -> not saved
        best_before = model.weight.clone()
        cb.load_best()
        assert not torch.equal(model.weight, best_before)  # restored older/better weights


class TestWandbCallbackDisabled:
    def test_noop_when_disabled(self) -> None:
        cb = WandbCallback("proj", "run", {}, "sha", enabled=False)
        cb.on_epoch_end(0, {"loss": 1.0}, {"val_spearman": 0.5})
        cb.on_train_end({"spearman": 0.5})  # must not raise or import wandb
