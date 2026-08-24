"""Model-agnostic training loop for supervised fitness prediction.

One Trainer class handles both ``LinearProbe`` and ``LoRAFitnessModel``. The only
difference between them is the optimizer param groups and whether the wild-type
embeddings are recomputed each step (LoRA — adapters update) or precomputed once
and reused (probe — frozen backbone). A model advertises which it needs via the
``recompute_embeddings_each_step`` attribute.

Because each assay has a single wild-type sequence, one backbone forward produces
the ``[L, hidden]`` embedding for the whole mutation batch; the head then runs over
all mutations at those positions.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.data.proteingym import parse_mutant
from src.data.splits import FoldSplit
from src.eval.metrics import compute_all_metrics
from src.models.zero_shot import AMINO_ACIDS
from src.train.callbacks import CheckpointCallback, EarlyStoppingCallback

logger = logging.getLogger(__name__)

AA_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


def set_seeds(seed: int) -> None:
    """Set random seeds for torch, numpy, and python ``random``."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_cosine_schedule(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_fraction: float
) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear warmup then cosine decay to zero, as a per-step ``LambdaLR``."""
    warmup_steps = max(1, int(warmup_fraction * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@dataclass
class TrainerConfig:
    """All hyperparameters for a training run. Populated from YAML + overrides."""

    max_epochs: int
    batch_size: int
    early_stopping_patience: int
    early_stopping_metric: str
    early_stopping_mode: str  # "max" or "min"
    seed: int
    log_every_n_steps: int
    checkpoint_dir: Path
    val_fraction: float = 0.2
    wandb_project: str = "protein-fitness-esm2"
    wandb_run_name: str = ""
    git_sha: str = ""
    callbacks: list = field(default_factory=list)


class FitnessModel(Protocol):
    """Protocol that both LinearProbe and LoRAFitnessModel satisfy."""

    recompute_embeddings_each_step: bool

    def forward(
        self,
        embeddings: torch.Tensor,
        positions: torch.Tensor,
        wt_indices: torch.Tensor,
        mt_indices: torch.Tensor,
    ) -> torch.Tensor: ...

    def extract_embeddings(self, sequence: str) -> torch.Tensor: ...

    def parameters(self): ...


class MutationDataset(Dataset):
    """Turns a mutations frame into ``(position, wt_idx, mt_idx, target)`` tensors.

    Rows whose stated wild-type residue disagrees with the sequence, whose position
    is out of range, or which are not single substitutions are dropped.
    """

    def __init__(self, mutations_df: pd.DataFrame, sequence: str) -> None:
        positions, wt_idx, mt_idx, targets = [], [], [], []
        for _, row in mutations_df.iterrows():
            mutant = str(row["mutant"])
            try:
                wt, pos_1idx, mt = parse_mutant(mutant)
            except ValueError:
                continue
            pos0 = pos_1idx - 1
            if pos0 < 0 or pos0 >= len(sequence) or sequence[pos0] != wt:
                continue
            if wt not in AA_TO_IDX or mt not in AA_TO_IDX:
                continue
            positions.append(pos0)
            wt_idx.append(AA_TO_IDX[wt])
            mt_idx.append(AA_TO_IDX[mt])
            targets.append(float(row["DMS_score"]))
        self.positions = torch.tensor(positions, dtype=torch.long)
        self.wt_indices = torch.tensor(wt_idx, dtype=torch.long)
        self.mt_indices = torch.tensor(mt_idx, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        return (
            self.positions[idx],
            self.wt_indices[idx],
            self.mt_indices[idx],
            self.targets[idx],
        )


class Trainer:
    """Runs the supervised training loop for a single (assay, fold, model) triple."""

    def __init__(
        self,
        model: FitnessModel,
        config: TrainerConfig,
        fold_split: FoldSplit,
        sequence: str,
        assay_name: str,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.sequence = sequence
        self.assay_name = assay_name
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = next(model.parameters()).device

        set_seeds(config.seed)
        train_df, val_df = self._carve_val(fold_split.train, config.val_fraction, config.seed)
        self.train_ds = MutationDataset(train_df, sequence)
        self.val_ds = MutationDataset(val_df, sequence)
        self.test_ds = MutationDataset(fold_split.test, sequence)

        self._embeddings: torch.Tensor | None = None
        self._checkpoint = CheckpointCallback(
            config.checkpoint_dir,
            metric=config.early_stopping_metric,
            mode=config.early_stopping_mode,
            model=model,  # type: ignore[arg-type]
            filename=f"{assay_name}_{fold_split.fold_idx}.pt",
        )
        self._early_stop = EarlyStoppingCallback(
            config.early_stopping_metric, config.early_stopping_mode, config.early_stopping_patience
        )

    @staticmethod
    def _carve_val(
        train_df: pd.DataFrame, val_fraction: float, seed: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split a train frame into (train, val) with a seeded random partition."""
        n = len(train_df)
        if n < 2 or val_fraction <= 0:
            return train_df, train_df.iloc[0:0]
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_val = max(1, int(round(val_fraction * n)))
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        return (
            train_df.iloc[train_idx].reset_index(drop=True),
            train_df.iloc[val_idx].reset_index(drop=True),
        )

    def _loader(self, ds: MutationDataset, shuffle: bool) -> DataLoader:
        return DataLoader(ds, batch_size=self.config.batch_size, shuffle=shuffle)

    def _embed(self, grad: bool) -> torch.Tensor:
        """Return the wild-type ``[L, hidden]`` embedding, honoring the model's mode."""
        if self._embeddings is not None:
            return self._embeddings
        if grad:
            return self.model.extract_embeddings(self.sequence).to(self.device)
        with torch.no_grad():
            return self.model.extract_embeddings(self.sequence).to(self.device)

    def fit(self) -> dict[str, float]:
        """Run the full training loop with early stopping.

        Returns:
            Dict of final held-out test metrics (``spearman``, ``ndcg_top_10pct``,
            ``loss``), computed with the best checkpoint restored.
        """
        recompute = getattr(self.model, "recompute_embeddings_each_step", False)
        if not recompute:
            # Frozen backbone: extract once (detached) and reuse everywhere.
            self._embeddings = self._embed(grad=False)

        if len(self.train_ds) == 0 or len(self.val_ds) == 0:
            logger.warning("%s fold %s: empty train/val; skipping training", self.assay_name, "?")

        train_loader = self._loader(self.train_ds, shuffle=True)
        val_loader = self._loader(self.val_ds, shuffle=False)

        callbacks = [self._checkpoint, self._early_stop, *self.config.callbacks]
        for epoch in range(self.config.max_epochs):
            train_loss = self._train_epoch(train_loader, recompute)
            val_metrics = self._eval_epoch(val_loader, recompute, prefix="val_")
            train_metrics = {"loss": train_loss}
            for cb in callbacks:
                cb.on_epoch_end(epoch, train_metrics, val_metrics)
            if epoch % max(1, self.config.log_every_n_steps) == 0 or self._early_stop.should_stop:
                logger.info(
                    "%s epoch %d: train_loss=%.4f %s=%.4f",
                    self.assay_name,
                    epoch,
                    train_loss,
                    self.config.early_stopping_metric,
                    val_metrics.get(self.config.early_stopping_metric, float("nan")),
                )
            if self._early_stop.should_stop:
                logger.info("%s early stopping at epoch %d", self.assay_name, epoch)
                break

        self._load_best_checkpoint()
        test_metrics = self._eval_epoch(
            self._loader(self.test_ds, shuffle=False), recompute, prefix=""
        )
        for cb in callbacks:
            cb.on_train_end(test_metrics)
        return test_metrics

    def _train_epoch(self, loader: DataLoader, recompute: bool) -> float:
        self.model.train()
        total, n = 0.0, 0
        for pos, wt, mt, y in loader:
            pos, wt, mt, y = (t.to(self.device) for t in (pos, wt, mt, y))
            emb = self._embed(grad=recompute)
            preds = self.model(emb, pos, wt, mt)
            loss = F.mse_loss(preds, y)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            total += loss.item() * len(y)
            n += len(y)
        return total / max(n, 1)

    def _eval_epoch(self, loader: DataLoader, recompute: bool, prefix: str) -> dict[str, float]:
        self.model.eval()
        preds_all, y_all, total, n = [], [], 0.0, 0
        with torch.no_grad():
            emb = self._embed(grad=False)
            for pos, wt, mt, y in loader:
                pos, wt, mt, y = (t.to(self.device) for t in (pos, wt, mt, y))
                preds = self.model(emb, pos, wt, mt)
                total += F.mse_loss(preds, y).item() * len(y)
                n += len(y)
                preds_all.append(preds.cpu().numpy())
                y_all.append(y.cpu().numpy())
        if n == 0:
            return {
                f"{prefix}spearman": float("nan"),
                f"{prefix}ndcg_top_10pct": float("nan"),
                f"{prefix}loss": float("nan"),
            }
        y_cat = np.concatenate(y_all)
        p_cat = np.concatenate(preds_all)
        metrics = compute_all_metrics(y_cat, p_cat)
        return {
            f"{prefix}spearman": metrics["spearman"],
            f"{prefix}ndcg_top_10pct": metrics["ndcg_top_10pct"],
            f"{prefix}loss": total / n,
        }

    def _save_checkpoint(self, epoch: int, metric_value: float) -> Path:
        """Delegate to the checkpoint callback (kept for API completeness)."""
        self._checkpoint.on_epoch_end(epoch, {}, {self.config.early_stopping_metric: metric_value})
        return self._checkpoint.best_checkpoint_path  # type: ignore[return-value]

    def _load_best_checkpoint(self) -> None:
        """Load the best checkpoint back into ``self.model``."""
        self._checkpoint.load_best()
