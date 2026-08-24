"""Model-agnostic training loop for supervised fitness prediction.

One Trainer class handles both LinearProbe and LoRAFitnessModel.
The only difference between them is the param groups and whether
embeddings are re-computed each epoch (LoRA) or precomputed (probe).
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.splits import FoldSplit

logger = logging.getLogger(__name__)


def set_seeds(seed: int) -> None:
    """Set random seeds for torch, numpy, and python random.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    # W&B run metadata
    wandb_project: str = "protein-fitness-esm2"
    wandb_run_name: str = ""
    git_sha: str = ""


class FitnessModel(Protocol):
    """Protocol that both LinearProbe and LoRAFitnessModel satisfy."""

    def forward(
        self,
        embeddings: torch.Tensor,
        positions: torch.Tensor,
        wt_indices: torch.Tensor,
        mt_indices: torch.Tensor,
    ) -> torch.Tensor: ...

    def extract_embeddings(self, sequence: str) -> torch.Tensor: ...

    def parameters(self): ...


class Trainer:
    """Runs the supervised training loop for a single (assay, fold, model) triple.

    Usage:
        trainer = Trainer(model, config, fold_split, assay)
        result = trainer.fit()
    """

    def __init__(
        self,
        model: FitnessModel,
        config: TrainerConfig,
        fold_split: FoldSplit,
        assay_name: str,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    ) -> None:
        raise NotImplementedError

    def fit(self) -> dict[str, float]:
        """Run the full training loop with early stopping.

        Returns:
            Dict of final test metrics: {metric_name: value}.
        """
        raise NotImplementedError

    def _train_epoch(self, loader: DataLoader) -> float:
        """Run one training epoch, return mean loss."""
        raise NotImplementedError

    def _eval_epoch(self, loader: DataLoader) -> dict[str, float]:
        """Run one eval epoch, return dict of metrics."""
        raise NotImplementedError

    def _save_checkpoint(self, epoch: int, metric_value: float) -> Path:
        """Save model state dict to checkpoint_dir. Returns path."""
        raise NotImplementedError

    def _load_best_checkpoint(self) -> None:
        """Load the best checkpoint back into self.model."""
        raise NotImplementedError
