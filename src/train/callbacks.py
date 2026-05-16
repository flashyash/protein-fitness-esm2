"""Training callbacks for logging, checkpointing, and early stopping.

Callbacks are called by the Trainer at fixed points in the loop:
  on_epoch_end(epoch, train_metrics, val_metrics)
  on_train_end(test_metrics)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)


class Callback(Protocol):
    """Protocol for training callbacks."""

    def on_epoch_end(
        self,
        epoch: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
    ) -> None: ...

    def on_train_end(self, test_metrics: dict[str, float]) -> None: ...


class WandbCallback:
    """Logs metrics, config, and predictions to Weights & Biases."""

    def __init__(
        self,
        project: str,
        run_name: str,
        config: dict,
        git_sha: str,
    ) -> None:
        """
        Args:
            project: W&B project name.
            run_name: Human-readable run identifier.
            config: Full experiment config dict (logged as W&B config).
            git_sha: Current git commit SHA (logged as config field).
        """
        raise NotImplementedError

    def on_epoch_end(
        self,
        epoch: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
    ) -> None:
        raise NotImplementedError

    def on_train_end(self, test_metrics: dict[str, float]) -> None:
        raise NotImplementedError


class EarlyStoppingCallback:
    """Signals the trainer to stop when a monitored metric stops improving."""

    def __init__(
        self,
        metric: str,
        mode: str,
        patience: int,
    ) -> None:
        """
        Args:
            metric: Key in val_metrics to monitor (e.g. 'val_spearman').
            mode: 'max' if higher is better, 'min' if lower is better.
            patience: Number of epochs without improvement before stopping.
        """
        raise NotImplementedError

    @property
    def should_stop(self) -> bool:
        """True once patience has been exhausted."""
        raise NotImplementedError

    def on_epoch_end(
        self,
        epoch: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
    ) -> None:
        raise NotImplementedError

    def on_train_end(self, test_metrics: dict[str, float]) -> None:
        pass


class CheckpointCallback:
    """Saves the model checkpoint whenever the monitored metric improves."""

    def __init__(
        self,
        checkpoint_dir: Path,
        metric: str,
        mode: str,
    ) -> None:
        """
        Args:
            checkpoint_dir: Directory to write checkpoints to.
            metric: Val metric to track for best-model selection.
            mode: 'max' or 'min'.
        """
        raise NotImplementedError

    @property
    def best_checkpoint_path(self) -> Path | None:
        """Path to the best checkpoint saved so far, or None."""
        raise NotImplementedError

    def on_epoch_end(
        self,
        epoch: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
    ) -> None:
        raise NotImplementedError

    def on_train_end(self, test_metrics: dict[str, float]) -> None:
        pass
