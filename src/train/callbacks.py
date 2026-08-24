"""Training callbacks for logging, checkpointing, and early stopping.

Callbacks are invoked by the Trainer at fixed points in the loop:
  on_epoch_end(epoch, train_metrics, val_metrics)
  on_train_end(test_metrics)

They are deliberately small and independently testable. ``WandbCallback`` is
optional and offline-safe: it only imports / initializes Weights & Biases when
explicitly enabled, so training runs (and tests) never require network or a login.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _is_improvement(value: float, best: float, mode: str, min_delta: float = 1e-6) -> bool:
    """Whether ``value`` improves on ``best`` under ``mode`` ('max' or 'min')."""
    if mode == "max":
        return value > best + min_delta
    if mode == "min":
        return value < best - min_delta
    raise ValueError(f"mode must be 'max' or 'min', got {mode!r}")


class Callback(Protocol):
    """Protocol for training callbacks."""

    def on_epoch_end(
        self, epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float]
    ) -> None: ...

    def on_train_end(self, test_metrics: dict[str, float]) -> None: ...


class EarlyStoppingCallback:
    """Signals the trainer to stop when a monitored metric stops improving."""

    def __init__(self, metric: str, mode: str, patience: int) -> None:
        """
        Args:
            metric: Key in val_metrics to monitor (e.g. ``val_spearman``).
            mode: ``max`` if higher is better, ``min`` if lower is better.
            patience: Epochs without improvement allowed before stopping.
        """
        self.metric = metric
        self.mode = mode
        self.patience = patience
        self._best = float("-inf") if mode == "max" else float("inf")
        self._epochs_without_improvement = 0

    @property
    def should_stop(self) -> bool:
        """True once patience has been exhausted."""
        return self._epochs_without_improvement >= self.patience

    def on_epoch_end(
        self, epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float]
    ) -> None:
        value = val_metrics[self.metric]
        if _is_improvement(value, self._best, self.mode):
            self._best = value
            self._epochs_without_improvement = 0
        else:
            self._epochs_without_improvement += 1

    def on_train_end(self, test_metrics: dict[str, float]) -> None:
        pass


class CheckpointCallback:
    """Saves the model checkpoint whenever the monitored metric improves."""

    def __init__(
        self,
        checkpoint_dir: Path,
        metric: str,
        mode: str,
        model: nn.Module,
        filename: str = "best.pt",
    ) -> None:
        """
        Args:
            checkpoint_dir: Directory to write checkpoints to.
            metric: Val metric to track for best-model selection.
            mode: ``max`` or ``min``.
            model: The model whose ``state_dict`` is saved on improvement.
            filename: Checkpoint filename within ``checkpoint_dir``.
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.metric = metric
        self.mode = mode
        self.model = model
        self.filename = filename
        self._best = float("-inf") if mode == "max" else float("inf")
        self._best_path: Path | None = None
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @property
    def best_checkpoint_path(self) -> Path | None:
        """Path to the best checkpoint saved so far, or ``None``."""
        return self._best_path

    def on_epoch_end(
        self, epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float]
    ) -> None:
        value = val_metrics[self.metric]
        if self._best_path is None or _is_improvement(value, self._best, self.mode):
            self._best = value
            self._best_path = self.checkpoint_dir / self.filename
            torch.save(self.model.state_dict(), self._best_path)
            logger.debug("Saved checkpoint at epoch %d (%s=%.4f)", epoch, self.metric, value)

    def load_best(self) -> None:
        """Load the best checkpoint's weights back into the model."""
        if self._best_path is None:
            logger.warning("No checkpoint saved; leaving model weights unchanged")
            return
        state = torch.load(self._best_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)

    def on_train_end(self, test_metrics: dict[str, float]) -> None:
        pass


class WandbCallback:
    """Logs metrics, config, and git SHA to Weights & Biases (optional / offline-safe)."""

    def __init__(
        self,
        project: str,
        run_name: str,
        config: dict,
        git_sha: str,
        enabled: bool = False,
    ) -> None:
        """
        Args:
            project: W&B project name.
            run_name: Human-readable run identifier.
            config: Full experiment config dict (logged as W&B config).
            git_sha: Current git commit SHA (logged as a config field).
            enabled: When False (default) the callback is a no-op — nothing is
                imported or initialized, so no network or login is required.
        """
        self.enabled = enabled
        self._run = None
        if not enabled:
            return
        import wandb  # imported lazily so the dependency is only needed when enabled

        self._wandb = wandb
        self._run = wandb.init(
            project=project,
            name=run_name,
            config={**config, "git_sha": git_sha},
            reinit=True,
        )

    def on_epoch_end(
        self, epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float]
    ) -> None:
        if not self.enabled or self._run is None:
            return
        payload = {f"train/{k}": v for k, v in train_metrics.items()}
        payload.update({f"val/{k}": v for k, v in val_metrics.items()})
        self._wandb.log({**payload, "epoch": epoch})

    def on_train_end(self, test_metrics: dict[str, float]) -> None:
        if not self.enabled or self._run is None:
            return
        self._wandb.log({f"test/{k}": v for k, v in test_metrics.items()})
        self._run.finish()
