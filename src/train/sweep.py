"""Shared cross-validation training sweep for the supervised models.

Both the linear-probe and LoRA run scripts are thin wrappers over :func:`run_sweep`
(the spec's "one trainer, three thin scripts" rule). A sweep trains one model per
``(assay, split_type, fold, seed)`` and writes:

  * ``<output_dir>/folds.csv``     — one row per (assay, split, fold, seed).
  * ``<output_dir>/per_assay.csv`` — per (assay, split) mean over folds and seeds,
    the input format ``build_summary_table`` and the results table expect.

The only thing that varies between methods is the model factory (which builds the
model + optimizer for one fold); everything else — split handling, the training
loop, metric aggregation, output — is identical.
"""

from __future__ import annotations

import logging
import math
import subprocess
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.data.proteingym import DMSAssay
from src.data.splits import SplitType, fold_assignments_from_frame, iter_folds
from src.train.callbacks import WandbCallback
from src.train.trainer import FoldSplit, Trainer, TrainerConfig, build_cosine_schedule

logger = logging.getLogger(__name__)


def git_sha() -> str:
    """Best-effort current git commit SHA (empty string if unavailable)."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return ""


def split_types_from_eval_configs(eval_configs: list[Path]) -> list[SplitType]:
    """Read ``split_type`` from each eval YAML into SplitType enums."""
    return [SplitType(yaml.safe_load(Path(p).read_text())["split_type"]) for p in eval_configs]


# A model factory builds a fresh (model, optimizer) for one fold. It receives the
# assay (for the wild-type sequence / hidden size) and the target device.
ModelFactory = Callable[[DMSAssay, torch.device], tuple[torch.nn.Module, torch.optim.Optimizer]]

METRICS = ["spearman", "ndcg_top_10pct"]


def run_sweep(
    assays: list[DMSAssay],
    split_types: list[SplitType],
    seeds: list[int],
    trainer_config: dict,
    model_factory: ModelFactory,
    output_dir: Path,
    method_name: str,
    device: torch.device,
    warmup_fraction: float | None = None,
    wandb_enabled: bool = False,
    wandb_project: str = "protein-fitness-esm2",
    git_sha: str = "",
) -> pd.DataFrame:
    """Run the full CV sweep and write result CSVs. Returns the per-assay frame."""
    checkpoint_root = output_dir / "checkpoints"
    fold_rows: list[dict] = []

    for assay in assays:
        if assay.fold_df is None:
            logger.warning("%s has no fold table; skipping", assay.assay_id)
            continue
        for split_type in split_types:
            try:
                fa = fold_assignments_from_frame(assay.fold_df, split_type)
            except ValueError as exc:
                logger.warning("%s / %s: %s", assay.assay_id, split_type, exc)
                continue
            for fold in iter_folds(assay.mutations_df, fa, split_type):
                for seed in seeds:
                    metrics = _train_one(
                        assay,
                        fold,
                        split_type,
                        seed,
                        trainer_config,
                        model_factory,
                        device,
                        checkpoint_root,
                        warmup_fraction,
                        method_name,
                        wandb_enabled,
                        wandb_project,
                        git_sha,
                    )
                    fold_rows.append(
                        {
                            "assay_id": assay.assay_id,
                            "uniprot_id": assay.uniprot_id,
                            "selection_type": assay.selection_type,
                            "split_type": str(split_type),
                            "fold": fold.fold_idx,
                            "seed": seed,
                            **{m: metrics[m] for m in METRICS},
                        }
                    )
                    logger.info(
                        "%s %s %s fold %d seed %d: spearman=%.4f",
                        method_name,
                        assay.assay_id,
                        split_type,
                        fold.fold_idx,
                        seed,
                        metrics["spearman"],
                    )

    fold_df = pd.DataFrame(fold_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(output_dir / "folds.csv", index=False)

    if fold_df.empty:
        per_assay = fold_df
    else:
        group = ["assay_id", "uniprot_id", "selection_type", "split_type"]
        per_assay = fold_df.groupby(group, as_index=False)[METRICS].mean()
    per_assay.to_csv(output_dir / "per_assay.csv", index=False)
    logger.info("Wrote %s and %s", output_dir / "folds.csv", output_dir / "per_assay.csv")
    return per_assay


def _train_one(
    assay: DMSAssay,
    fold: FoldSplit,
    split_type: SplitType,
    seed: int,
    trainer_config: dict,
    model_factory: ModelFactory,
    device: torch.device,
    checkpoint_root: Path,
    warmup_fraction: float | None,
    method_name: str,
    wandb_enabled: bool,
    wandb_project: str,
    git_sha: str,
) -> dict[str, float]:
    """Train a single (assay, fold, seed) model and return its test metrics."""
    model, optimizer = model_factory(assay, device)

    scheduler = None
    if warmup_fraction is not None:
        steps_per_epoch = max(1, math.ceil(len(fold.train) / trainer_config["batch_size"]))
        total_steps = trainer_config["max_epochs"] * steps_per_epoch
        scheduler = build_cosine_schedule(optimizer, total_steps, warmup_fraction)

    callbacks = []
    if wandb_enabled:
        callbacks.append(
            WandbCallback(
                wandb_project,
                run_name=f"{method_name}-{assay.assay_id}-{split_type}-f{fold.fold_idx}-s{seed}",
                config={**trainer_config, "assay": assay.assay_id, "split": str(split_type)},
                git_sha=git_sha,
                enabled=True,
            )
        )

    cfg = TrainerConfig(
        max_epochs=trainer_config["max_epochs"],
        batch_size=trainer_config["batch_size"],
        early_stopping_patience=trainer_config["early_stopping_patience"],
        early_stopping_metric=trainer_config.get("early_stopping_metric", "val_spearman"),
        early_stopping_mode=trainer_config.get("early_stopping_mode", "max"),
        seed=seed,
        log_every_n_steps=trainer_config.get("log_every_n_steps", 100),
        checkpoint_dir=checkpoint_root / f"{method_name}_{split_type}",
        wandb_project=wandb_project,
        git_sha=git_sha,
        callbacks=callbacks,
    )
    trainer = Trainer(model, cfg, fold, assay.target_seq, assay.assay_id, optimizer, scheduler)
    return trainer.fit()
