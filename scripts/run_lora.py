"""Train LoRA-adapted ESM-2 across all assays and CV splits.

Trains one LoRA model per (assay, fold, split_type, seed) triple via the shared
sweep engine. Results written to ``results/lora/``.

Example:
    python scripts/run_lora.py \\
        --data-config configs/data/starter_10.yaml \\
        --model-config configs/model/esm2_150m.yaml \\
        --train-config configs/training/lora.yaml \\
        --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import yaml

from src.data.proteingym import DMSAssay, load_assays_from_config
from src.models.lora import LoRAFitnessModel
from src.models.zero_shot import select_device
from src.train.sweep import git_sha, run_sweep, split_types_from_eval_configs

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/proteingym"))
    parser.add_argument(
        "--eval-configs",
        type=Path,
        nargs="+",
        default=[
            Path("configs/eval/random.yaml"),
            Path("configs/eval/modulo.yaml"),
            Path("configs/eval/contiguous.yaml"),
        ],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/lora"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", default=None, help="mps | cpu | cuda (default: auto)")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", default="protein-fitness-esm2")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    model_config = yaml.safe_load(args.model_config.read_text())
    train_config = yaml.safe_load(args.train_config.read_text())
    device = select_device(args.device)
    split_types = split_types_from_eval_configs(args.eval_configs)

    logger.info("Loading assays from %s", args.data_config)
    assays = load_assays_from_config(args.data_config, data_dir=args.data_dir)

    def model_factory(assay: DMSAssay, dev: torch.device):
        # Fresh LoRA adapters + head per (assay, fold, seed) — per-assay training.
        model = LoRAFitnessModel.from_config(model_config, train_config, device=dev)
        optimizer = torch.optim.AdamW(
            model.get_param_groups(
                lr_lora=float(train_config["lr_lora"]),
                lr_head=float(train_config["lr_head"]),
                weight_decay=float(train_config.get("weight_decay", 0.0)),
            )
        )
        return model, optimizer

    per_assay = run_sweep(
        assays=assays,
        split_types=split_types,
        seeds=args.seeds,
        trainer_config=train_config,
        model_factory=model_factory,
        output_dir=args.output_dir,
        method_name="lora",
        device=device,
        warmup_fraction=train_config.get("warmup_fraction"),
        wandb_enabled=args.wandb,
        wandb_project=args.wandb_project,
        git_sha=git_sha(),
    )
    logger.info("LoRA per-assay results:\n%s", per_assay.to_string(index=False))


if __name__ == "__main__":
    main()
