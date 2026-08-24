"""Train linear probe (frozen ESM-2 + MLP head) across all assays and CV splits.

Trains one probe per (assay, fold, split_type, seed) triple via the shared sweep
engine. Results written to ``results/linear_probe/``.

Example:
    python scripts/run_linear_probe.py \\
        --data-config configs/data/starter_10.yaml \\
        --model-config configs/model/esm2_150m.yaml \\
        --train-config configs/training/linear_probe.yaml \\
        --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import logging
import subprocess
from pathlib import Path

import torch
import yaml

from src.data.proteingym import DMSAssay, load_assays_from_config
from src.data.splits import SplitType
from src.models.linear_probe import N_AMINO_ACIDS, LinearProbe, MLPHead
from src.models.zero_shot import select_device
from src.train.sweep import run_sweep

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
    parser.add_argument("--output-dir", type=Path, default=Path("results/linear_probe"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", default=None, help="mps | cpu | cuda (default: auto)")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", default="protein-fitness-esm2")
    return parser.parse_args()


def git_sha() -> str:
    """Best-effort current git commit SHA (empty string if unavailable)."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return ""


def split_types_from_eval_configs(eval_configs: list[Path]) -> list[SplitType]:
    """Read ``split_type`` from each eval YAML into SplitType enums."""
    out = []
    for path in eval_configs:
        cfg = yaml.safe_load(path.read_text())
        out.append(SplitType(cfg["split_type"]))
    return out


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

    # Load the frozen backbone + tokenizer once; each fold gets a fresh head.
    from transformers import EsmModel

    from src.data.tokenize import load_tokenizer

    model_name = model_config["model_name"]
    logger.info("Loading frozen backbone %s on %s", model_name, device)
    backbone = EsmModel.from_pretrained(model_name, torch_dtype=torch.float32).to(device)
    backbone.eval()
    tokenizer = load_tokenizer(model_name)
    head_cfg = train_config["head"]
    embed_layer = model_config.get("embed_layer", "last")

    def model_factory(assay: DMSAssay, dev: torch.device):
        head = MLPHead(
            input_size=backbone.config.hidden_size + 2 * N_AMINO_ACIDS,
            hidden_dims=head_cfg["hidden_dims"],
            dropout=head_cfg.get("dropout", 0.1),
        )
        probe = LinearProbe(backbone, head, embed_layer=embed_layer, tokenizer=tokenizer).to(dev)
        optimizer = torch.optim.AdamW(
            probe.head.parameters(),
            lr=float(train_config["lr"]),
            weight_decay=float(train_config.get("weight_decay", 0.0)),
        )
        return probe, optimizer

    per_assay = run_sweep(
        assays=assays,
        split_types=split_types,
        seeds=args.seeds,
        trainer_config=train_config,
        model_factory=model_factory,
        output_dir=args.output_dir,
        method_name="linear_probe",
        device=device,
        warmup_fraction=train_config.get("warmup_fraction"),
        wandb_enabled=args.wandb,
        wandb_project=args.wandb_project,
        git_sha=git_sha(),
    )
    logger.info("Linear probe per-assay results:\n%s", per_assay.to_string(index=False))


if __name__ == "__main__":
    main()
