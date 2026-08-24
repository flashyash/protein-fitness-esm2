"""Run ESM-2 zero-shot masked-marginals scoring across all assays and CV splits.

Scores every mutation in every assay without any training, then writes
per-fold Spearman and NDCG to results/zero_shot/.

Example:
    python scripts/run_zero_shot.py \\
        --data-config configs/data/starter_10.yaml \\
        --model-config configs/model/esm2_150m.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--eval-configs", type=Path, nargs="+",
                        default=[
                            Path("configs/eval/random.yaml"),
                            Path("configs/eval/modulo.yaml"),
                            Path("configs/eval/contiguous.yaml"),
                        ])
    parser.add_argument("--output-dir", type=Path, default=Path("results/zero_shot"))
    parser.add_argument("--wandb-project", default="protein-fitness-esm2")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
