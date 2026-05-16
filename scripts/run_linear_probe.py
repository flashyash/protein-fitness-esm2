"""Train linear probe (frozen ESM-2 + MLP head) across all assays and CV splits.

Trains one probe per (assay, fold, split_type) triple. Results written to
results/linear_probe/.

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
from pathlib import Path

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--eval-configs", type=Path, nargs="+",
                        default=[
                            Path("configs/eval/random.yaml"),
                            Path("configs/eval/modulo.yaml"),
                            Path("configs/eval/contiguous.yaml"),
                        ])
    parser.add_argument("--output-dir", type=Path, default=Path("results/linear_probe"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--wandb-project", default="protein-fitness-esm2")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
