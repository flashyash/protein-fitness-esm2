"""Aggregate all run results into the final summary table.

Reads per-assay per-fold metric files from results/ subdirectories,
aggregates them per-assay / per-UniProt / per-category, and writes
the 9-row summary table (3 methods x 3 CV splits) to
results/summary_table.csv and results/summary_table.md.

Example:
    python scripts/make_results_table.py --results-dir results/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

METHODS = ["zero_shot", "linear_probe", "lora"]
SPLIT_TYPES = ["random", "modulo", "contiguous"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/summary_table.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("results/summary_table.md"))
    return parser.parse_args()


def load_method_results(
    results_dir: Path,
    method: str,
    split_type: str,
) -> pd.DataFrame | None:
    """Load per-assay metrics for one (method, split_type) combination.

    Args:
        results_dir: Root results directory.
        method: Model method name.
        split_type: CV scheme.

    Returns:
        DataFrame with per-assay results, or None if not yet computed.
    """
    raise NotImplementedError


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
