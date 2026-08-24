"""Download ProteinGym DMS substitution data and CV fold files.

Pulls data from the official OATML-Markslab/ProteinGym GitHub release assets.
Run once before any training or evaluation:

    python scripts/download_data.py --config configs/data/starter_10.yaml \\
                                    --output-dir data/proteingym

Downloads:
  - DMS_substitutions.csv (reference metadata for all 217 assays)
  - Per-assay CSVs listed in the config
  - CV fold files (_fold_random_5.csv, _fold_modulo_5.csv, _fold_contiguous_5.csv)
    for each assay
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
    parser.add_argument("--config", type=Path, required=True, help="Data config YAML")
    parser.add_argument("--output-dir", type=Path, required=True, help="Download destination")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist",
    )
    return parser.parse_args()


def download_reference_csv(output_dir: Path, force: bool = False) -> Path:
    """Download the ProteinGym reference metadata CSV.

    Args:
        output_dir: Destination directory.
        force: Re-download even if already present.

    Returns:
        Path to the downloaded file.
    """
    raise NotImplementedError


def download_assay(
    assay_name: str,
    output_dir: Path,
    force: bool = False,
) -> Path:
    """Download the substitution CSV for a single DMS assay.

    Args:
        assay_name: ProteinGym assay identifier.
        output_dir: Destination directory for assay CSVs.
        force: Re-download if already present.

    Returns:
        Path to the downloaded CSV.
    """
    raise NotImplementedError


def download_fold_files(
    assay_name: str,
    output_dir: Path,
    force: bool = False,
) -> list[Path]:
    """Download all three CV fold files for a single assay.

    Args:
        assay_name: ProteinGym assay identifier.
        output_dir: Destination directory for fold files.
        force: Re-download if already present.

    Returns:
        List of paths to the three downloaded fold CSVs.
    """
    raise NotImplementedError


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    config = yaml.safe_load(args.config.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raise NotImplementedError


if __name__ == "__main__":
    main()
