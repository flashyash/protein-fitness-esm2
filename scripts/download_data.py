"""Download ProteinGym DMS substitution data and CV fold files.

Produces the on-disk layout that ``src/data/proteingym.py`` expects::

    <output_dir>/DMS_substitutions.csv          # reference metadata
    <output_dir>/assays/<DMS_id>.csv            # per-assay measurements
    <output_dir>/folds/<DMS_id>.csv             # per-assay CV fold assignments

The reference metadata is small and lives in the ProteinGym GitHub repo, so it
is fetched directly. The per-assay measurement and CV-fold files are distributed
as large zip archives from the ProteinGym data host; only the assays listed in
the config are extracted from those archives.

Usage:
    python scripts/download_data.py --config configs/data/starter_10.yaml \\
                                    --output-dir data/proteingym

The measurement/fold archive URLs change between ProteinGym releases. Defaults
target the v1.1 archive layout; override with ``--subs-url`` / ``--folds-url``
to match the release named in the config (see the ProteinGym repo's "Resources"
section for the current links).
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

REFERENCE_URL = (
    "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/"
    "reference_files/DMS_substitutions.csv"
)
DEFAULT_SUBS_URL = (
    "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.1/"
    "DMS_ProteinGym_substitutions.zip"
)
DEFAULT_FOLDS_URL = (
    "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.1/"
    "cv_folds_singles_substitutions.zip"
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Data config YAML")
    parser.add_argument("--output-dir", type=Path, required=True, help="Download destination")
    parser.add_argument("--subs-url", default=DEFAULT_SUBS_URL, help="Substitutions zip URL")
    parser.add_argument("--folds-url", default=DEFAULT_FOLDS_URL, help="CV-folds zip URL")
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if files already exist"
    )
    return parser.parse_args()


def assay_ids_from_config(config_path: Path) -> list[str]:
    """Extract the list of DMS ids from a data config."""
    config = yaml.safe_load(config_path.read_text())
    ids: list[str] = []
    for entry in config.get("assays", []):
        if isinstance(entry, str):
            ids.append(entry)
        elif isinstance(entry, dict):
            ids.append(entry.get("dms_id") or entry.get("DMS_id") or entry["id"])
    return ids


def _download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` (parent dirs created)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, dest)
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as fh:  # noqa: S310
        shutil.copyfileobj(resp, fh)


def download_reference_csv(output_dir: Path, force: bool = False) -> Path:
    """Download the ProteinGym reference metadata CSV.

    Args:
        output_dir: Destination directory.
        force: Re-download even if already present.

    Returns:
        Path to the downloaded ``DMS_substitutions.csv``.
    """
    dest = output_dir / "DMS_substitutions.csv"
    if dest.exists() and not force:
        logger.info("Reference metadata already present: %s", dest)
        return dest
    _download(REFERENCE_URL, dest)
    return dest


def _extract_requested(zip_path: Path, assay_ids: list[str], dest_dir: Path, force: bool) -> list[Path]:
    """Extract ``<DMS_id>.csv`` members for the requested assays from a zip.

    Matches on the archive member's *basename* so it works regardless of the
    internal top-level folder name the archive uses.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"{aid}.csv": aid for aid in assay_ids}
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        by_basename = {Path(name).name: name for name in zf.namelist()}
        for basename, aid in wanted.items():
            dest = dest_dir / basename
            if dest.exists() and not force:
                extracted.append(dest)
                continue
            member = by_basename.get(basename)
            if member is None:
                logger.warning("%s not found in %s", basename, zip_path.name)
                continue
            with zf.open(member) as src, open(dest, "wb") as fh:
                shutil.copyfileobj(src, fh)
            extracted.append(dest)
            logger.info("Extracted %s", dest)
    return extracted


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    assay_ids = assay_ids_from_config(args.config)
    logger.info("Config requests %d assays", len(assay_ids))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    download_reference_csv(args.output_dir, force=args.force)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subs_zip = tmp / "subs.zip"
        _download(args.subs_url, subs_zip)
        _extract_requested(subs_zip, assay_ids, args.output_dir / "assays", args.force)

        folds_zip = tmp / "folds.zip"
        _download(args.folds_url, folds_zip)
        _extract_requested(folds_zip, assay_ids, args.output_dir / "folds", args.force)

    logger.info("Done. Data written under %s", args.output_dir)


if __name__ == "__main__":
    main()
