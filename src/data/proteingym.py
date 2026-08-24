"""Load ProteinGym DMS substitution assays.

ProteinGym ships:
  * a reference metadata table (``DMS_substitutions.csv``) with one row per assay
    (UniProt id, wild-type ``target_seq``, functional ``coarse_selection_type``, ...);
  * one measurement CSV per assay (``<DMS_id>.csv``) with columns ``mutant``,
    ``mutated_sequence``, ``DMS_score`` and (optionally) ``DMS_score_bin``;
  * one CV-fold CSV per assay carrying ``fold_random_5`` / ``fold_modulo_5`` /
    ``fold_contiguous_5`` columns.

This module reads those files into :class:`DMSAssay` objects. The expected
on-disk layout (produced by ``scripts/download_data.py``) is::

    <data_dir>/DMS_substitutions.csv
    <data_dir>/assays/<DMS_id>.csv
    <data_dir>/folds/<DMS_id>.csv
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data/proteingym")
REFERENCE_FILENAME = "DMS_substitutions.csv"

_MUTANT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


@dataclass
class DMSAssay:
    """A single ProteinGym deep-mutational-scanning assay.

    Attributes:
        assay_id: ProteinGym ``DMS_id`` (e.g. ``BLAT_ECOLX_Stiffler_2015``).
        uniprot_id: UniProt accession of the assayed protein.
        selection_type: Coarse functional category (Stability, Activity,
            Binding, Expression, OrganismalFitness).
        target_seq: Wild-type single-letter amino acid sequence.
        mutations_df: Measurements with columns ``mutant``, ``DMS_score``,
            ``position`` (1-indexed), and ``DMS_score_bin`` when available.
        fold_df: Optional CV-fold assignment table for this assay.
    """

    assay_id: str
    uniprot_id: str
    selection_type: str
    target_seq: str
    mutations_df: pd.DataFrame
    fold_df: pd.DataFrame | None = field(default=None)

    @property
    def n_mutations(self) -> int:
        """Number of measured single substitutions."""
        return len(self.mutations_df)

    @property
    def seq_len(self) -> int:
        """Length of the wild-type sequence."""
        return len(self.target_seq)


def parse_mutant(mutant: str) -> tuple[str, int, str]:
    """Parse a single-substitution mutant string.

    Args:
        mutant: Mutant string such as ``A42G`` (1-indexed position).

    Returns:
        Tuple ``(wt_aa, position_1indexed, mt_aa)``.

    Raises:
        ValueError: If ``mutant`` is not a single substitution of the form
            ``<WT><pos><MT>``.
    """
    match = _MUTANT_RE.match(mutant.strip())
    if not match:
        raise ValueError(f"Not a single-substitution mutant: {mutant!r}")
    wt, pos, mt = match.groups()
    return wt, int(pos), mt


def load_reference_metadata(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load the ProteinGym reference metadata table.

    Args:
        data_dir: Directory containing ``DMS_substitutions.csv``.

    Returns:
        DataFrame indexed by ``DMS_id``.
    """
    ref_path = Path(data_dir) / REFERENCE_FILENAME
    df = pd.read_csv(ref_path)
    if "DMS_id" not in df.columns:
        raise ValueError(f"{ref_path} has no DMS_id column (found {list(df.columns)})")
    return df.set_index("DMS_id", drop=False)


def _selection_type(row: pd.Series) -> str:
    """Extract the coarse functional category from a reference row."""
    for col in ("coarse_selection_type", "selection_type", "Selection_Type"):
        if col in row and pd.notna(row[col]):
            return str(row[col])
    return "Unknown"


def _uniprot_id(row: pd.Series) -> str:
    for col in ("UniProt_ID", "uniprot_id", "UniProt_id"):
        if col in row and pd.notna(row[col]):
            return str(row[col])
    return "Unknown"


def _add_positions(mutations_df: pd.DataFrame) -> pd.DataFrame:
    """Add a 1-indexed ``position`` column parsed from the ``mutant`` column."""
    positions = []
    for mutant in mutations_df["mutant"]:
        try:
            positions.append(parse_mutant(str(mutant))[1])
        except ValueError:
            positions.append(pd.NA)
    out = mutations_df.copy()
    out["position"] = positions
    return out


def load_assay(
    assay_id: str,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    reference_df: pd.DataFrame | None = None,
) -> DMSAssay:
    """Load a single ProteinGym assay into a :class:`DMSAssay`.

    Args:
        assay_id: ProteinGym ``DMS_id``.
        data_dir: Root data directory.
        reference_df: Optionally-preloaded reference metadata (see
            :func:`load_reference_metadata`); loaded on demand if omitted.

    Returns:
        A populated :class:`DMSAssay`.
    """
    data_dir = Path(data_dir)
    if reference_df is None:
        reference_df = load_reference_metadata(data_dir)
    if assay_id not in reference_df.index:
        raise KeyError(f"{assay_id} not found in reference metadata under {data_dir}")

    row = reference_df.loc[assay_id]
    assay_path = data_dir / "assays" / f"{assay_id}.csv"
    mutations_df = pd.read_csv(assay_path)
    if "mutant" not in mutations_df.columns:
        raise ValueError(f"{assay_path} has no 'mutant' column")
    mutations_df = _add_positions(mutations_df)

    fold_path = data_dir / "folds" / f"{assay_id}.csv"
    fold_df = pd.read_csv(fold_path) if fold_path.exists() else None

    return DMSAssay(
        assay_id=assay_id,
        uniprot_id=_uniprot_id(row),
        selection_type=_selection_type(row),
        target_seq=str(row["target_seq"]),
        mutations_df=mutations_df,
        fold_df=fold_df,
    )


def load_assays_from_config(
    config_path: str | Path,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> list[DMSAssay]:
    """Load every assay listed in a data config YAML.

    The config is expected to have an ``assays`` key: either a list of
    ``DMS_id`` strings, or a list of mappings each with a ``dms_id`` key.

    Args:
        config_path: Path to a data config (e.g. ``configs/data/starter_10.yaml``).
        data_dir: Root data directory.

    Returns:
        List of :class:`DMSAssay`, one per config entry.
    """
    config = yaml.safe_load(Path(config_path).read_text())
    assays_field = config.get("assays", [])
    assay_ids: list[str] = []
    for entry in assays_field:
        if isinstance(entry, str):
            assay_ids.append(entry)
        elif isinstance(entry, dict):
            assay_ids.append(entry.get("dms_id") or entry.get("DMS_id") or entry["id"])
        else:
            raise ValueError(f"Unrecognized assay entry: {entry!r}")

    reference_df = load_reference_metadata(data_dir)
    assays = []
    for assay_id in assay_ids:
        logger.info("Loading assay %s", assay_id)
        assays.append(load_assay(assay_id, data_dir=data_dir, reference_df=reference_df))
    return assays
