"""Aggregate all run results into the final summary table.

Reads each method's ``per_assay.csv`` from its ``results/`` subdirectory, builds
the per (method, CV-split) summary row via :func:`build_summary_table`, and writes
the combined table (up to 3 methods x 3 CV splits = 9 rows) to
``results/summary_table.csv`` and ``results/summary_table.md``.

Zero-shot has no CV splits (no training), so its single per-assay table is reported
identically under every split for a like-for-like comparison.

Example:
    python scripts/make_results_table.py --results-dir results/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.data.splits import SplitType
from src.eval.aggregate import SUMMARY_COLUMNS, build_summary_table

logger = logging.getLogger(__name__)

# Method name -> results subdirectory, in the order they should appear in the table.
METHOD_DIRS = {
    "zero_shot": "zero_shot",
    "linear_probe": "linear_probe",
    "lora": "lora",
}
ALL_SPLITS = [SplitType.RANDOM, SplitType.MODULO, SplitType.CONTIGUOUS]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def _to_markdown(table: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table (no extra deps)."""

    def fmt(v: object) -> str:
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    header = "| " + " | ".join(table.columns) + " |"
    sep = "| " + " | ".join("---" for _ in table.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def summarize_method(per_assay: pd.DataFrame, method: str) -> list[pd.DataFrame]:
    """Build one summary row per CV split for a method's per-assay frame."""
    rows = []
    if "split_type" in per_assay.columns:
        for split in per_assay["split_type"].unique():
            subset = per_assay[per_assay["split_type"] == split]
            rows.append(build_summary_table(subset, method, str(split)))
    else:
        # Zero-shot: no splits — report the same numbers under each split.
        for split in ALL_SPLITS:
            rows.append(build_summary_table(per_assay, method, str(split)))
    return rows


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    rows: list[pd.DataFrame] = []
    for method, subdir in METHOD_DIRS.items():
        per_assay_path = args.results_dir / subdir / "per_assay.csv"
        if not per_assay_path.exists():
            logger.warning("No results for %s (%s missing); skipping", method, per_assay_path)
            continue
        per_assay = pd.read_csv(per_assay_path)
        if per_assay.empty:
            logger.warning("%s per_assay.csv is empty; skipping", method)
            continue
        rows.extend(summarize_method(per_assay, method))
        logger.info("Summarized %s (%d assay rows)", method, len(per_assay))

    if not rows:
        logger.error("No results found under %s; nothing to write", args.results_dir)
        return

    table = pd.concat(rows, ignore_index=True)[SUMMARY_COLUMNS]
    csv_path = args.results_dir / "summary_table.csv"
    md_path = args.results_dir / "summary_table.md"
    table.to_csv(csv_path, index=False)
    md_path.write_text(_to_markdown(table) + "\n")

    logger.info("Final results table:\n%s", table.to_string(index=False))
    logger.info("Wrote %s and %s", csv_path, md_path)


if __name__ == "__main__":
    main()
