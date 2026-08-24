"""Test the final results-table builder against synthetic per-method result CSVs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_supervised(path: Path) -> None:
    rows = []
    for split in ("random", "modulo", "contiguous"):
        rows += [
            {
                "assay_id": "A",
                "uniprot_id": "U1",
                "selection_type": "Stability",
                "split_type": split,
                "spearman": 0.5,
                "ndcg_top_10pct": 0.7,
            },
            {
                "assay_id": "B",
                "uniprot_id": "U2",
                "selection_type": "Activity",
                "split_type": split,
                "spearman": 0.7,
                "ndcg_top_10pct": 0.9,
            },
        ]
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path / "per_assay.csv", index=False)


def _write_zero_shot(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "assay_id": "A",
                "uniprot_id": "U1",
                "selection_type": "Stability",
                "n_mutations": 100,
                "spearman": 0.4,
                "ndcg_top_10pct": 0.6,
            },
            {
                "assay_id": "B",
                "uniprot_id": "U2",
                "selection_type": "Activity",
                "n_mutations": 100,
                "spearman": 0.3,
                "ndcg_top_10pct": 0.5,
            },
        ]
    ).to_csv(path / "per_assay.csv", index=False)


def test_results_table_end_to_end(tmp_path) -> None:
    results = tmp_path / "results"
    _write_zero_shot(results / "zero_shot")
    _write_supervised(results / "linear_probe")
    _write_supervised(results / "lora")

    proc = subprocess.run(
        [sys.executable, "scripts/make_results_table.py", "--results-dir", str(results)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]

    table = pd.read_csv(results / "summary_table.csv")
    # 3 methods x 3 splits = 9 rows.
    assert len(table) == 9
    assert set(table["Method"]) == {"zero_shot", "linear_probe", "lora"}
    assert set(table["CV Split"]) == {"random", "modulo", "contiguous"}
    # Per-assay mean for supervised = mean(0.5, 0.7) = 0.6.
    lp = table[(table["Method"] == "linear_probe") & (table["CV Split"] == "random")].iloc[0]
    assert lp["Per-Assay Mean Spearman"] == 0.6
    assert (results / "summary_table.md").exists()


def test_missing_method_skipped(tmp_path) -> None:
    results = tmp_path / "results"
    _write_supervised(results / "linear_probe")  # only one method present
    proc = subprocess.run(
        [sys.executable, "scripts/make_results_table.py", "--results-dir", str(results)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    table = pd.read_csv(results / "summary_table.csv")
    assert set(table["Method"]) == {"linear_probe"}
    assert len(table) == 3
