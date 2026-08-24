"""Run ESM-2 zero-shot masked-marginals scoring across all configured assays.

Zero-shot scoring needs no training and no CV splits: every mutation in an assay
is scored directly from the wild-type sequence. For each assay we compute Spearman
and NDCG@10% between the model's masked-marginal scores and the experimental
DMS scores, then aggregate three ways (per-assay, per-UniProt, per-category).

Example:
    python scripts/run_zero_shot.py \\
        --config configs/data/starter_10.yaml \\
        --model facebook/esm2_t30_150M_UR50D \\
        --output results/zero_shot/ \\
        --batch-size 8
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from src.data.proteingym import load_assays_from_config
from src.eval.metrics import compute_all_metrics
from src.models.zero_shot import MaskedMarginalsScorer, select_device

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/starter_10.yaml"))
    parser.add_argument("--model", default="facebook/esm2_t30_150M_UR50D")
    parser.add_argument("--data-dir", type=Path, default=Path("data/proteingym"))
    parser.add_argument("--output", type=Path, default=Path("results/zero_shot"))
    parser.add_argument("--device", default=None, help="mps | cpu | cuda (default: auto)")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def _aggregate(per_assay: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Build the three-row aggregate table (per-assay / per-UniProt / per-category)."""
    rows = []

    per_assay_mean = {m: per_assay[m].mean() for m in metrics}
    per_assay_mean["aggregation"] = "per_assay_mean"
    per_assay_mean["n_groups"] = len(per_assay)
    rows.append(per_assay_mean)

    uniprot = per_assay.groupby("uniprot_id")[metrics].mean()
    row = {m: uniprot[m].mean() for m in metrics}
    row["aggregation"] = "per_uniprot_mean"
    row["n_groups"] = len(uniprot)
    rows.append(row)

    category = per_assay.groupby("selection_type")[metrics].mean()
    row = {m: category[m].mean() for m in metrics}
    row["aggregation"] = "per_category_mean"
    row["n_groups"] = len(category)
    rows.append(row)

    cols = ["aggregation", "n_groups"] + metrics
    return pd.DataFrame(rows)[cols]


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    device = select_device(args.device)
    logger.info("Loading assays from %s", args.config)
    assays = load_assays_from_config(args.config, data_dir=args.data_dir)

    logger.info("Loading model %s on device %s", args.model, device)
    scorer = MaskedMarginalsScorer(args.model, device=str(device), batch_size=args.batch_size)

    metrics = ["spearman", "ndcg_top_10pct"]
    records: list[dict] = []
    t0 = time.time()
    for assay in assays:
        start = time.time()
        preds = scorer.score_sequence(assay.target_seq, assay.mutations_df)
        scorer.clear_cache()
        scored = assay.mutations_df[assay.mutations_df["mutant"].astype(str).isin(preds.index)]
        y_true = scored["DMS_score"].to_numpy()
        y_pred = scored["mutant"].astype(str).map(preds).to_numpy()
        m = compute_all_metrics(y_true, y_pred)
        records.append(
            {
                "assay_id": assay.assay_id,
                "uniprot_id": assay.uniprot_id,
                "selection_type": assay.selection_type,
                "n_mutations": len(scored),
                "spearman": m["spearman"],
                "ndcg_top_10pct": m["ndcg_top_10pct"],
            }
        )
        logger.info(
            "%-42s spearman=%.4f ndcg=%.4f n=%d (%.1fs)",
            assay.assay_id,
            m["spearman"],
            m["ndcg_top_10pct"],
            len(scored),
            time.time() - start,
        )

    per_assay = pd.DataFrame(records)
    aggregate = _aggregate(per_assay, metrics)

    args.output.mkdir(parents=True, exist_ok=True)
    per_assay.to_csv(args.output / "per_assay.csv", index=False)
    aggregate.to_csv(args.output / "aggregate.csv", index=False)

    logger.info("Total runtime: %.1fs", time.time() - t0)
    logger.info("Per-assay results:\n%s", per_assay.to_string(index=False))
    logger.info("Aggregate:\n%s", aggregate.to_string(index=False))
    logger.info("Wrote %s and %s", args.output / "per_assay.csv", args.output / "aggregate.csv")


if __name__ == "__main__":
    main()
