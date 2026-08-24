# Linear probe (frozen ESM-2 + MLP head) — results

## Configuration

| | |
|---|---|
| Method | Frozen ESM-2 embeddings + 2-layer MLP head (`[256, 64]`, ReLU, dropout 0.1) |
| Representation | `concat([embedding[i], one_hot(wt), one_hot(mt)])` → `hidden + 40` |
| Loss / optimizer | MSE, AdamW (lr 1e-3, wd 1e-2), cosine schedule with 10% warmup |
| Early stopping | val Spearman, patience 10, best checkpoint restored |
| Training | per assay, per CV fold, seeds 42/43/44; frozen backbone shared across folds |
| CV schemes | random, modulo, contiguous (ProteinGym published folds) |
| Model | `facebook/esm2_t30_150M_UR50D` (iterate), 650M for the headline |
| Device | auto: `mps` → `cpu` → `cuda` |

## Status

The pipeline is **fully implemented and offline-tested** (`tests/test_linear_probe.py`,
`tests/test_trainer.py`, and the end-to-end `tests/test_run_scripts.py::test_run_linear_probe_smoke`,
which runs data → split → train → eval → aggregate → CSV on a tiny local ESM model).
The **live numbers are produced on a HuggingFace-reachable machine** (this repo was
built in a sandbox whose egress blocks HuggingFace + the ProteinGym data host), so no
fabricated Spearman values are recorded here.

## Reproduce

```bash
python scripts/download_data.py --config configs/data/starter_10.yaml --output-dir data/proteingym
python scripts/run_linear_probe.py \
    --data-config configs/data/starter_10.yaml \
    --model-config configs/model/esm2_150m.yaml \
    --train-config configs/training/linear_probe.yaml \
    --seeds 42 43 44 --output-dir results/linear_probe/
```

Outputs `results/linear_probe/folds.csv` (one row per assay×split×fold×seed) and
`results/linear_probe/per_assay.csv` (mean over folds/seeds per assay×split). Then
`python scripts/make_results_table.py` folds these into the headline table. The
success criterion is that the probe **beats zero-shot** on per-assay mean Spearman.

### Per-assay results (fill after run)

| assay_id | uniprot_id | selection_type | split_type | spearman | ndcg_top_10pct |
|---|---|---|---|---|---|
| _pending live run_ | | | | | |
