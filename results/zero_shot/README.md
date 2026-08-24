# Zero-shot (ESM-2 masked-marginals) — Phase 3 results

## Model & configuration

| | |
|---|---|
| Method | ESM-2 zero-shot, masked-marginals (Meier et al. 2021) |
| Model | `facebook/esm2_t30_150M_UR50D` (150M) for calibration/iteration |
| Scoring | `log P(mt \| masked) − log P(wt \| masked)`, `F.log_softmax`, one masked forward pass per position, per-position cache, batched (default 8, auto-reduce on `RuntimeError`) |
| Precision | float32 (MPS fp16/bf16 support is uneven) |
| Device | auto: `mps` on Apple Silicon → `cpu` → `cuda`; overridable with `--device` |
| Assays | 10 (`configs/data/starter_10.yaml`), 2 per functional category |

## Calibration target (BLAT_ECOLX_Stiffler_2015)

Read directly from ProteinGym's per-DMS Spearman table
(`benchmarks/DMS_zero_shot/substitutions/Spearman/DMS_substitutions_Spearman_DMS_level.csv`),
**not hardcoded** — id column `DMS ID`, model column `ESM2 (150M)`:

| Model | Published Spearman |
|---|---|
| ESM2 (150M) | **0.661** |
| ESM2 (650M) | 0.731 |

`tests/test_zero_shot.py::test_blat_calibration` asserts our Spearman is within
±0.02 of the published 150M value (0.661).

## Status of the numbers in this file

The **code path is fully validated**; the **live numbers are pending a run on a
HuggingFace-reachable machine**. This is an environment constraint, stated plainly:

- This work was implemented in a remote Linux sandbox whose egress policy **blocks
  `huggingface.co` and the ProteinGym data host** (`marks.hms.harvard.edu`) — both
  return `403` at the proxy. PyPI and `raw.githubusercontent.com` are allowed.
- Therefore the **real ESM-2 weights and the ProteinGym assay CSVs could not be
  downloaded here**, so the 10-assay run and the live BLAT calibration could not be
  executed in this environment. No fabricated Spearman numbers are recorded below.

What **was** verified here (all green):

- `pytest tests/test_splits.py tests/test_metrics.py tests/test_zero_shot.py`
  → **29 passed**, calibration test **skips cleanly** (with reason) when weights/data
  are unavailable. The scorer tests run the full masked-marginals machinery against a
  **tiny, locally-instantiated ESM-2** (random weights, no download): `<cls>` offset,
  `log_softmax`, wt→wt score = 0, batch-size invariance, per-position caching
  (1 forward pass per position), and wt-mismatch skipping.
- `scripts/run_zero_shot.py` end-to-end on a synthetic 2-assay dataset + tiny model:
  produces `per_assay.csv` (correct columns) and `aggregate.csv` (3 rows) with finite
  metrics — proving the load → score → metric → aggregate → write pipeline.
- `ruff` + `black` clean on all Phase 3 modules.

## Reproducing the live numbers (on the Apple Silicon machine)

```bash
# 1. Data (reaches GitHub for the reference CSV + the ProteinGym data host for zips).
#    If the default archive URLs 404, pass --subs-url/--folds-url from the ProteinGym
#    release page for the version in starter_10.yaml.
python scripts/download_data.py --config configs/data/starter_10.yaml \
                                --output-dir data/proteingym

# 2. Calibration first (the most important check).
python -m pytest tests/test_zero_shot.py::test_blat_calibration -v -m integration

# 3. Full 10-assay run (auto-selects MPS).
python scripts/run_zero_shot.py --config configs/data/starter_10.yaml \
                                --model facebook/esm2_t30_150M_UR50D \
                                --output results/zero_shot/ --batch-size 8
```

After step 3, fill the tables below from `per_assay.csv` / `aggregate.csv`:

### Per-assay Spearman (fill after run)

| assay_id | uniprot_id | selection_type | n_mutations | spearman | ndcg_top_10pct |
|---|---|---|---|---|---|
| _pending live run_ | | | | | |

### Aggregate (fill after run)

| aggregation | spearman | ndcg_top_10pct |
|---|---|---|
| per_assay_mean | _pending_ | |
| per_uniprot_mean | _pending_ | |
| per_category_mean | _pending_ | |

- **Total runtime:** _record from the run log_ (device: MPS)
- **Calibration result:** _record `got` vs `published 0.661`, diff, pass/fail_
