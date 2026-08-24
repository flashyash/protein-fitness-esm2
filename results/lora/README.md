# LoRA fine-tuning (ESM-2 + adapters + MLP head) — results

## Configuration

| | |
|---|---|
| Method | LoRA adapters on ESM-2 attention **query + value** projections + MLP head |
| LoRA | rank 8, alpha 16, dropout 0.05 (ablate r ∈ {4, 16} later) |
| Head | same 2-layer MLP as the linear probe (`[256, 64]`, dropout 0.1) |
| Optimizer | AdamW, two groups — LoRA lr 1e-4, head lr 1e-3, wd 1e-2; cosine + 10% warmup |
| Early stopping | val Spearman, patience 5, best checkpoint restored |
| Training | per assay, per CV fold, seeds 42/43/44; embeddings recomputed each step |
| CV schemes | random, modulo, contiguous (ProteinGym published folds) |
| Model | `facebook/esm2_t30_150M_UR50D` (iterate), 650M for the headline |
| Device | auto: `mps` → `cpu` → `cuda` |

## Status

Fully implemented and **offline-tested** (`tests/test_lora.py` verifies that only the
LoRA adapters + head are trainable, the two-LR param groups, grad-enabled embedding
extraction, and that a training step reduces loss; `tests/test_run_scripts.py::test_run_lora_smoke`
runs the whole sweep end-to-end on a tiny local ESM model). The **live numbers are
produced on a HuggingFace-reachable machine** — none are fabricated here.

## Reproduce

```bash
python scripts/download_data.py --config configs/data/starter_10.yaml --output-dir data/proteingym
python scripts/run_lora.py \
    --data-config configs/data/starter_10.yaml \
    --model-config configs/model/esm2_150m.yaml \
    --train-config configs/training/lora.yaml \
    --seeds 42 43 44 --output-dir results/lora/
```

Outputs `folds.csv` + `per_assay.csv` (same schema as the linear probe). LoRA is
expected to be the strongest method; the headline comparison is built by
`scripts/make_results_table.py`. For 650M, enable gradient checkpointing and reduce
batch size if memory-bound.

### Per-assay results (fill after run)

| assay_id | uniprot_id | selection_type | split_type | spearman | ndcg_top_10pct |
|---|---|---|---|---|---|
| _pending live run_ | | | | | |
