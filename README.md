# Protein Fitness Prediction with ESM-2

Fine-tuning ESM-2 on ProteinGym deep mutational scanning data to predict the effect of single amino-acid substitutions on protein fitness. Three approaches are compared — zero-shot masked-marginals scoring, a linear probe on frozen ESM-2 embeddings, and LoRA fine-tuning — across all three ProteinGym cross-validation schemes (random, modulo, contiguous). The goal is a rigorously evaluated, reproducible pipeline that demonstrably beats the zero-shot baseline via supervised fine-tuning.

## Results

*Populated by `make results` after the training runs complete (see Setup). The
numbers below are produced on a machine with network access to HuggingFace +
ProteinGym; the pipeline itself is fully implemented and tested.*

| Method | CV Split | Per-Assay Spearman | Per-UniProt | Per-Category | NDCG@10% |
|---|---|---|---|---|---|
| Zero-shot | random | — | — | — | — |
| Zero-shot | modulo | — | — | — | — |
| Zero-shot | contiguous | — | — | — | — |
| Linear probe | random | — | — | — | — |
| Linear probe | modulo | — | — | — | — |
| Linear probe | contiguous | — | — | — | — |
| LoRA | random | — | — | — | — |
| LoRA | modulo | — | — | — | — |
| LoRA | contiguous | — | — | — | — |

## Demo

*Gradio demo link will be added after deployment.*

## Setup

```bash
git clone https://github.com/flashyash/protein-fitness-esm2
cd protein-fitness-esm2
pip install -e ".[dev]"
make download-data     # fetches ProteinGym metadata + the 10 starter assays
make reproduce         # zero-shot -> linear probe -> LoRA -> results table
```

`make reproduce` runs each stage in turn and writes `results/summary_table.{csv,md}`.
The individual stages (all config-driven — hyperparameters live in `configs/`, not
in code):

```bash
python scripts/run_zero_shot.py     --config configs/data/starter_10.yaml
python scripts/run_linear_probe.py  --data-config configs/data/starter_10.yaml \
    --model-config configs/model/esm2_150m.yaml \
    --train-config configs/training/linear_probe.yaml --seeds 42 43 44
python scripts/run_lora.py          --data-config configs/data/starter_10.yaml \
    --model-config configs/model/esm2_150m.yaml \
    --train-config configs/training/lora.yaml --seeds 42 43 44
python scripts/make_results_table.py --results-dir results/
```

Device is auto-selected (`mps` on Apple Silicon → `cpu` → `cuda`); override with
`--device`. Iterate on ESM-2 150M and run the headline table on 650M
(`configs/model/esm2_650m.yaml`). Add `--wandb` to any training script to log to
Weights & Biases (off by default; `WANDB_MODE=offline` is respected).

The full test suite is offline and needs no model downloads:

```bash
pytest -m "not integration"   # unit + offline end-to-end (tiny local ESM models)
pytest -m integration         # BLAT zero-shot calibration (needs HF + data)
```

## Architecture

```
Input sequence + mutation
         │
         ▼
   ESM-2 backbone
  (facebook/esm2_t*)
         │
    ┌────┴────┐
    │         │
Zero-shot  Per-residue
masked-    embeddings
marginals       │
    │      ┌───┴───┐
    │  Linear   LoRA
    │  probe    fine-tune
    │      │       │
    └──────┴───────┘
              │
         Scalar fitness score
              │
         Spearman / NDCG vs DMS labels
```

## Methods

**Zero-shot:** For each mutation (position i, wild-type wt → mutant mt), we compute `log P(mt | seq_masked_at_i) - log P(wt | seq_masked_at_i)` using ESM-2's masked language model head. One forward pass per position; all mutations at position i share that pass. This is the masked-marginals scoring from Meier et al. 2021 (ESM-1v).

**Linear probe:** ESM-2 weights are frozen. We extract the last-layer embedding for each residue of the wild-type sequence, form a mutation representation `[embedding_i, one_hot(wt), one_hot(mt)]`, and train a 2-layer MLP to predict scalar fitness via MSE loss. One probe trained per assay.

**LoRA fine-tuning:** Low-rank adapters (rank 8, applied to Q and V projections) are added to ESM-2 and trained jointly with the MLP head. LoRA layers use lr=1e-4; head uses lr=1e-3. Early stopping on validation Spearman (patience 5). One model trained per assay.

All methods are evaluated under three ProteinGym CV schemes: random (interpolation), modulo (positional generalization), and contiguous (hardest — extrapolation to unseen sequence regions). Results are reported per-assay, per-UniProt, and per-functional-category.

## Limitations and Future Work

- Single substitutions only; multi-mutation fitness landscapes are out of scope.
- Per-assay models; no cross-assay transfer.
- Single-sequence inputs only; MSA-based models (EVE, Tranception) and structure-aware models (S3F) are not compared.
- Starter subset uses 10 assays; full ProteinGym (217 assays) evaluation is planned.

## Citations

- **ProteinGym:** Notin et al. 2023. *ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design.*
- **ESM-2:** Lin et al. 2023. *Evolutionary-scale prediction of atomic-level protein structure with a language model.* Science.
- **ESM-1v / masked-marginals:** Meier et al. 2021. *Language models enable zero-shot prediction of the effects of mutations on protein function.* NeurIPS.
- **LoRA:** Hu et al. 2022. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
