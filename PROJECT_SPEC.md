# Protein Fitness Prediction with ESM-2 — Project Spec

## Goal

Build a supervised protein mutation effect predictor by fine-tuning ESM-2 on Deep Mutational Scanning (DMS) data from the ProteinGym benchmark. Compare three approaches — ESM-2 zero-shot (masked-marginals scoring), a linear probe on frozen ESM-2 embeddings, and LoRA fine-tuning of ESM-2 — across all three ProteinGym supervised CV schemes (random, modulo, contiguous). Deploy as a public Gradio demo.

The success criterion is *not* beating SOTA on the leaderboard. The success criterion is a rigorously evaluated, reproducible pipeline that demonstrably beats ESM-2 zero-shot via supervised fine-tuning, with engineering quality that an ML hiring manager would respect.

## Non-negotiable principles

These are project-level constraints. Any code that violates these should be flagged, not silently accepted.

1. **No silent leakage.** Every train/test split must be auditable. If a mutation in the test set has its wild-type position appearing in the training set, that must be a deliberate choice, not an accident.
2. **Reproducibility from a single command.** `make reproduce` (or equivalent) must run the full pipeline end-to-end from a fresh clone, given a downloaded dataset. Seeds set everywhere randomness exists.
3. **Config-driven, not hardcoded.** All hyperparameters, paths, model choices in YAML configs. No magic numbers in `.py` files.
4. **Experiment tracking from day one.** Every training run logs to Weights & Biases with the config hash, dataset version, and git commit SHA.
5. **Per-assay results, not just aggregates.** ProteinGym performance varies enormously by assay. Reporting only the mean hides this. Every results table shows per-assay Spearman + the aggregate.
6. **Honest baselines.** The zero-shot baseline must use the exact masked-marginals scoring from ESM-1v (Meier et al. 2021), not a simplified version. This is the standard the field uses; getting it wrong invalidates the comparison.

## Repo structure

```
protein-fitness-esm2/
├── README.md                  # Project overview, results, demo link
├── PROJECT_SPEC.md            # This file
├── pyproject.toml             # Dependencies, project metadata
├── Dockerfile                 # Reproducible env
├── Makefile                   # Common commands
├── configs/
│   ├── data/
│   │   ├── starter_10.yaml    # The 10-assay starter subset
│   │   └── full_217.yaml      # Full ProteinGym sub. benchmark
│   ├── model/
│   │   ├── esm2_150m.yaml
│   │   └── esm2_650m.yaml
│   ├── training/
│   │   ├── linear_probe.yaml
│   │   └── lora.yaml
│   └── eval/
│       ├── random.yaml
│       ├── modulo.yaml
│       └── contiguous.yaml
├── src/
│   ├── data/
│   │   ├── proteingym.py      # Load ProteinGym DMS assays
│   │   ├── splits.py          # Random / modulo / contiguous splits
│   │   └── tokenize.py        # ESM-2 tokenization helpers
│   ├── models/
│   │   ├── zero_shot.py       # Masked-marginals scoring
│   │   ├── linear_probe.py    # Frozen ESM-2 + MLP head
│   │   └── lora.py            # LoRA fine-tuning
│   ├── train/
│   │   ├── trainer.py         # Single training loop, model-agnostic
│   │   └── callbacks.py       # Eval, checkpointing, W&B logging
│   ├── eval/
│   │   ├── metrics.py         # Spearman, NDCG@10%
│   │   └── aggregate.py       # Per-assay + UniProt-level aggregation
│   └── inference/
│       └── predict.py         # Score a (sequence, mutation) pair
├── scripts/
│   ├── download_data.py       # Pulls ProteinGym data
│   ├── run_zero_shot.py
│   ├── run_linear_probe.py
│   ├── run_lora.py
│   └── make_results_table.py
├── tests/
│   ├── test_splits.py         # Asserts no leakage
│   ├── test_zero_shot.py      # Asserts our zero-shot matches published ESM-2 numbers within tolerance
│   └── test_metrics.py
├── app/
│   ├── app.py                 # Gradio app for HF Spaces
│   └── README.md              # Spaces deployment notes
├── notebooks/
│   └── 01_data_exploration.ipynb  # ONLY for exploration, never for results
└── results/
    └── (populated by runs, gitignored except summary tables)
```

## Data layer

### Dataset

ProteinGym DMS substitution benchmark, downloaded from the official `OATML-Markslab/ProteinGym` GitHub repo.

### Starter 10-assay subset

Pick 2 assays from each of these functional categories (use ProteinGym's own `Selection_Type` field):
- Stability
- Activity
- Binding
- Expression
- OrganismalFitness

Prefer assays with:
- MSA depth diversity (mix of deep and shallow)
- Sequence length under 500 residues (training speed)
- At least 1500 mutations measured (statistical power)

The exact 10 assays go in `configs/data/starter_10.yaml` with comments justifying each pick.

### Splits

For each DMS, implement all three ProteinGym CV schemes:
- **Random:** 5-fold random over mutations.
- **Modulo:** every 5th position by sequence position. Tests positional generalization.
- **Contiguous:** test set is a contiguous 20% block of the protein. Hardest.

Use ProteinGym's published split files where available (they ship `_fold_random_5.csv`, `_fold_modulo_5.csv`, `_fold_contiguous_5.csv` for each DMS). **Do not invent your own splits** — using their splits is what makes your numbers comparable.

Tests in `tests/test_splits.py` must assert:
- No mutation appears in both train and test for any fold
- Fold sizes are within expected tolerance
- Contiguous splits have contiguous test positions

## Model layer

### Zero-shot (ESM-2 masked-marginals)

Implementation must follow Meier et al. 2021 ("Language models enable zero-shot prediction..."). For a mutation at position `i` from wild-type amino acid `wt` to mutant `mt`:

```
score(mt | seq) = log P(seq[i] = mt | seq with position i masked)
                - log P(seq[i] = wt | seq with position i masked)
```

A single forward pass per mutated position, then look up the relevant logit pair. Vectorize across positions for a protein. Cache per-protein forward passes — every mutation at position `i` shares the same forward pass.

### Linear probe

Frozen ESM-2 backbone. Extract per-residue embeddings for the wild-type sequence. Mutation representation: concatenate `[embedding[i], one_hot(wt), one_hot(mt)]`. MLP head: 2 hidden layers, ReLU, dropout 0.1. Predict scalar fitness, MSE loss. Trained per-assay (one head per DMS).

### LoRA

LoRA via the `peft` library. Apply to ESM-2's attention query and value projections. Rank: start at 8, ablate 4 and 16 later. Same head architecture as linear probe, but the LoRA layers are also trainable. Trained per-assay.

LR: 1e-4 for LoRA params, 1e-3 for head. AdamW. Cosine schedule, 10% warmup. Up to 30 epochs with early stopping on val Spearman (patience 5).

### Critical implementation notes

- ESM-2 from `transformers.EsmModel` and `transformers.EsmForMaskedLM`. Use the same tokenizer the model was pretrained with.
- ESM-2 prepends a `<cls>` token. Position indexing must account for this. **This is the single most common bug** in ESM-based pipelines. Write a test for it.
- Mixed precision (`bf16` if available, else `fp16`).
- Gradient checkpointing for 650M to fit reasonable batch sizes.

## Eval layer

### Metrics

- **Spearman rank correlation** between predicted scores and experimental fitness, per assay.
- **NDCG@10%** — implemented from scratch, not from sklearn (sklearn's version doesn't match the ProteinGym formulation).
- **AUC** when the assay has a binary clinical label available.

### Aggregation

Report results three ways, following the ProteinGym paper:
1. **Per-assay** (the table with all 10 rows)
2. **Per-UniProt** (averaging across assays that share a UniProt ID, to avoid bias from over-represented proteins)
3. **Per functional category** (mean within each of the 5 categories, then mean across categories)

### Results table

Final results table has columns: `Method | CV Split | Per-Assay Mean Spearman | Per-UniProt Mean | Per-Category Mean | NDCG@10%`. Rows for each (method, CV split) combination = 9 rows.

## Training

- One trainer class, three thin wrapper scripts. Don't write three trainers.
- Per-assay training (each DMS gets its own model). At eval time, results are aggregated across assays.
- Every run logs to W&B: hyperparameters, train/val curves, predictions vs experimental on val, final metrics.
- Save best checkpoint by val Spearman. Final eval uses best checkpoint on held-out test fold.
- Seeds: torch, numpy, python random. Run each experiment with 3 seeds for the headline table; show mean ± std.

## Deployment

Gradio app on Hugging Face Spaces. Free tier is fine.

App features:
- Text input for protein sequence (with example sequences pre-loaded)
- Predict fitness for either:
  - A single specified mutation
  - All single mutations at a chosen position (returns a 20-row table)
  - All single mutations across the whole protein (returns a heatmap of shape [L × 20])
- Show the model's confidence and which assay it was trained on (the demo uses a small set of pretrained per-assay models, since per-assay is the project's setup)
- Link back to the GitHub repo, with the writeup

The deployed model is the LoRA-tuned ESM-2 650M, picking the per-assay model whose training protein is most similar to the input (or letting the user pick).

## Out of scope (be explicit so we don't drift)

- MSA-based models (EVE, Tranception). Single-sequence only.
- Structure-aware models (S3F, VenusREM).
- Indels. Substitutions only.
- Multi-mutation predictions. Single substitutions only for v1.
- Training a multi-task model across assays. Per-assay for v1.

These are all reasonable extensions. They go in the "Future Work" section of the writeup.

## Coding conventions

- Python 3.11+
- Type hints required on all public functions
- `ruff` for linting, `black` for formatting
- Docstrings on every module and every public function
- No `print` statements — use `logging`
- No notebooks for results, ever. Notebooks are for exploration only and are not part of the reproducibility path.

## Dependencies

Core:
- `torch>=2.1`
- `transformers>=4.40`
- `peft>=0.10` (for LoRA)
- `accelerate` (for training utilities)
- `wandb` (experiment tracking)
- `hydra-core` (config management) OR `omegaconf` + manual dispatch — pick one and stick with it
- `gradio` (deployment)

Data/eval:
- `pandas`, `numpy`, `scipy` (Spearman)
- `pyyaml`

Dev:
- `ruff`, `black`, `pytest`, `pre-commit`

Pin versions in `pyproject.toml`. Generate a `requirements-lock.txt` for the Docker build.

## Documentation requirements

The README must include, in order:
1. One-paragraph project description
2. The headline results table
3. Live demo link
4. Setup / reproduction instructions (3 commands max from clone to results)
5. Architecture diagram (a simple mermaid or ASCII flow is fine)
6. Methods summary (~300 words)
7. Limitations and future work
8. Citations to ProteinGym, ESM-2, LoRA, ESM-1v

The writeup is the *deliverable*. Code that isn't reflected in the README doesn't exist as far as recruiters are concerned.
