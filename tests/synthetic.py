"""Helpers to build a tiny local ESM model and a synthetic ProteinGym data dir.

Used by the offline runner smoke tests (linear probe, LoRA, zero-shot). Nothing
here touches the network: the model has random weights instantiated from a config,
and the data is generated in-process.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ESM_VOCAB = [
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "L",
    "A",
    "G",
    "V",
    "S",
    "E",
    "R",
    "T",
    "I",
    "D",
    "P",
    "K",
    "Q",
    "N",
    "F",
    "Y",
    "M",
    "H",
    "W",
    "C",
    "X",
    "B",
    "U",
    "Z",
    "O",
    ".",
    "-",
    "<null_1>",
    "<mask>",
]
AAS = "ACDEFGHIKLMNPQRSTVWY"


def build_tiny_esm(model_dir: Path, masked_lm: bool = False, hidden: int = 16) -> Path:
    """Save a tiny random ESM model + tokenizer to ``model_dir`` (no download)."""
    from transformers import EsmConfig, EsmForMaskedLM, EsmModel, EsmTokenizer

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "vocab.txt").write_text("\n".join(ESM_VOCAB) + "\n")
    EsmTokenizer(str(model_dir / "vocab.txt")).save_pretrained(str(model_dir))

    torch.manual_seed(0)
    config = EsmConfig(
        vocab_size=len(ESM_VOCAB),
        hidden_size=hidden,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
        pad_token_id=1,
        mask_token_id=32,
    )
    model = EsmForMaskedLM(config) if masked_lm else EsmModel(config)
    model.save_pretrained(str(model_dir))
    return model_dir


def build_synthetic_data_dir(
    data_dir: Path,
    assays: dict[str, tuple[str, str]],
    seq_len: int = 30,
    n_per_assay: int = 80,
    seed: int = 0,
) -> Path:
    """Create a ProteinGym-style data dir (reference + assays/ + folds/).

    Args:
        data_dir: Destination root.
        assays: Mapping ``dms_id -> (uniprot_id, coarse_selection_type)``.
        seq_len: Wild-type sequence length for every synthetic assay.
        n_per_assay: Number of single-substitution measurements per assay.
        seed: RNG seed.

    Returns:
        ``data_dir``.
    """
    data_dir = Path(data_dir)
    (data_dir / "assays").mkdir(parents=True, exist_ok=True)
    (data_dir / "folds").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ref_rows = []

    for dms_id, (uniprot, category) in assays.items():
        sequence = "".join(rng.choice(list(AAS), size=seq_len))
        seen = set()
        rows = []
        while len(rows) < n_per_assay:
            pos0 = int(rng.integers(0, seq_len))
            wt = sequence[pos0]
            mt = rng.choice([a for a in AAS if a != wt])
            mutant = f"{wt}{pos0 + 1}{mt}"
            if mutant in seen:
                continue
            seen.add(mutant)
            rows.append({"mutant": mutant, "DMS_score": float(rng.standard_normal()), "_pos": pos0})
        df = pd.DataFrame(rows)
        df[["mutant", "DMS_score"]].to_csv(data_dir / "assays" / f"{dms_id}.csv", index=False)

        pos = df["_pos"].to_numpy()
        n_pos = seq_len
        block = max(1, int(np.ceil(n_pos / 5)))
        folds = pd.DataFrame(
            {
                "mutant": df["mutant"],
                "fold_random_5": rng.integers(0, 5, size=len(df)),
                "fold_modulo_5": pos % 5,
                "fold_contiguous_5": np.minimum(pos // block, 4),
            }
        )
        folds.to_csv(data_dir / "folds" / f"{dms_id}.csv", index=False)

        ref_rows.append(
            {
                "DMS_id": dms_id,
                "UniProt_ID": uniprot,
                "target_seq": sequence,
                "coarse_selection_type": category,
                "seq_len": seq_len,
                "DMS_number_single_mutants": len(df),
            }
        )

    pd.DataFrame(ref_rows).to_csv(data_dir / "DMS_substitutions.csv", index=False)
    return data_dir


def write_config(path: Path, assays: dict[str, tuple[str, str]]) -> Path:
    """Write a data config YAML listing the given assay ids."""
    path = Path(path)
    path.write_text(yaml.safe_dump({"version": "test", "assays": [{"dms_id": k} for k in assays]}))
    return path


def write_model_config(path: Path, model_dir: Path) -> Path:
    """Write a model config YAML pointing at a local model directory."""
    path = Path(path)
    path.write_text(yaml.safe_dump({"model_name": str(model_dir), "embed_layer": "last"}))
    return path
