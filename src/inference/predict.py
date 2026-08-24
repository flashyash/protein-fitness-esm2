"""Score (sequence, mutation) pairs using a trained model or the zero-shot scorer.

Supports three prediction modes:
  1. Single mutation: returns one score.
  2. All mutations at a position: returns a 20-row DataFrame.
  3. All single mutations across the whole protein: returns an ``[L x 20]`` heatmap.

Works uniformly across the three model families in this project:
  * ``MaskedMarginalsScorer`` (zero-shot) — exposes ``score_position``.
  * ``LinearProbe`` / ``LoRAFitnessModel`` (supervised) — expose
    ``extract_embeddings`` + ``forward``.
Higher score = more fit, by convention. Wild-type substitutions score 0.
"""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
import torch

from src.models.zero_shot import AMINO_ACIDS

logger = logging.getLogger(__name__)

AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
_MUTATION_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def parse_mutation(mutation_str: str) -> tuple[int, str, str]:
    """Parse a mutation string ``{wt}{1_indexed_pos}{mt}`` (e.g. ``A123G``).

    Returns:
        Tuple ``(position_0indexed, wt_aa, mt_aa)``.

    Raises:
        ValueError: If ``mutation_str`` does not match the expected format.
    """
    match = _MUTATION_RE.match(mutation_str.strip())
    if not match:
        raise ValueError(f"Invalid mutation string: {mutation_str!r} (expected e.g. 'A123G')")
    wt, pos, mt = match.groups()
    return int(pos) - 1, wt, mt


def _is_supervised(model: object) -> bool:
    return hasattr(model, "extract_embeddings") and hasattr(model, "forward")


def _score_batch(
    sequence: str, positions: list[int], wt_aas: list[str], mt_aas: list[str], model: object
) -> np.ndarray:
    """Score a batch of substitutions (0-indexed positions) with any supported model."""
    if _is_supervised(model):
        device = next(model.parameters()).device  # type: ignore[attr-defined]
        emb = model.extract_embeddings(sequence)
        pos_t = torch.tensor(positions, dtype=torch.long, device=device)
        wt_t = torch.tensor([AA_TO_IDX[a] for a in wt_aas], dtype=torch.long, device=device)
        mt_t = torch.tensor([AA_TO_IDX[a] for a in mt_aas], dtype=torch.long, device=device)
        model.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            preds = model(emb, pos_t, wt_t, mt_t)
        return preds.detach().cpu().numpy()

    if hasattr(model, "score_position"):
        scores = []
        cache: dict[int, dict[str, float]] = {}
        for pos0, wt, mt in zip(positions, wt_aas, mt_aas):
            if pos0 not in cache:
                cache[pos0] = model.score_position(sequence, pos0)  # type: ignore[attr-defined]
            log_probs = cache[pos0]
            scores.append(log_probs[mt] - log_probs[wt])
        return np.asarray(scores, dtype=float)

    raise TypeError(f"Unsupported model type: {type(model)!r}")


def score_single_mutation(sequence: str, mutation_str: str, model: object) -> float:
    """Score a single substitution mutation (higher = more fit)."""
    pos0, wt, mt = parse_mutation(mutation_str)
    if pos0 < 0 or pos0 >= len(sequence):
        raise ValueError(f"Position {pos0 + 1} out of range for length {len(sequence)}")
    if sequence[pos0] != wt:
        raise ValueError(f"Wild-type {wt} != sequence[{pos0 + 1}]={sequence[pos0]}")
    if wt == mt:
        return 0.0
    return float(_score_batch(sequence, [pos0], [wt], [mt], model)[0])


def score_position(sequence: str, position_1indexed: int, model: object) -> pd.DataFrame:
    """Score all 20 amino acids at a position.

    Returns:
        DataFrame with columns ``[amino_acid, score]``, 20 rows sorted by score
        descending. The wild-type amino acid scores 0.
    """
    pos0 = position_1indexed - 1
    if pos0 < 0 or pos0 >= len(sequence):
        raise ValueError(f"Position {position_1indexed} out of range for length {len(sequence)}")
    wt = sequence[pos0]
    variants = [aa for aa in AMINO_ACIDS if aa != wt]
    scores = _score_batch(sequence, [pos0] * len(variants), [wt] * len(variants), variants, model)
    rows = [{"amino_acid": wt, "score": 0.0}]
    rows += [{"amino_acid": aa, "score": float(s)} for aa, s in zip(variants, scores)]
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def score_full_heatmap(sequence: str, model: object) -> np.ndarray:
    """Score all ``L x 20`` single substitutions.

    Returns:
        Float array of shape ``[L, 20]`` (axis 1 ordered by ``AMINO_ACIDS``).
        Wild-type positions score 0.
    """
    positions, wt_aas, mt_aas, coords = [], [], [], []
    for pos0, wt in enumerate(sequence):
        if wt not in AA_TO_IDX:
            continue
        for j, mt in enumerate(AMINO_ACIDS):
            if mt == wt:
                continue
            positions.append(pos0)
            wt_aas.append(wt)
            mt_aas.append(mt)
            coords.append((pos0, j))
    scores = _score_batch(sequence, positions, wt_aas, mt_aas, model)
    heatmap = np.zeros((len(sequence), len(AMINO_ACIDS)), dtype=float)
    for (i, j), s in zip(coords, scores):
        heatmap[i, j] = s
    return heatmap
