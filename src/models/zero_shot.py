"""ESM-2 zero-shot fitness scoring via masked-marginals.

Implements the scoring method from Meier et al. 2021 ("Language models enable
zero-shot prediction of the effects of mutations on protein function").

For a single substitution at 0-indexed position ``i`` (wild-type ``wt`` -> mutant
``mt``), the sequence is masked at position ``i`` and scored in a single forward
pass::

    score = log P(mt | seq_masked_at_i) - log P(wt | seq_masked_at_i)

using log-probabilities read directly from ``F.log_softmax`` of the model logits
(never ``log(softmax(...))`` — see PROJECT_SPEC.md). One forward pass per position;
every mutation at that position shares the pass, and per-position results are
cached. For a protein of length L the full mutation set costs at most L forward
passes, batched for throughput.

Device: accepts ``"mps"`` / ``"cpu"`` / ``"cuda"``. When ``device is None`` it
auto-selects ``"mps"`` if available, else ``"cpu"``. Phase 3 runs in float32
throughout (fp16/bf16 support on MPS is uneven).
"""

from __future__ import annotations

import logging

import pandas as pd
import torch
import torch.nn.functional as F

from src.data.proteingym import DMSAssay, parse_mutant
from src.data.tokenize import (
    load_tokenizer,
    mask_position,
    protein_pos_to_token_idx,
    tokenize_sequence,
)

logger = logging.getLogger(__name__)

# Standard 20 amino acids.
AMINO_ACIDS: list[str] = list("ACDEFGHIKLMNPQRSTVWY")


def select_device(device: str | None) -> torch.device:
    """Resolve a device string, defaulting to MPS if available else CPU.

    Args:
        device: One of ``"mps"``, ``"cpu"``, ``"cuda"``, or ``None`` to auto-select.

    Returns:
        A ``torch.device``.
    """
    if device is not None:
        return torch.device(device)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class MaskedMarginalsScorer:
    """Scores single-substitution mutations via ESM-2 masked-marginal log-likelihoods."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        batch_size: int = 8,
    ) -> None:
        """Load an ESM-2 masked LM and its tokenizer.

        Args:
            model_name: HuggingFace model id (e.g. ``facebook/esm2_t30_150M_UR50D``)
                or local path.
            device: Target device string; ``None`` auto-selects MPS/CPU.
            batch_size: Default number of masked positions per forward batch.
        """
        from transformers import EsmForMaskedLM

        self.device = select_device(device)
        self.model_name = model_name
        self.batch_size = batch_size

        self.tokenizer = load_tokenizer(model_name)
        # float32 throughout Phase 3 (MPS fp16/bf16 support is uneven).
        self.model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=torch.float32)
        self.model.eval()
        self.model.to(self.device)

        # Token ids for the 20 standard amino acids, aligned with AMINO_ACIDS.
        self._aa_token_ids = torch.tensor(
            self.tokenizer.convert_tokens_to_ids(AMINO_ACIDS),
            dtype=torch.long,
        )
        # Per-position cache: (sequence, protein_pos_0idx) -> {aa: log_prob}.
        self._cache: dict[tuple[str, int], dict[str, float]] = {}

    # -- classmethod kept for API compatibility with earlier callers ----------
    @classmethod
    def from_pretrained(
        cls, model_name: str, device: str | None = None, batch_size: int = 8
    ) -> MaskedMarginalsScorer:
        """Alias for the constructor (loads from a HuggingFace id or local path)."""
        return cls(model_name, device=device, batch_size=batch_size)

    def clear_cache(self) -> None:
        """Drop all cached per-position log-probabilities."""
        self._cache.clear()

    @torch.inference_mode()
    def _fill_cache(self, sequence: str, positions: list[int]) -> None:
        """Compute and cache masked log-prob dicts for the given 0-indexed positions.

        Positions already in the cache are skipped. Remaining positions are scored
        in batches of ``self.batch_size``; on any ``RuntimeError`` (e.g. an MPS/CUDA
        out-of-memory, which surface differently across backends) the batch size is
        halved and the batch retried, down to size 1.
        """
        todo = [p for p in positions if (sequence, p) not in self._cache]
        if not todo:
            return

        base_ids = tokenize_sequence(self.tokenizer, sequence).to(self.device)  # [1, L+2]
        aa_ids = self._aa_token_ids.to(self.device)

        i = 0
        batch_size = self.batch_size
        while i < len(todo):
            chunk = todo[i : i + batch_size]
            try:
                # Build a [B, L+2] batch, each row masked at one position.
                masked_rows = [
                    mask_position(base_ids, protein_pos, self.tokenizer) for protein_pos in chunk
                ]
                batch = torch.cat(masked_rows, dim=0)
                logits = self.model(batch).logits  # [B, L+2, vocab]

                for row, protein_pos in enumerate(chunk):
                    token_idx = protein_pos_to_token_idx(protein_pos)
                    log_probs = F.log_softmax(logits[row, token_idx], dim=-1)
                    aa_log_probs = log_probs[aa_ids].tolist()
                    self._cache[(sequence, protein_pos)] = dict(zip(AMINO_ACIDS, aa_log_probs))
                i += len(chunk)
            except RuntimeError as exc:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                logger.warning(
                    "Forward pass failed (%s); retrying with batch_size=%d",
                    exc,
                    batch_size,
                )

    def score_position(self, sequence: str, protein_pos: int) -> dict[str, float]:
        """Masked-marginal log-probability of each amino acid at ``protein_pos``.

        Args:
            sequence: Wild-type single-letter amino acid sequence.
            protein_pos: 0-indexed residue position to score.

        Returns:
            Dict mapping each of the 20 standard amino acids to its
            ``log P(aa | sequence masked at protein_pos)``.
        """
        self._fill_cache(sequence, [protein_pos])
        return self._cache[(sequence, protein_pos)]

    def score_sequence(self, sequence: str, mutations_df: pd.DataFrame) -> pd.Series:
        """Score every single substitution in ``mutations_df``.

        Each mutant string (e.g. ``A42G``, 1-indexed per ProteinGym) is scored as
        ``log P(mt) - log P(wt)`` at its masked position. Mutations whose stated
        wild-type residue does not match ``sequence`` are logged and skipped.

        Args:
            sequence: Wild-type single-letter amino acid sequence.
            mutations_df: Frame with a ``mutant`` column.

        Returns:
            Series of scores indexed by the mutant string (skipped mutants absent).
        """
        parsed: list[tuple[str, str, int, str]] = []  # (mutant, wt, pos0, mt)
        positions: set[int] = set()
        for mutant in mutations_df["mutant"].astype(str):
            try:
                wt, pos_1idx, mt = parse_mutant(mutant)
            except ValueError:
                logger.warning("Skipping unparseable mutant %r", mutant)
                continue
            pos0 = pos_1idx - 1  # ProteinGym is 1-indexed.
            if pos0 < 0 or pos0 >= len(sequence):
                logger.warning(
                    "Skipping %s: position %d out of range for L=%d",
                    mutant,
                    pos_1idx,
                    len(sequence),
                )
                continue
            if sequence[pos0] != wt:
                logger.warning(
                    "Skipping %s: wild-type %s != sequence[%d]=%s",
                    mutant,
                    wt,
                    pos_1idx,
                    sequence[pos0],
                )
                continue
            parsed.append((mutant, wt, pos0, mt))
            positions.add(pos0)

        self._fill_cache(sequence, sorted(positions))

        scores: dict[str, float] = {}
        for mutant, wt, pos0, mt in parsed:
            log_probs = self._cache[(sequence, pos0)]
            scores[mutant] = log_probs[mt] - log_probs[wt]
        return pd.Series(scores, name="zero_shot_score")

    def score_assay(self, assay: DMSAssay) -> pd.DataFrame:
        """Score a whole assay, returning predictions alongside labels.

        Args:
            assay: A :class:`DMSAssay`.

        Returns:
            DataFrame with columns ``mutant``, ``DMS_score`` (when present), and
            ``zero_shot_score``, restricted to mutations that were scored.
        """
        preds = self.score_sequence(assay.target_seq, assay.mutations_df)
        out = assay.mutations_df[assay.mutations_df["mutant"].astype(str).isin(preds.index)].copy()
        out["zero_shot_score"] = out["mutant"].astype(str).map(preds)
        return out.reset_index(drop=True)
