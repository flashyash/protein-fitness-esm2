"""ESM-2 tokenization helpers.

ESM-2 tokenizes a protein sequence by prepending a ``<cls>`` token and appending
an ``<eos>`` token, so a length-``L`` sequence becomes ``L + 2`` tokens:

    token index:  0      1        2        ...   L      L+1
    token:        <cls>  seq[0]   seq[1]   ...   seq[L-1]  <eos>

Every logit lookup in the zero-shot scorer therefore has to translate between
0-indexed *protein positions* (``0 .. L-1``) and *token indices* (``1 .. L``).
Getting this offset wrong is the single most common bug in ESM-based pipelines
(see PROJECT_SPEC.md), so the conversion lives in one place and is unit-tested.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)

# The ESM-2 vocabulary offset introduced by the leading <cls> token.
_CLS_OFFSET = 1


def protein_pos_to_token_idx(protein_pos: int) -> int:
    """Convert a 0-indexed protein position to its ESM-2 token index.

    Args:
        protein_pos: 0-indexed residue position in the protein (``0 .. L-1``).

    Returns:
        Token index in the tokenized sequence (``protein_pos + 1``), accounting
        for the leading ``<cls>`` token.
    """
    if protein_pos < 0:
        raise ValueError(f"protein_pos must be non-negative, got {protein_pos}")
    return protein_pos + _CLS_OFFSET


def token_idx_to_protein_pos(token_idx: int) -> int:
    """Convert an ESM-2 token index back to a 0-indexed protein position.

    Args:
        token_idx: Token index in the tokenized sequence (``>= 1``).

    Returns:
        0-indexed protein position (``token_idx - 1``).

    Raises:
        ValueError: If ``token_idx`` is 0 (the ``<cls>`` token) or negative,
            which does not correspond to any residue.
    """
    if token_idx < _CLS_OFFSET:
        raise ValueError(
            f"token_idx {token_idx} does not map to a residue "
            f"(index 0 is the <cls> token)"
        )
    return token_idx - _CLS_OFFSET


def mask_position(
    input_ids: torch.Tensor,
    protein_pos: int,
    tokenizer: Any,
) -> torch.Tensor:
    """Return a copy of ``input_ids`` with a single residue position masked.

    The token at ``protein_pos_to_token_idx(protein_pos)`` is replaced with the
    tokenizer's ``mask_token_id``. The input tensor is never modified in place.

    Args:
        input_ids: Token id tensor of shape ``[batch, seq_len]`` (or ``[seq_len]``).
        protein_pos: 0-indexed residue position to mask.
        tokenizer: Object exposing a ``mask_token_id`` attribute.

    Returns:
        A new tensor with the target position set to ``mask_token_id``.
    """
    token_idx = protein_pos_to_token_idx(protein_pos)
    masked = input_ids.clone()
    masked[..., token_idx] = tokenizer.mask_token_id
    return masked


def load_tokenizer(model_name: str) -> Any:
    """Load the ESM-2 tokenizer matching ``model_name``.

    Args:
        model_name: HuggingFace model id (e.g. ``facebook/esm2_t30_150M_UR50D``).

    Returns:
        The pretrained ``EsmTokenizer``.
    """
    # Imported lazily so that the token-offset helpers above (and their tests)
    # do not require ``transformers`` to be installed.
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def tokenize_sequence(tokenizer: Any, sequence: str) -> torch.Tensor:
    """Tokenize a single protein sequence into ESM-2 input ids.

    Args:
        tokenizer: An ESM-2 tokenizer.
        sequence: Single-letter amino acid sequence.

    Returns:
        Long tensor of shape ``[1, L + 2]`` (with ``<cls>`` / ``<eos>``).
    """
    encoded = tokenizer(sequence, return_tensors="pt")
    return encoded["input_ids"]
