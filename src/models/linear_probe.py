"""Linear probe on frozen ESM-2 embeddings.

Architecture:
  1. ESM-2 backbone (frozen weights) extracts per-residue embeddings from
     the wild-type sequence. Shape: [L, hidden_size].
  2. For each mutation (position i, wt -> mt):
       representation = concat([embedding[i], one_hot(wt), one_hot(mt)])
       shape: [hidden_size + 40]
  3. MLP head (2 hidden layers, ReLU, dropout) predicts scalar fitness.
  4. MSE loss. Trained per-assay.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers import EsmModel

logger = logging.getLogger(__name__)

N_AMINO_ACIDS = 20  # standard alphabet size


class MutationRepresentation(nn.Module):
    """Builds per-mutation feature vectors from frozen ESM-2 embeddings."""

    def __init__(self, hidden_size: int) -> None:
        """
        Args:
            hidden_size: ESM-2 embedding dimension.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.output_size = hidden_size + 2 * N_AMINO_ACIDS

    def forward(
        self,
        embeddings: torch.Tensor,
        positions: torch.Tensor,
        wt_indices: torch.Tensor,
        mt_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Build mutation representations for a batch of mutations.

        Args:
            embeddings: Per-residue embeddings, shape [L, hidden_size].
            positions: 0-indexed positions of the mutations, shape [B].
            wt_indices: Integer indices (0–19) of wild-type amino acids, shape [B].
            mt_indices: Integer indices (0–19) of mutant amino acids, shape [B].

        Returns:
            Mutation feature matrix of shape [B, hidden_size + 40].
        """
        raise NotImplementedError


class MLPHead(nn.Module):
    """Two-layer MLP that maps mutation representations to scalar fitness."""

    def __init__(
        self,
        input_size: int,
        hidden_dims: list[int],
        dropout: float = 0.1,
    ) -> None:
        """
        Args:
            input_size: Dimensionality of input features.
            hidden_dims: List of hidden layer widths (e.g. [256, 64]).
            dropout: Dropout probability applied after each hidden activation.
        """
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [B, input_size].

        Returns:
            Scalar predictions of shape [B].
        """
        raise NotImplementedError


class LinearProbe(nn.Module):
    """Frozen ESM-2 backbone + trainable MLP head for fitness prediction."""

    def __init__(
        self,
        backbone: EsmModel,
        head: MLPHead,
        embed_layer: int | str = "last",
    ) -> None:
        """
        Args:
            backbone: ESM-2 model (weights are frozen at init).
            head: Trainable MLP head.
            embed_layer: Which layer's output to use. 'last' or 0-indexed int.
        """
        super().__init__()
        raise NotImplementedError

    @classmethod
    def from_config(
        cls,
        model_config: dict,
        train_config: dict,
        device: torch.device | None = None,
    ) -> "LinearProbe":
        """Construct a LinearProbe from parsed YAML configs.

        Args:
            model_config: Parsed model YAML (model_name, hidden_size, etc.).
            train_config: Parsed training YAML (head architecture, dropout, etc.).
            device: Target device.

        Returns:
            Initialized LinearProbe with frozen backbone.
        """
        raise NotImplementedError

    @torch.no_grad()
    def extract_embeddings(self, sequence: str) -> torch.Tensor:
        """Extract per-residue embeddings for a wild-type sequence.

        Args:
            sequence: Single-letter amino acid sequence of length L.

        Returns:
            Embedding tensor of shape [L, hidden_size]. The <cls> token
            embedding is stripped; index 0 corresponds to protein position 0.
        """
        raise NotImplementedError

    def forward(
        self,
        embeddings: torch.Tensor,
        positions: torch.Tensor,
        wt_indices: torch.Tensor,
        mt_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Predict fitness scores for a batch of mutations.

        Args:
            embeddings: Per-residue embeddings [L, hidden_size] (from extract_embeddings).
            positions: Mutation positions [B].
            wt_indices: Wild-type amino acid indices [B].
            mt_indices: Mutant amino acid indices [B].

        Returns:
            Fitness score predictions [B].
        """
        raise NotImplementedError
