"""Linear probe on frozen ESM-2 embeddings.

Architecture:
  1. ESM-2 backbone (frozen weights) extracts per-residue embeddings from the
     wild-type sequence. Shape: ``[L, hidden_size]`` (``<cls>``/``<eos>`` stripped).
  2. For each mutation (position i, wt -> mt):
       representation = concat([embedding[i], one_hot(wt), one_hot(mt)])
       shape: ``[hidden_size + 40]``
  3. MLP head (2 hidden layers, ReLU, dropout) predicts scalar fitness.
  4. MSE loss. Trained per-assay.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from transformers import EsmModel

from src.data.tokenize import load_tokenizer, tokenize_sequence
from src.models.zero_shot import select_device

logger = logging.getLogger(__name__)

N_AMINO_ACIDS = 20  # standard alphabet size


class MutationRepresentation(nn.Module):
    """Builds per-mutation feature vectors from frozen ESM-2 embeddings."""

    def __init__(self, hidden_size: int) -> None:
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
            embeddings: Per-residue embeddings, shape ``[L, hidden_size]``.
            positions: 0-indexed mutation positions, shape ``[B]``.
            wt_indices: Wild-type amino acid indices (0-19), shape ``[B]``.
            mt_indices: Mutant amino acid indices (0-19), shape ``[B]``.

        Returns:
            Mutation feature matrix of shape ``[B, hidden_size + 40]``.
        """
        pos_emb = embeddings[positions]  # [B, H]
        wt_oh = nn.functional.one_hot(wt_indices, N_AMINO_ACIDS).to(pos_emb.dtype)
        mt_oh = nn.functional.one_hot(mt_indices, N_AMINO_ACIDS).to(pos_emb.dtype)
        return torch.cat([pos_emb, wt_oh, mt_oh], dim=-1)


class MLPHead(nn.Module):
    """Two-layer MLP that maps mutation representations to scalar fitness."""

    def __init__(self, input_size: int, hidden_dims: list[int], dropout: float = 0.1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_size
        for width in hidden_dims:
            layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(dropout)]
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LinearProbe(nn.Module):
    """Frozen ESM-2 backbone + trainable MLP head for fitness prediction."""

    recompute_embeddings_each_step = False

    def __init__(
        self,
        backbone: EsmModel,
        head: MLPHead,
        embed_layer: int | str = "last",
        tokenizer=None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.embed_layer = embed_layer
        self.tokenizer = tokenizer
        self.representation = MutationRepresentation(backbone.config.hidden_size)
        # Freeze the backbone — only the head trains.
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

    @classmethod
    def from_config(
        cls,
        model_config: dict,
        train_config: dict,
        device: torch.device | None = None,
    ) -> LinearProbe:
        """Construct a LinearProbe from parsed YAML configs."""
        device = device or select_device(None)
        model_name = model_config["model_name"]
        backbone = EsmModel.from_pretrained(model_name, torch_dtype=torch.float32)
        tokenizer = load_tokenizer(model_name)
        head_cfg = train_config["head"]
        head = MLPHead(
            input_size=backbone.config.hidden_size + 2 * N_AMINO_ACIDS,
            hidden_dims=head_cfg["hidden_dims"],
            dropout=head_cfg.get("dropout", 0.1),
        )
        probe = cls(
            backbone, head, embed_layer=model_config.get("embed_layer", "last"), tokenizer=tokenizer
        )
        probe.to(device)
        return probe

    @torch.no_grad()
    def extract_embeddings(self, sequence: str) -> torch.Tensor:
        """Extract per-residue embeddings for a wild-type sequence.

        Returns:
            Embedding tensor of shape ``[L, hidden_size]``. The ``<cls>``/``<eos>``
            tokens are stripped, so row i corresponds to protein position i.
        """
        device = next(self.backbone.parameters()).device
        input_ids = tokenize_sequence(self.tokenizer, sequence).to(device)
        output_hidden = isinstance(self.embed_layer, int)
        outputs = self.backbone(input_ids, output_hidden_states=output_hidden)
        if output_hidden:
            hidden = outputs.hidden_states[self.embed_layer]
        else:
            hidden = outputs.last_hidden_state
        # Strip <cls> (index 0) and <eos> (index L+1); keep residues 1..L.
        return hidden[0, 1 : 1 + len(sequence)]

    def forward(
        self,
        embeddings: torch.Tensor,
        positions: torch.Tensor,
        wt_indices: torch.Tensor,
        mt_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Predict fitness scores for a batch of mutations."""
        rep = self.representation(embeddings, positions, wt_indices, mt_indices)
        return self.head(rep)
