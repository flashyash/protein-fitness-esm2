"""LoRA fine-tuning of ESM-2 for per-assay fitness prediction.

Uses the `peft` library to apply LoRA adapters to ESM-2's attention query
and value projection matrices. The backbone LoRA layers and the MLP head
are trained jointly with separate learning rates (see lora.yaml).

Architecture is identical to the linear probe except:
  - LoRA adapters on ESM-2 attention Q and V projections are trainable.
  - Embeddings are extracted from the LoRA-adapted backbone.
  - The backbone is not fully frozen (LoRA parameters update).
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import EsmModel

from src.models.linear_probe import MLPHead, MutationRepresentation

logger = logging.getLogger(__name__)


class LoRAFitnessModel(nn.Module):
    """ESM-2 with LoRA adapters + MLP head for single-substitution fitness prediction."""

    def __init__(
        self,
        backbone: EsmModel,
        head: MLPHead,
        embed_layer: int | str = "last",
    ) -> None:
        """
        Args:
            backbone: ESM-2 model already wrapped with LoRA via peft.
            head: Trainable MLP head (same architecture as linear probe).
            embed_layer: Which ESM-2 layer to extract embeddings from.
        """
        super().__init__()
        raise NotImplementedError

    @classmethod
    def from_config(
        cls,
        model_config: dict,
        train_config: dict,
        device: torch.device | None = None,
    ) -> "LoRAFitnessModel":
        """Construct a LoRAFitnessModel from parsed YAML configs.

        Applies LoRA adapters to Q and V projections as specified in train_config.

        Args:
            model_config: Parsed model YAML.
            train_config: Parsed training YAML with lora.r, lora.alpha, etc.
            device: Target device.

        Returns:
            Initialized LoRAFitnessModel.
        """
        raise NotImplementedError

    def get_param_groups(
        self,
        lr_lora: float,
        lr_head: float,
        weight_decay: float,
    ) -> list[dict]:
        """Return optimizer param groups with separate LRs for LoRA and head params.

        Args:
            lr_lora: Learning rate for LoRA adapter parameters.
            lr_head: Learning rate for MLP head parameters.
            weight_decay: Applied to both groups.

        Returns:
            List of param group dicts suitable for torch.optim.AdamW.
        """
        raise NotImplementedError

    def extract_embeddings(self, sequence: str) -> torch.Tensor:
        """Extract per-residue embeddings from the LoRA-adapted backbone.

        Args:
            sequence: Single-letter amino acid sequence of length L.

        Returns:
            Embedding tensor of shape [L, hidden_size] with <cls> stripped.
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
            embeddings: Per-residue embeddings [L, hidden_size].
            positions: Mutation positions [B].
            wt_indices: Wild-type amino acid indices [B].
            mt_indices: Mutant amino acid indices [B].

        Returns:
            Fitness score predictions [B].
        """
        raise NotImplementedError


def build_lora_config(train_config: dict) -> LoraConfig:
    """Construct a peft LoraConfig from the training YAML config dict.

    Args:
        train_config: Parsed lora.yaml dict with keys: lora.r, lora.alpha,
            lora.dropout, lora.target_modules, lora.bias.

    Returns:
        LoraConfig ready to pass to get_peft_model().
    """
    raise NotImplementedError
