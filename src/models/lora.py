"""LoRA fine-tuning of ESM-2 for per-assay fitness prediction.

Uses the ``peft`` library to apply LoRA adapters to ESM-2's attention query and
value projection matrices. The backbone LoRA layers and the MLP head are trained
jointly with separate learning rates (see ``configs/training/lora.yaml``).

Architecture is identical to the linear probe except:
  - LoRA adapters on ESM-2 attention Q and V projections are trainable.
  - Embeddings are extracted from the LoRA-adapted backbone each step (the adapters
    update, so ``recompute_embeddings_each_step`` is True — see the Trainer).
  - The backbone is not fully frozen (LoRA parameters update; base weights stay frozen).
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import EsmModel

from src.data.tokenize import load_tokenizer, tokenize_sequence
from src.models.linear_probe import N_AMINO_ACIDS, MLPHead, MutationRepresentation
from src.models.zero_shot import select_device

logger = logging.getLogger(__name__)


def build_lora_config(train_config: dict) -> LoraConfig:
    """Construct a peft LoraConfig from the training YAML config dict.

    Args:
        train_config: Parsed ``lora.yaml`` dict with a ``lora`` block containing
            ``r``, ``alpha``, ``dropout``, ``target_modules``, ``bias``.

    Returns:
        LoraConfig ready to pass to ``get_peft_model``.
    """
    lora = train_config["lora"]
    return LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora.get("dropout", 0.0)),
        target_modules=list(lora.get("target_modules", ["query", "value"])),
        bias=lora.get("bias", "none"),
        task_type=TaskType.FEATURE_EXTRACTION,
    )


def _base_config(peft_backbone) -> object:
    """Return the underlying EsmModel config from a peft-wrapped backbone."""
    for attr_chain in ("base_model.model.config", "base_model.config", "config"):
        obj = peft_backbone
        try:
            for attr in attr_chain.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise AttributeError("Could not locate base model config on peft backbone")


class LoRAFitnessModel(nn.Module):
    """ESM-2 with LoRA adapters + MLP head for single-substitution fitness prediction."""

    recompute_embeddings_each_step = True

    def __init__(
        self, backbone, head: MLPHead, embed_layer: int | str = "last", tokenizer=None
    ) -> None:
        super().__init__()
        self.backbone = backbone  # peft-wrapped EsmModel
        self.head = head
        self.embed_layer = embed_layer
        self.tokenizer = tokenizer
        hidden_size = _base_config(backbone).hidden_size
        self.representation = MutationRepresentation(hidden_size)

    @classmethod
    def from_config(
        cls,
        model_config: dict,
        train_config: dict,
        device: torch.device | None = None,
    ) -> LoRAFitnessModel:
        """Construct a LoRAFitnessModel from parsed YAML configs."""
        device = device or select_device(None)
        model_name = model_config["model_name"]
        base = EsmModel.from_pretrained(model_name, torch_dtype=torch.float32)
        backbone = get_peft_model(base, build_lora_config(train_config))
        tokenizer = load_tokenizer(model_name)
        hidden = base.config.hidden_size
        head = MLPHead(
            input_size=hidden + 2 * N_AMINO_ACIDS,
            hidden_dims=train_config["head"]["hidden_dims"],
            dropout=train_config["head"].get("dropout", 0.1),
        )
        model = cls(
            backbone, head, embed_layer=model_config.get("embed_layer", "last"), tokenizer=tokenizer
        )
        model.to(device)
        return model

    def get_param_groups(self, lr_lora: float, lr_head: float, weight_decay: float) -> list[dict]:
        """Optimizer param groups with separate LRs for LoRA adapters and the head."""
        lora_params = [
            p
            for n, p in self.backbone.named_parameters()
            if p.requires_grad and "lora" in n.lower()
        ]
        head_params = list(self.head.parameters())
        return [
            {"params": lora_params, "lr": lr_lora, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]

    def extract_embeddings(self, sequence: str) -> torch.Tensor:
        """Extract per-residue embeddings from the LoRA-adapted backbone.

        Not wrapped in ``no_grad``: during training the adapters must receive
        gradients, so this runs inside the autograd graph.
        """
        device = next(self.backbone.parameters()).device
        input_ids = tokenize_sequence(self.tokenizer, sequence).to(device)
        output_hidden = isinstance(self.embed_layer, int)
        outputs = self.backbone(input_ids, output_hidden_states=output_hidden)
        if output_hidden:
            hidden = outputs.hidden_states[self.embed_layer]
        else:
            hidden = outputs.last_hidden_state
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
