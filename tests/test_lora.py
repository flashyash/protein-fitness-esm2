"""Tests for the LoRA fitness model, using a tiny local ESM model (no download)."""

from __future__ import annotations

import tempfile

import pytest
import torch

from tests.synthetic import build_tiny_esm

pytest.importorskip("transformers")
pytest.importorskip("peft")

from src.models.lora import LoRAFitnessModel, build_lora_config  # noqa: E402

TRAIN_CFG = {
    "lora": {
        "r": 4,
        "alpha": 8,
        "dropout": 0.0,
        "target_modules": ["query", "value"],
        "bias": "none",
    },
    "head": {"hidden_dims": [16], "dropout": 0.0},
}
SEQ = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIE"


@pytest.fixture(scope="module")
def model():
    model_dir = build_tiny_esm(tempfile.mkdtemp(), masked_lm=False)
    torch.manual_seed(0)
    return LoRAFitnessModel.from_config(
        {"model_name": str(model_dir)}, TRAIN_CFG, device=torch.device("cpu")
    )


def test_build_lora_config() -> None:
    cfg = build_lora_config(TRAIN_CFG)
    assert cfg.r == 4
    assert cfg.lora_alpha == 8
    assert set(cfg.target_modules) == {"query", "value"}


class TestLoRAModel:
    def test_only_lora_and_head_trainable(self, model) -> None:
        for name, p in model.backbone.named_parameters():
            if "lora" in name.lower():
                assert p.requires_grad, name
            else:
                assert not p.requires_grad, name  # base ESM weights frozen
        assert all(p.requires_grad for p in model.head.parameters())
        assert model.recompute_embeddings_each_step is True

    def test_param_groups(self, model) -> None:
        groups = model.get_param_groups(lr_lora=1e-4, lr_head=1e-3, weight_decay=0.01)
        assert len(groups) == 2
        assert groups[0]["lr"] == 1e-4 and groups[1]["lr"] == 1e-3
        assert len(groups[0]["params"]) > 0  # some LoRA params exist

    def test_embeddings_shape_with_grad(self, model) -> None:
        emb = model.extract_embeddings(SEQ)
        assert emb.shape == (len(SEQ), model.representation.hidden_size)
        assert emb.requires_grad  # not detached — adapters must get gradients

    def test_training_step_reduces_loss(self, model) -> None:
        import torch.nn.functional as F

        opt = torch.optim.AdamW(model.get_param_groups(1e-3, 1e-2, 0.0))
        pos = torch.tensor([0, 3, 5, 7])
        wt = torch.tensor([1, 2, 3, 4])
        mt = torch.tensor([5, 6, 7, 8])
        target = torch.tensor([1.0, -1.0, 2.0, 0.5])

        def loss_now():
            emb = model.extract_embeddings(SEQ)
            return F.mse_loss(model(emb, pos, wt, mt), target)

        before = loss_now().item()
        for _ in range(15):
            opt.zero_grad()
            loss = loss_now()
            loss.backward()
            opt.step()
        assert loss_now().item() < before
