"""Offline end-to-end smoke tests for the training run scripts.

Each test builds a tiny local ESM model + a synthetic ProteinGym data dir (real
random/modulo/contiguous fold columns) and runs the script as a subprocess,
asserting the expected result CSVs are written with the right columns and finite
metrics. This exercises data -> split -> train -> eval -> aggregate -> write with
no network and no downloads.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("transformers")

from tests.synthetic import (  # noqa: E402
    build_synthetic_data_dir,
    build_tiny_esm,
    write_config,
    write_model_config,
)

ASSAYS = {"A1": ("UP1", "Stability"), "A2": ("UP2", "Activity")}
REPO_ROOT = Path(__file__).resolve().parents[1]


def _train_yaml(path: Path, lora: bool = False) -> Path:
    cfg = {
        "head": {"hidden_dims": [16], "activation": "relu", "dropout": 0.0},
        "optimizer": "adamw",
        "weight_decay": 0.0,
        "scheduler": "cosine",
        "warmup_fraction": 0.1,
        "max_epochs": 2,
        "batch_size": 32,
        "early_stopping_patience": 5,
        "early_stopping_metric": "val_spearman",
        "early_stopping_mode": "max",
        "seed": 42,
        "log_every_n_steps": 100,
    }
    if lora:
        cfg["lr_lora"] = 1.0e-3
        cfg["lr_head"] = 1.0e-2
        cfg["lora"] = {
            "r": 4,
            "alpha": 8,
            "dropout": 0.0,
            "target_modules": ["query", "value"],
            "bias": "none",
        }
    else:
        cfg["lr"] = 1.0e-2
    path.write_text(yaml.safe_dump(cfg))
    return path


def _setup(tmp_path: Path, masked_lm: bool):
    model_dir = build_tiny_esm(tmp_path / "model", masked_lm=masked_lm)
    data_dir = build_synthetic_data_dir(tmp_path / "data", ASSAYS)
    data_cfg = write_config(tmp_path / "data.yaml", ASSAYS)
    model_cfg = write_model_config(tmp_path / "model.yaml", model_dir)
    return model_dir, data_dir, data_cfg, model_cfg


def _run(script: str, args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, script, *args], cwd=REPO_ROOT, capture_output=True, text=True
    )


def _assert_outputs(out_dir: Path) -> None:
    per_assay = pd.read_csv(out_dir / "per_assay.csv")
    folds = pd.read_csv(out_dir / "folds.csv")
    assert set(ASSAYS).issubset(set(per_assay["assay_id"]))
    for col in (
        "assay_id",
        "uniprot_id",
        "selection_type",
        "split_type",
        "spearman",
        "ndcg_top_10pct",
    ):
        assert col in per_assay.columns
    assert folds["spearman"].notna().any()


def test_run_linear_probe_smoke(tmp_path) -> None:
    _, data_dir, data_cfg, model_cfg = _setup(tmp_path, masked_lm=False)
    train_cfg = _train_yaml(tmp_path / "train.yaml")
    out_dir = tmp_path / "results"
    proc = _run(
        "scripts/run_linear_probe.py",
        [
            "--data-config",
            str(data_cfg),
            "--model-config",
            str(model_cfg),
            "--train-config",
            str(train_cfg),
            "--data-dir",
            str(data_dir),
            "--eval-configs",
            "configs/eval/random.yaml",
            "configs/eval/modulo.yaml",
            "--output-dir",
            str(out_dir),
            "--seeds",
            "42",
            "--device",
            "cpu",
        ],
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    _assert_outputs(out_dir)


def test_run_lora_smoke(tmp_path) -> None:
    pytest.importorskip("peft")
    _, data_dir, data_cfg, model_cfg = _setup(tmp_path, masked_lm=False)
    train_cfg = _train_yaml(tmp_path / "train.yaml", lora=True)
    out_dir = tmp_path / "results"
    proc = _run(
        "scripts/run_lora.py",
        [
            "--data-config",
            str(data_cfg),
            "--model-config",
            str(model_cfg),
            "--train-config",
            str(train_cfg),
            "--data-dir",
            str(data_dir),
            "--eval-configs",
            "configs/eval/random.yaml",
            "--output-dir",
            str(out_dir),
            "--seeds",
            "42",
            "--device",
            "cpu",
        ],
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    _assert_outputs(out_dir)
