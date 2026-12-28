"""Shared fixtures: deterministic CPU execution for exact resume checks."""

from __future__ import annotations

import torch

from pretrain_lite.config import ModelConfig, TrainConfig


def pytest_configure() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)


def tiny_model_config(**overrides) -> ModelConfig:
    values = dict(
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
        tie_weights=True,
    )
    values.update(overrides)
    return ModelConfig(**values)


def tiny_train_config(**overrides) -> TrainConfig:
    values = dict(
        batch_size=2,
        seq_len=8,
        grad_accum_steps=1,
        max_steps=8,
        lr=3e-3,
        min_lr_ratio=0.1,
        warmup_steps=2,
        weight_decay=0.01,
        grad_clip=1.0,
        seed=123,
        log_every=100,
        checkpoint_every=100,
        out_dir="runs/test",
        device="cpu",
    )
    values.update(overrides)
    return TrainConfig(**values)
