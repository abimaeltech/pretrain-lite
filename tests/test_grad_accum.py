"""Gradient accumulation must match an equivalent full-batch update."""

from __future__ import annotations

import torch

from pretrain_lite.trainer import Trainer
from tests.conftest import tiny_model_config, tiny_train_config


def _clone_params(trainer: Trainer) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}


def test_grad_accum_matches_full_batch_weight_update() -> None:
    tokens = torch.arange(256, dtype=torch.long) % 256
    model_cfg = tiny_model_config()

    full = Trainer(
        model_cfg,
        tiny_train_config(
            batch_size=4,
            seq_len=8,
            grad_accum_steps=1,
            max_steps=1,
            warmup_steps=0,
            weight_decay=0.0,
            grad_clip=0.0,
            seed=99,
        ),
        tokens=tokens,
    )
    accum = Trainer(
        model_cfg,
        tiny_train_config(
            batch_size=1,
            seq_len=8,
            grad_accum_steps=4,
            max_steps=1,
            warmup_steps=0,
            weight_decay=0.0,
            grad_clip=0.0,
            seed=99,
        ),
        tokens=tokens,
    )

    # Same seed yields the same initialization.
    for key, tensor in full.model.state_dict().items():
        torch.testing.assert_close(tensor, accum.model.state_dict()[key], rtol=0, atol=0)

    stats_full = full.train_step()
    stats_accum = accum.train_step()
    assert (
        stats_full["loss"] == stats_accum["loss"]
        or abs(stats_full["loss"] - stats_accum["loss"]) < 1e-6
    )

    full_params = _clone_params(full)
    accum_params = _clone_params(accum)
    for key in full_params:
        torch.testing.assert_close(
            full_params[key],
            accum_params[key],
            rtol=1e-5,
            atol=1e-6,
            msg=lambda m, k=key: f"{k}: {m}",
        )


def test_grad_clip_reduces_exploding_norm() -> None:
    tokens = torch.arange(128, dtype=torch.long) % 256
    trainer = Trainer(
        tiny_model_config(),
        tiny_train_config(grad_clip=0.05, max_steps=1, warmup_steps=0, seed=5),
        tokens=tokens,
    )
    stats = trainer.train_step()
    # Reported grad_norm is the pre-clip total norm from clip_grad_norm_.
    assert stats["grad_norm"] > 0
    total = 0.0
    for p in trainer.model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum().item())
    # After clipping, the stored grads (still present until next zero) are bounded.
    clipped = total**0.5
    assert clipped <= 0.05 + 1e-5
