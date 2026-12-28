"""Cosine warmup learning-rate curve and serialization."""

from __future__ import annotations

import math

import pytest
import torch
from torch.optim import SGD

from pretrain_lite.scheduler import CosineWarmupScheduler


def _optimizer() -> SGD:
    param = torch.nn.Parameter(torch.zeros(1))
    return SGD([param], lr=1.0)


def test_warmup_is_linear_then_cosine_decays_to_min_ratio() -> None:
    opt = _optimizer()
    lr = 1.0
    warmup = 4
    total = 12
    min_ratio = 0.1
    sched = CosineWarmupScheduler(
        opt, lr=lr, warmup_steps=warmup, total_steps=total, min_lr_ratio=min_ratio
    )

    observed = [sched.get_lr(step) for step in range(total + 2)]
    for step in range(warmup):
        expected = lr * (step + 1) / warmup
        assert observed[step] == pytest.approx(expected)

    assert observed[warmup - 1] == pytest.approx(lr)

    for step in range(warmup, total):
        progress = (step - warmup) / (total - warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        expected = min_ratio * lr + (lr - min_ratio * lr) * cosine
        assert observed[step] == pytest.approx(expected)

    assert observed[total] == pytest.approx(min_ratio * lr)
    assert observed[total + 1] == pytest.approx(min_ratio * lr)
    assert observed[warmup] > observed[warmup + 2] > observed[total - 1]


def test_scheduler_step_writes_optimizer_lr_and_roundtrips_state() -> None:
    opt = _optimizer()
    sched = CosineWarmupScheduler(opt, lr=0.2, warmup_steps=2, total_steps=6, min_lr_ratio=0.25)
    assert opt.param_groups[0]["lr"] == pytest.approx(sched.get_lr(0))
    first = sched.step()
    assert first == pytest.approx(sched.get_lr(1))
    assert opt.param_groups[0]["lr"] == pytest.approx(first)

    state = sched.state_dict()
    restored = CosineWarmupScheduler(
        opt, lr=0.01, warmup_steps=1, total_steps=3, min_lr_ratio=0.5, last_step=0
    )
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    assert opt.param_groups[0]["lr"] == pytest.approx(restored.get_lr())


def test_scheduler_rejects_invalid_hyperparameters() -> None:
    opt = _optimizer()
    with pytest.raises(ValueError):
        CosineWarmupScheduler(opt, lr=0.0, warmup_steps=1, total_steps=2)
    with pytest.raises(ValueError):
        CosineWarmupScheduler(opt, lr=0.1, warmup_steps=5, total_steps=2)
    with pytest.raises(ValueError):
        CosineWarmupScheduler(opt, lr=0.1, warmup_steps=1, total_steps=2, min_lr_ratio=1.5)
