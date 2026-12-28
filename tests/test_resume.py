"""Exact resume: interrupted training matches an uninterrupted run."""

from __future__ import annotations

from pathlib import Path

import torch

from pretrain_lite.trainer import Trainer
from tests.conftest import tiny_model_config, tiny_train_config


def _assert_state_equal(a: Trainer, b: Trainer) -> None:
    assert a.step == b.step
    assert a.batcher.cursor == b.batcher.cursor
    assert a.batcher.epoch == b.batcher.epoch
    assert a.metrics["losses"] == b.metrics["losses"]
    assert a.metrics["lrs"] == b.metrics["lrs"]
    for key, tensor in a.model.state_dict().items():
        other = b.model.state_dict()[key]
        if not torch.equal(tensor, other):
            max_diff = (tensor - other).abs().max().item()
            raise AssertionError(f"weight mismatch at {key}: max abs diff {max_diff}")


def test_interrupt_and_resume_matches_uninterrupted_run(tmp_path: Path) -> None:
    tokens = torch.arange(512, dtype=torch.long) % 256
    model_cfg = tiny_model_config()
    train_cfg = tiny_train_config(
        max_steps=8,
        batch_size=2,
        seq_len=8,
        grad_accum_steps=2,
        warmup_steps=2,
        checkpoint_every=100,
        seed=2026,
    )

    uninterrupted = Trainer(model_cfg, train_cfg, tokens=tokens)
    uninterrupted.fit(max_steps=8, checkpoint_path=tmp_path / "full.pt", log=False)

    first = Trainer(model_cfg, train_cfg, tokens=tokens)
    first.fit(max_steps=4, checkpoint_path=tmp_path / "partial.pt", log=False)
    assert first.step == 4

    resumed = Trainer(model_cfg, train_cfg, tokens=tokens)
    resumed.load(tmp_path / "partial.pt", restore_rng=True)
    resumed.fit(max_steps=8, checkpoint_path=tmp_path / "resumed.pt", log=False)

    _assert_state_equal(uninterrupted, resumed)
    prefix = Trainer(model_cfg, train_cfg, tokens=tokens)
    prefix.fit(max_steps=4, checkpoint_path=tmp_path / "prefix.pt", log=False)
    assert prefix.metrics["losses"] == uninterrupted.metrics["losses"][:4]


def test_resume_without_rng_restore_is_not_required_to_match(tmp_path: Path) -> None:
    """Sanity: the checkpoint stores RNG so a later sample continues the stream."""
    tokens = torch.arange(256, dtype=torch.long) % 256
    cfg = tiny_train_config(max_steps=3, seed=11, checkpoint_every=100)
    trainer = Trainer(tiny_model_config(), cfg, tokens=tokens)
    trainer.fit(max_steps=2, checkpoint_path=tmp_path / "rng.pt", log=False)
    after = torch.rand(4)

    other = Trainer(tiny_model_config(), cfg, tokens=tokens)
    other.load(tmp_path / "rng.pt", restore_rng=True)
    restored = torch.rand(4)
    torch.testing.assert_close(after, restored, rtol=0, atol=0)
