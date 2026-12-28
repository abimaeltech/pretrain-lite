"""Atomic checkpoint writes, fsync, and state round-trips."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from pretrain_lite.checkpoint import (
    atomic_torch_save,
    load_checkpoint,
    save_checkpoint,
)
from pretrain_lite.trainer import Trainer
from tests.conftest import tiny_model_config, tiny_train_config


def _minimal_state() -> dict:
    trainer = Trainer(
        tiny_model_config(),
        tiny_train_config(max_steps=2, checkpoint_every=100),
        tokens=torch.arange(64, dtype=torch.long),
    )
    trainer.train_step()
    return trainer._checkpoint_payload()


def test_checkpoint_roundtrip_restores_weights_and_metadata(tmp_path: Path) -> None:
    state = _minimal_state()
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, state)
    loaded = load_checkpoint(path)
    assert loaded["step"] == state["step"]
    assert loaded["dataloader"] == state["dataloader"]
    assert loaded["model_config"] == state["model_config"]
    assert loaded["metrics"]["losses"] == state["metrics"]["losses"]
    for key, tensor in state["model"].items():
        torch.testing.assert_close(loaded["model"][key], tensor)


def test_atomic_save_fsyncs_file_and_directory_and_leaves_no_temp(tmp_path: Path) -> None:
    path = tmp_path / "atomic.pt"
    fsync_fds: list[int] = []
    real_fsync = os.fsync

    def tracking_fsync(fd: int) -> None:
        fsync_fds.append(fd)
        real_fsync(fd)

    with patch("pretrain_lite.checkpoint.os.fsync", side_effect=tracking_fsync):
        atomic_torch_save({"hello": torch.tensor([1, 2, 3])}, path)

    assert path.is_file()
    leftovers = list(tmp_path.glob("*.tmp")) + list(tmp_path.glob(".*.tmp"))
    assert leftovers == []
    # One fsync for the temp file and one for the directory on POSIX.
    assert len(fsync_fds) >= 2
    loaded = torch.load(path, weights_only=False)
    torch.testing.assert_close(loaded["hello"], torch.tensor([1, 2, 3]))


def test_failed_replace_does_not_clobber_existing_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "keep.pt"
    atomic_torch_save({"version": 1, "tensor": torch.tensor([1.0])}, path)
    original = path.read_bytes()

    def boom(src, dst):
        raise OSError("simulated replace failure")

    with (
        patch("pretrain_lite.checkpoint.os.replace", side_effect=boom),
        pytest.raises(OSError, match="simulated replace failure"),
    ):
        atomic_torch_save({"version": 2, "tensor": torch.tensor([2.0])}, path)

    assert path.read_bytes() == original
    leftovers = list(tmp_path.glob("*.tmp")) + list(tmp_path.glob(".*.tmp"))
    assert leftovers == []


def test_save_checkpoint_requires_full_state(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing keys"):
        save_checkpoint(tmp_path / "bad.pt", {"model": {}})
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")
