"""Atomic checkpoint save/load with full training-state restoration."""

from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path
from typing import Any

import torch

FORMAT_VERSION = 1


def _fsync_directory(directory: Path) -> None:
    """Flush directory metadata on POSIX so the rename is durable."""
    if os.name != "posix":
        return
    dir_fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> Path:
    """Serialize ``payload`` with a temp file, fsync, and atomic replace."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        _fsync_directory(dest.parent)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return dest


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "numpy" in state:
        import numpy as np

        np.random.set_state(state["numpy"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(path: str | Path, state: dict[str, Any]) -> Path:
    """Validate required keys and atomically write a checkpoint."""
    required = {
        "model",
        "optimizer",
        "scheduler",
        "step",
        "dataloader",
        "rng",
        "model_config",
        "train_config",
        "metrics",
    }
    missing = required - set(state)
    if missing:
        raise ValueError(f"checkpoint state missing keys: {sorted(missing)}")
    payload = dict(state)
    payload["format_version"] = FORMAT_VERSION
    return atomic_torch_save(payload, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint written by :func:`save_checkpoint`."""
    dest = Path(path)
    if not dest.is_file():
        raise FileNotFoundError(f"checkpoint not found: {dest}")
    payload = torch.load(dest, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dict")
    version = payload.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format_version: {version}")
    return payload
