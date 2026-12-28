"""Deterministic token dataset and causal language-model batcher."""

from __future__ import annotations

from pathlib import Path

import torch

from pretrain_lite.corpus import BUILTIN_CORPUS


def encode_bytes(text: str) -> torch.Tensor:
    """Encode text as a 1-D ``torch.long`` tensor of UTF-8 bytes."""
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def decode_bytes(token_ids: list[int] | torch.Tensor) -> str:
    """Decode byte tokens, replacing invalid UTF-8 sequences."""
    if isinstance(token_ids, torch.Tensor):
        values = token_ids.detach().cpu().tolist()
    else:
        values = list(token_ids)
    raw = bytes(int(t) % 256 for t in values)
    return raw.decode("utf-8", errors="replace")


def load_token_stream(data_path: str | None = None, min_tokens: int = 1) -> torch.Tensor:
    """Load a 1-D token stream from a text file or the built-in corpus.

    If the source is shorter than ``min_tokens``, the byte sequence is
    repeated until the requested length is reached. Repetition is
    deterministic and does not shuffle.
    """
    if min_tokens <= 0:
        raise ValueError("min_tokens must be positive")
    if data_path is None:
        text = BUILTIN_CORPUS
    else:
        path = Path(data_path)
        if not path.is_file():
            raise FileNotFoundError(f"data file not found: {path}")
        text = path.read_text(encoding="utf-8")
        if not text:
            raise ValueError(f"data file is empty: {path}")
    tokens = encode_bytes(text)
    if tokens.numel() == 0:
        raise ValueError("token stream is empty")
    if tokens.numel() < min_tokens:
        repeats = (min_tokens + tokens.numel() - 1) // tokens.numel()
        tokens = tokens.repeat(repeats)
    return tokens.contiguous()


class TokenSequenceDataset:
    """Packed causal-LM windows over a 1-D token stream."""

    def __init__(self, tokens: torch.Tensor, seq_len: int) -> None:
        if tokens.ndim != 1:
            raise ValueError("tokens must be a 1-D tensor")
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if tokens.numel() < seq_len + 1:
            raise ValueError(
                f"need at least seq_len+1 tokens ({seq_len + 1}), got {tokens.numel()}"
            )
        self.tokens = tokens.to(dtype=torch.long).contiguous()
        self.seq_len = seq_len

    def __len__(self) -> int:
        # Number of non-overlapping windows that still have a next-token target.
        return max(0, (self.tokens.numel() - 1) // self.seq_len)

    def window_at(self, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(input_ids, targets)`` of length ``seq_len`` starting at ``start``."""
        end = start + self.seq_len + 1
        if start < 0 or end > self.tokens.numel():
            raise IndexError(
                f"window [{start}, {end}) is outside token stream of length {self.tokens.numel()}"
            )
        chunk = self.tokens[start:end]
        return chunk[:-1].clone(), chunk[1:].clone()


class CausalLMBatcher:
    """Stateful causal-LM batcher with an integer cursor for exact resume.

    Each call to :meth:`next_batch` consumes ``batch_size`` contiguous windows
    of length ``seq_len``. The cursor advances by ``batch_size * seq_len``.
    When fewer than ``seq_len + 1`` tokens remain after the cursor, the
    batcher wraps to offset 0 and increments ``epoch``.
    """

    def __init__(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        seq_len: int,
        cursor: int = 0,
        epoch: int = 0,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.dataset = TokenSequenceDataset(tokens, seq_len)
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.cursor = int(cursor)
        self.epoch = int(epoch)
        self._validate_cursor()

    def _validate_cursor(self) -> None:
        n = self.dataset.tokens.numel()
        if self.cursor < 0 or self.cursor >= n:
            raise ValueError(f"cursor {self.cursor} is outside token stream of length {n}")

    def _ensure_window(self) -> None:
        n = self.dataset.tokens.numel()
        if self.cursor + self.seq_len + 1 > n:
            self.cursor = 0
            self.epoch += 1

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        inputs: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        n = self.dataset.tokens.numel()
        for _ in range(self.batch_size):
            self._ensure_window()
            x, y = self.dataset.window_at(self.cursor)
            inputs.append(x)
            targets.append(y)
            self.cursor += self.seq_len
            if self.cursor >= n:
                self.cursor = 0
                self.epoch += 1
        return torch.stack(inputs, dim=0), torch.stack(targets, dim=0)

    def state_dict(self) -> dict[str, int]:
        return {
            "cursor": self.cursor,
            "epoch": self.epoch,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "n_tokens": int(self.dataset.tokens.numel()),
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        if int(state["seq_len"]) != self.seq_len:
            raise ValueError("checkpoint seq_len does not match the current batcher")
        if int(state["batch_size"]) != self.batch_size:
            raise ValueError("checkpoint batch_size does not match the current batcher")
        if int(state["n_tokens"]) != int(self.dataset.tokens.numel()):
            raise ValueError("checkpoint token-stream length does not match the current corpus")
        self.cursor = int(state["cursor"])
        self.epoch = int(state["epoch"])
        self._validate_cursor()
