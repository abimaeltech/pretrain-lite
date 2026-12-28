"""Deterministic token stream and stateful causal-LM batcher."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pretrain_lite.data import (
    CausalLMBatcher,
    TokenSequenceDataset,
    decode_bytes,
    encode_bytes,
    load_token_stream,
)


def test_byte_encode_decode_roundtrip() -> None:
    text = "RoPE + RMSNorm — café"
    tokens = encode_bytes(text)
    assert tokens.dtype == torch.long
    assert decode_bytes(tokens) == text


def test_dataset_windows_are_shifted_by_one() -> None:
    tokens = torch.arange(20, dtype=torch.long)
    ds = TokenSequenceDataset(tokens, seq_len=4)
    x, y = ds.window_at(3)
    torch.testing.assert_close(x, torch.tensor([3, 4, 5, 6]))
    torch.testing.assert_close(y, torch.tensor([4, 5, 6, 7]))


def test_batcher_is_deterministic_and_advances_cursor() -> None:
    tokens = torch.arange(64, dtype=torch.long)
    a = CausalLMBatcher(tokens, batch_size=2, seq_len=4)
    b = CausalLMBatcher(tokens, batch_size=2, seq_len=4)
    xa, ya = a.next_batch()
    xb, yb = b.next_batch()
    torch.testing.assert_close(xa, xb)
    torch.testing.assert_close(ya, yb)
    assert a.cursor == 8
    assert xa.shape == (2, 4)
    # Targets are the next token of each input position.
    torch.testing.assert_close(ya, xa + 1)


def test_batcher_state_restores_exact_next_batch() -> None:
    tokens = torch.arange(50, dtype=torch.long)
    batcher = CausalLMBatcher(tokens, batch_size=2, seq_len=5)
    batcher.next_batch()
    state = batcher.state_dict()
    expected = batcher.next_batch()

    resumed = CausalLMBatcher(tokens, batch_size=2, seq_len=5)
    resumed.load_state_dict(state)
    actual = resumed.next_batch()
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    assert resumed.cursor == batcher.cursor
    assert resumed.epoch == batcher.epoch


def test_batcher_wraps_and_increments_epoch() -> None:
    tokens = torch.arange(12, dtype=torch.long)
    batcher = CausalLMBatcher(tokens, batch_size=1, seq_len=4)
    batcher.next_batch()  # cursor 0 -> 4
    batcher.next_batch()  # cursor 4 -> 8
    # Next window needs tokens [8, 13) but stream ends at 12, so wrap.
    x, y = batcher.next_batch()
    assert batcher.epoch == 1
    torch.testing.assert_close(x[0], tokens[0:4])
    torch.testing.assert_close(y[0], tokens[1:5])


def test_load_token_stream_repeats_short_corpus_and_reads_file(tmp_path: Path) -> None:
    builtin = load_token_stream(None, min_tokens=8)
    assert builtin.numel() >= 8
    path = tmp_path / "tiny.txt"
    path.write_text("ab", encoding="utf-8")
    repeated = load_token_stream(str(path), min_tokens=7)
    assert repeated.numel() >= 7
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_token_stream(str(empty), min_tokens=4)
    with pytest.raises(FileNotFoundError):
        load_token_stream(str(tmp_path / "missing.txt"))


def test_dataset_and_batcher_reject_invalid_sizes() -> None:
    with pytest.raises(ValueError):
        TokenSequenceDataset(torch.arange(3), seq_len=4)
    with pytest.raises(ValueError):
        CausalLMBatcher(torch.arange(20), batch_size=0, seq_len=4)
