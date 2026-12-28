"""Behavioral tests for grouped-query attention and causal masking."""

from __future__ import annotations

import pytest
import torch

from pretrain_lite.attention import GroupedQueryAttention, repeat_kv
from pretrain_lite.config import ModelConfig
from pretrain_lite.model import TransformerLM
from tests.conftest import tiny_model_config


def test_repeat_kv_expands_heads() -> None:
    x = torch.arange(2 * 2 * 3 * 4, dtype=torch.float32).view(2, 2, 3, 4)
    y = repeat_kv(x, n_rep=2)
    assert y.shape == (2, 4, 3, 4)
    torch.testing.assert_close(y[:, 0], x[:, 0])
    torch.testing.assert_close(y[:, 1], x[:, 0])
    torch.testing.assert_close(y[:, 2], x[:, 1])
    torch.testing.assert_close(y[:, 3], x[:, 1])


def test_gqa_rejects_indivisible_head_counts() -> None:
    with pytest.raises(ValueError, match="divisible"):
        GroupedQueryAttention(d_model=32, n_heads=4, n_kv_heads=3, max_seq_len=8)
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(n_heads=6, n_kv_heads=4, d_model=48)


def test_gqa_forward_shape_and_mqa_path() -> None:
    torch.manual_seed(5)
    attn = GroupedQueryAttention(d_model=32, n_heads=4, n_kv_heads=1, max_seq_len=16, dropout=0.0)
    x = torch.randn(2, 8, 32)
    y = attn(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_causal_mask_blocks_future_tokens() -> None:
    torch.manual_seed(6)
    config = tiny_model_config(n_layers=1, dropout=0.0)
    model = TransformerLM(config)
    model.eval()
    seq = 8
    ids = torch.randint(0, config.vocab_size, (1, seq))
    logits_a, _ = model(ids)

    ids_b = ids.clone()
    ids_b[0, -1] = (ids_b[0, -1] + 17) % config.vocab_size
    logits_b, _ = model(ids_b)

    # Positions before the last token cannot see the changed future token.
    torch.testing.assert_close(logits_a[:, :-1], logits_b[:, :-1], rtol=0, atol=0)
    assert not torch.equal(logits_a[:, -1], logits_b[:, -1])


def test_attention_rejects_sequence_longer_than_cache() -> None:
    attn = GroupedQueryAttention(d_model=16, n_heads=2, n_kv_heads=1, max_seq_len=4)
    x = torch.randn(1, 5, 16)
    with pytest.raises(ValueError, match="exceeds"):
        attn(x)
