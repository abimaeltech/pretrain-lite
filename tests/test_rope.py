"""Behavioral tests for rotary positional embeddings."""

from __future__ import annotations

import pytest
import torch

from pretrain_lite.rope import RotaryEmbedding, apply_rope, precompute_rope_cache, rotate_half


def test_rope_cache_shapes_and_position_zero_identity() -> None:
    head_dim = 8
    max_seq_len = 16
    cos, sin = precompute_rope_cache(head_dim, max_seq_len, theta=10000.0)
    assert cos.shape == (max_seq_len, head_dim)
    assert sin.shape == (max_seq_len, head_dim)
    torch.testing.assert_close(cos[0], torch.ones(head_dim))
    torch.testing.assert_close(sin[0], torch.zeros(head_dim))


def test_rope_position_zero_leaves_qk_unchanged() -> None:
    torch.manual_seed(1)
    q = torch.randn(2, 4, 1, 8)
    k = torch.randn(2, 2, 1, 8)
    rope = RotaryEmbedding(head_dim=8, max_seq_len=8)
    q_rot, k_rot = rope(q, k)
    torch.testing.assert_close(q_rot, q)
    torch.testing.assert_close(k_rot, k)


def test_rope_preserves_l2_norm_per_head() -> None:
    torch.manual_seed(2)
    q = torch.randn(1, 3, 7, 8)
    k = torch.randn(1, 1, 7, 8)
    cos, sin = precompute_rope_cache(8, 7)
    q_rot, k_rot = apply_rope(q, k, cos, sin)
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_rot.norm(dim=-1), k.norm(dim=-1), rtol=1e-5, atol=1e-5)


def test_rope_later_positions_change_vectors() -> None:
    q = torch.ones(1, 1, 4, 8)
    k = torch.ones(1, 1, 4, 8)
    cos, sin = precompute_rope_cache(8, 4)
    q_rot, _ = apply_rope(q, k, cos, sin)
    assert not torch.allclose(q_rot[:, :, 0], q_rot[:, :, 1])
    assert not torch.allclose(q_rot[:, :, 1], q_rot[:, :, 3])


def test_rotate_half_swaps_and_negates() -> None:
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    y = rotate_half(x)
    torch.testing.assert_close(y, torch.tensor([-3.0, -4.0, 1.0, 2.0]))


def test_rope_rejects_odd_head_dim_and_short_cache() -> None:
    with pytest.raises(ValueError):
        precompute_rope_cache(7, 4)
    q = torch.randn(1, 1, 4, 8)
    k = torch.randn(1, 1, 4, 8)
    cos, sin = precompute_rope_cache(8, 2)
    with pytest.raises(ValueError):
        apply_rope(q, k, cos, sin)
