"""Rotary positional embeddings with precomputed cosine/sine caches."""

from __future__ import annotations

import torch
from torch import nn


def precompute_rope_cache(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(cos, sin)`` caches of shape ``(max_seq_len, head_dim)``.

    Frequencies follow the Llama layout: ``theta ** (-2i / head_dim)`` for
    ``i`` in ``[0, head_dim/2)``. Each half of the last dimension shares the
    same frequency so the cache can be applied with ``rotate_half``.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    half = head_dim // 2
    freq_idx = torch.arange(half, device=device, dtype=dtype)
    inv_freq = 1.0 / (theta ** (freq_idx / half))
    positions = torch.arange(max_seq_len, device=device, dtype=dtype)
    angles = torch.outer(positions, inv_freq)
    emb = torch.cat((angles, angles), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension by splitting into two halves: ``(-x2, x1)``."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key tensors.

    Args:
        q: ``(batch, n_heads, seq, head_dim)``
        k: ``(batch, n_kv_heads, seq, head_dim)``
        cos: ``(seq, head_dim)`` or ``(max_seq_len, head_dim)``
        sin: same shape as ``cos``
    """
    seq_len = q.shape[-2]
    if k.shape[-2] != seq_len:
        raise ValueError("query and key sequence lengths must match")
    if cos.shape[0] < seq_len or sin.shape[0] < seq_len:
        raise ValueError(
            f"RoPE cache length {cos.shape[0]} is shorter than sequence length {seq_len}"
        )
    cos_t = cos[:seq_len].to(dtype=q.dtype, device=q.device)
    sin_t = sin[:seq_len].to(dtype=q.dtype, device=q.device)
    # Broadcast over batch and head dimensions.
    cos_t = cos_t.unsqueeze(0).unsqueeze(0)
    sin_t = sin_t.unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos_t) + (rotate_half(q) * sin_t)
    k_rot = (k * cos_t) + (rotate_half(k) * sin_t)
    return q_rot, k_rot


class RotaryEmbedding(nn.Module):
    """Module that owns RoPE caches and applies them to Q and K."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        cos, sin = precompute_rope_cache(head_dim, max_seq_len, theta=theta)
        self.register_buffer("cos_cached", cos, persistent=True)
        self.register_buffer("sin_cached", sin, persistent=True)
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return apply_rope(q, k, self.cos_cached, self.sin_cached)
