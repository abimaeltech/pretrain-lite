"""Behavioral tests for the SwiGLU feed-forward block."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pretrain_lite.ffn import SwiGLU


def test_swiglu_matches_manual_formula() -> None:
    torch.manual_seed(3)
    block = SwiGLU(d_model=6, d_ff=10, bias=True, dropout=0.0)
    x = torch.randn(2, 4, 6)
    expected = block.w_down(F.silu(block.w_gate(x)) * block.w_up(x))
    actual = block(x)
    torch.testing.assert_close(actual, expected)


def test_swiglu_uses_silu_gate_not_plain_product() -> None:
    torch.manual_seed(4)
    block = SwiGLU(d_model=4, d_ff=4, bias=False, dropout=0.0)
    x = torch.randn(1, 3, 4)
    gated = block.w_down(F.silu(block.w_gate(x)) * block.w_up(x))
    ungated = block.w_down(block.w_gate(x) * block.w_up(x))
    assert not torch.allclose(gated, ungated)
    torch.testing.assert_close(block(x), gated)


def test_swiglu_backward_updates_all_projections() -> None:
    block = SwiGLU(d_model=8, d_ff=16, bias=False, dropout=0.0)
    x = torch.randn(2, 5, 8, requires_grad=True)
    block(x).pow(2).mean().backward()
    assert block.w_gate.weight.grad is not None
    assert block.w_up.weight.grad is not None
    assert block.w_down.weight.grad is not None
    assert x.grad is not None
