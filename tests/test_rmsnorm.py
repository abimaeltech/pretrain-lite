"""Behavioral tests for RMSNorm."""

from __future__ import annotations

import pytest
import torch

from pretrain_lite.rmsnorm import RMSNorm


def test_rmsnorm_matches_reference_formula() -> None:
    torch.manual_seed(0)
    dim = 8
    eps = 1e-5
    module = RMSNorm(dim, eps=eps)
    with torch.no_grad():
        module.weight.copy_(torch.linspace(0.5, 1.5, dim))
    x = torch.randn(3, 5, dim)
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    expected = (x / rms) * module.weight
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_rmsnorm_scale_is_learnable() -> None:
    module = RMSNorm(4, eps=1e-6)
    x = torch.randn(2, 4, requires_grad=True)
    out = module(x)
    out.sum().backward()
    assert module.weight.grad is not None
    assert torch.count_nonzero(module.weight.grad) > 0
    assert x.grad is not None


def test_rmsnorm_unit_weight_normalizes_rms() -> None:
    module = RMSNorm(16, eps=1e-8)
    x = torch.randn(7, 16) * 5.0
    y = module(x)
    rms = torch.sqrt(y.pow(2).mean(dim=-1))
    torch.testing.assert_close(rms, torch.ones_like(rms), rtol=1e-5, atol=1e-5)


def test_rmsnorm_rejects_invalid_args() -> None:
    with pytest.raises(ValueError):
        RMSNorm(0)
    with pytest.raises(ValueError):
        RMSNorm(4, eps=0.0)
