"""Model construction, weight tying, and forward/loss behavior."""

from __future__ import annotations

import pytest
import torch

from pretrain_lite.config import ModelConfig
from pretrain_lite.model import TransformerLM
from tests.conftest import tiny_model_config


def test_weight_tying_shares_storage() -> None:
    tied = TransformerLM(tiny_model_config(tie_weights=True))
    untied = TransformerLM(tiny_model_config(tie_weights=False))
    assert tied.lm_head.weight.data_ptr() == tied.tok_emb.weight.data_ptr()
    assert untied.lm_head.weight.data_ptr() != untied.tok_emb.weight.data_ptr()
    assert tied.count_parameters() < untied.count_parameters()


def test_forward_loss_is_finite_and_matches_cross_entropy() -> None:
    torch.manual_seed(7)
    model = TransformerLM(tiny_model_config())
    ids = torch.randint(0, 256, (3, 8))
    targets = torch.randint(0, 256, (3, 8))
    logits, loss = model(ids, targets)
    assert logits.shape == (3, 8, 256)
    expected = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))
    torch.testing.assert_close(loss, expected)
    assert torch.isfinite(loss)


def test_model_rejects_bad_sequence_and_shapes() -> None:
    model = TransformerLM(tiny_model_config(max_seq_len=8))
    with pytest.raises(ValueError, match="exceeds"):
        model(torch.randint(0, 256, (1, 9)))
    with pytest.raises(ValueError, match="shape"):
        model(torch.randint(0, 256, (8,)))
    ids = torch.randint(0, 256, (2, 4))
    with pytest.raises(ValueError, match="same shape"):
        model(ids, torch.randint(0, 256, (2, 5)))


def test_model_config_requires_even_head_dim() -> None:
    with pytest.raises(ValueError, match="even"):
        ModelConfig(d_model=12, n_heads=4, n_kv_heads=2)
