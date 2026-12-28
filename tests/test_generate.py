"""Generation edge cases."""

from __future__ import annotations

import pytest
import torch

from pretrain_lite.generate import generate_tokens
from pretrain_lite.model import TransformerLM
from tests.conftest import tiny_model_config


def test_greedy_generate_extends_prompt() -> None:
    torch.manual_seed(0)
    model = TransformerLM(tiny_model_config(max_seq_len=16))
    prompt = torch.tensor([10, 11, 12])
    out = generate_tokens(model, prompt, max_new_tokens=5, temperature=0.0)
    assert out.shape == (8,)
    torch.testing.assert_close(out[:3], prompt)


def test_generate_rejects_empty_prompt_and_bad_temperature() -> None:
    model = TransformerLM(tiny_model_config())
    with pytest.raises(ValueError, match="at least one token"):
        generate_tokens(model, torch.tensor([], dtype=torch.long), max_new_tokens=1)
    with pytest.raises(ValueError, match="temperature"):
        generate_tokens(model, torch.tensor([1, 2]), max_new_tokens=1, temperature=-0.1)
