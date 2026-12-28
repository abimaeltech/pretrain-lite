"""Train/model config validation and serialization."""

from __future__ import annotations

import pytest

from pretrain_lite.config import ModelConfig, TrainConfig


def test_config_roundtrip() -> None:
    model = ModelConfig(d_model=32, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=16)
    train = TrainConfig(batch_size=2, seq_len=8, max_steps=3, data_path=None)
    assert ModelConfig.from_dict(model.to_dict()).to_dict() == model.to_dict()
    assert TrainConfig.from_dict(train.to_dict()).to_dict() == train.to_dict()


def test_train_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        TrainConfig(batch_size=0)
    with pytest.raises(ValueError):
        TrainConfig(grad_accum_steps=0)
    with pytest.raises(ValueError):
        TrainConfig(min_lr_ratio=1.5)
    with pytest.raises(ValueError):
        TrainConfig(lr=-1.0)
