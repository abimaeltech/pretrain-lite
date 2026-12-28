"""Lean CPU-friendly modern Transformer pre-training engine."""

from pretrain_lite.checkpoint import load_checkpoint, save_checkpoint
from pretrain_lite.config import ModelConfig, TrainConfig
from pretrain_lite.data import CausalLMBatcher, TokenSequenceDataset, encode_bytes
from pretrain_lite.model import TransformerLM
from pretrain_lite.scheduler import CosineWarmupScheduler
from pretrain_lite.trainer import Trainer, set_seed

__all__ = [
    "CausalLMBatcher",
    "CosineWarmupScheduler",
    "ModelConfig",
    "TokenSequenceDataset",
    "TrainConfig",
    "Trainer",
    "TransformerLM",
    "encode_bytes",
    "load_checkpoint",
    "save_checkpoint",
    "set_seed",
]

__version__ = "0.1.0"
