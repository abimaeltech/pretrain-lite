"""Training loop with gradient accumulation, clipping, and checkpointing."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

from pretrain_lite.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from pretrain_lite.config import ModelConfig, TrainConfig
from pretrain_lite.data import CausalLMBatcher, load_token_stream
from pretrain_lite.model import TransformerLM
from pretrain_lite.scheduler import CosineWarmupScheduler


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


class Trainer:
    """Owns model, optimizer, scheduler, batcher, and checkpoint I/O."""

    def __init__(
        self,
        model_config: ModelConfig,
        train_config: TrainConfig,
        tokens: torch.Tensor | None = None,
    ) -> None:
        if train_config.seq_len > model_config.max_seq_len:
            raise ValueError(
                f"seq_len ({train_config.seq_len}) exceeds max_seq_len ({model_config.max_seq_len})"
            )
        self.model_config = model_config
        self.train_config = train_config
        self.device = torch.device(train_config.device)

        set_seed(train_config.seed)
        self.model = TransformerLM(model_config).to(self.device)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=train_config.lr,
            betas=(train_config.beta1, train_config.beta2),
            weight_decay=train_config.weight_decay,
        )
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            lr=train_config.lr,
            warmup_steps=train_config.warmup_steps,
            total_steps=train_config.max_steps,
            min_lr_ratio=train_config.min_lr_ratio,
            last_step=0,
        )

        min_tokens = train_config.seq_len + 1
        if tokens is None:
            tokens = load_token_stream(train_config.data_path, min_tokens=min_tokens)
        elif tokens.numel() < min_tokens:
            raise ValueError(
                f"token stream length {tokens.numel()} is shorter than seq_len+1 ({min_tokens})"
            )
        self.tokens = tokens.to(dtype=torch.long)
        self.batcher = CausalLMBatcher(
            self.tokens,
            batch_size=train_config.batch_size,
            seq_len=train_config.seq_len,
        )
        self.step = 0
        self.metrics: dict[str, Any] = {
            "losses": [],
            "lrs": [],
            "grad_norms": [],
            "tokens_seen": 0,
        }

    def _checkpoint_payload(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "step": self.step,
            "dataloader": self.batcher.state_dict(),
            "rng": capture_rng_state(),
            "model_config": self.model_config.to_dict(),
            "train_config": self.train_config.to_dict(),
            "metrics": self.metrics,
        }

    def save(self, path: str | Path) -> Path:
        return save_checkpoint(path, self._checkpoint_payload())

    def _write_checkpoints(self, latest_path: Path, out_dir: Path) -> None:
        """Write the latest checkpoint and a step-tagged copy for mid-run resume."""
        self.save(latest_path)
        step_path = out_dir / f"ckpt-step-{self.step:06d}.pt"
        if step_path.resolve() != latest_path.resolve():
            self.save(step_path)

    def load(self, path: str | Path, restore_rng: bool = True) -> dict[str, Any]:
        payload = load_checkpoint(path, map_location=self.device)
        loaded_model_cfg = ModelConfig.from_dict(payload["model_config"])
        if loaded_model_cfg.to_dict() != self.model_config.to_dict():
            raise ValueError("checkpoint model_config does not match the current trainer")
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.batcher.load_state_dict(payload["dataloader"])
        self.step = int(payload["step"])
        self.metrics = payload["metrics"]
        if restore_rng:
            restore_rng_state(payload["rng"])
        return payload

    def train_step(self) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        accum = self.train_config.grad_accum_steps
        loss_sum = 0.0
        tokens_in_step = 0
        for _ in range(accum):
            input_ids, targets = self.batcher.next_batch()
            input_ids = input_ids.to(self.device)
            targets = targets.to(self.device)
            _, loss = self.model(input_ids, targets)
            if loss is None:
                raise RuntimeError("model returned no loss")
            (loss / accum).backward()
            loss_sum += float(loss.item())
            tokens_in_step += int(input_ids.numel())

        if self.train_config.grad_clip > 0:
            grad_norm = float(clip_grad_norm_(self.model.parameters(), self.train_config.grad_clip))
        else:
            grad_norm = float(clip_grad_norm_(self.model.parameters(), float("inf")))
        self.optimizer.step()
        lr = float(self.optimizer.param_groups[0]["lr"])
        self.scheduler.step()
        self.step += 1

        mean_loss = loss_sum / accum
        self.metrics["losses"].append(mean_loss)
        self.metrics["lrs"].append(lr)
        self.metrics["grad_norms"].append(grad_norm)
        self.metrics["tokens_seen"] = int(self.metrics["tokens_seen"]) + tokens_in_step
        return {
            "step": float(self.step),
            "loss": mean_loss,
            "lr": lr,
            "grad_norm": grad_norm,
        }

    def fit(
        self,
        max_steps: int | None = None,
        checkpoint_path: str | Path | None = None,
        log: bool = True,
    ) -> dict[str, Any]:
        target = self.train_config.max_steps if max_steps is None else max_steps
        if target < self.step:
            raise ValueError(f"max_steps ({target}) is behind the current step ({self.step})")
        out_dir = Path(self.train_config.out_dir)
        ckpt_path = Path(checkpoint_path) if checkpoint_path else out_dir / "ckpt.pt"
        start = time.perf_counter()
        tokens_at_start = int(self.metrics["tokens_seen"])

        while self.step < target:
            stats = self.train_step()
            if log and (
                int(stats["step"]) % self.train_config.log_every == 0
                or int(stats["step"]) == target
            ):
                print(
                    f"step {int(stats['step']):4d}/{target}  "
                    f"loss {stats['loss']:.6f}  "
                    f"lr {stats['lr']:.6e}  "
                    f"grad_norm {stats['grad_norm']:.4f}",
                    flush=True,
                )
            if int(stats["step"]) % self.train_config.checkpoint_every == 0:
                self._write_checkpoints(ckpt_path, out_dir)

        self._write_checkpoints(ckpt_path, out_dir)
        elapsed = time.perf_counter() - start
        tokens_delta = int(self.metrics["tokens_seen"]) - tokens_at_start
        tokens_per_sec = tokens_delta / elapsed if elapsed > 0 else 0.0
        summary = {
            "steps": self.step,
            "final_loss": self.metrics["losses"][-1] if self.metrics["losses"] else None,
            "elapsed_sec": elapsed,
            "tokens_per_sec": tokens_per_sec,
            "tokens_seen": int(self.metrics["tokens_seen"]),
            "checkpoint": str(ckpt_path),
            "parameters": self.model.count_parameters(),
        }
        if log:
            print(
                f"done  steps={summary['steps']}  "
                f"final_loss={summary['final_loss']:.6f}  "
                f"tokens/s={summary['tokens_per_sec']:.1f}  "
                f"elapsed={summary['elapsed_sec']:.3f}s  "
                f"ckpt={summary['checkpoint']}",
                flush=True,
            )
        return summary


def build_trainer_from_checkpoint(
    path: str | Path,
    max_steps: int | None = None,
    out_dir: str | None = None,
    device: str = "cpu",
) -> Trainer:
    payload = load_checkpoint(path, map_location=device)
    model_config = ModelConfig.from_dict(payload["model_config"])
    train_config = TrainConfig.from_dict(payload["train_config"])
    train_config.device = device
    if max_steps is not None:
        train_config.max_steps = max_steps
    if out_dir is not None:
        train_config.out_dir = out_dir
    tokens = load_token_stream(
        train_config.data_path,
        min_tokens=train_config.seq_len + 1,
    )
    trainer = Trainer(model_config, train_config, tokens=tokens)
    trainer.load(path, restore_rng=True)
    return trainer
