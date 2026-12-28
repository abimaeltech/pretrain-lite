"""Linear warmup followed by cosine decay."""

from __future__ import annotations

import math
from typing import Any

from torch.optim import Optimizer


class CosineWarmupScheduler:
    """Learning-rate schedule with serializable step state.

    For completed-step index ``s`` (0-based, the step about to run):

    * if ``s < warmup_steps``: linear warmup from ``lr / warmup_steps`` to ``lr``
      using ``(s + 1) / warmup_steps``
    * otherwise: cosine decay from ``lr`` to ``lr * min_lr_ratio`` over the
      remaining steps, then hold at the minimum

    ``step()`` advances the internal counter after an optimizer update and
    writes the next learning rate into every param group.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        lr: float,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.1,
        last_step: int = 0,
    ) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if warmup_steps > total_steps:
            raise ValueError("warmup_steps cannot exceed total_steps")

        self.optimizer = optimizer
        self.lr = float(lr)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.min_lr_ratio = float(min_lr_ratio)
        self.min_lr = self.lr * self.min_lr_ratio
        self.last_step = int(last_step)
        self._apply_lr(self.get_lr(self.last_step))

    def get_lr(self, step: int | None = None) -> float:
        s = self.last_step if step is None else int(step)
        if s < 0:
            raise ValueError("step must be >= 0")
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return self.lr * float(s + 1) / float(self.warmup_steps)
        if s >= self.total_steps:
            return self.min_lr
        decay_steps = max(1, self.total_steps - self.warmup_steps)
        progress = float(s - self.warmup_steps) / float(decay_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.lr - self.min_lr) * cosine

    def _apply_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> float:
        self.last_step += 1
        lr = self.get_lr(self.last_step)
        self._apply_lr(lr)
        return lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "lr": self.lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "last_step": self.last_step,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.lr = float(state["lr"])
        self.warmup_steps = int(state["warmup_steps"])
        self.total_steps = int(state["total_steps"])
        self.min_lr_ratio = float(state["min_lr_ratio"])
        self.min_lr = self.lr * self.min_lr_ratio
        self.last_step = int(state["last_step"])
        self._apply_lr(self.get_lr(self.last_step))
