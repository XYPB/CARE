"""Local cosine annealing with warmup scheduler used by the vendored SA-Med2D trainer.

The original release expected a small third-party package named
``cosine_annealing_warmup``. That package is not available on PyPI under the
pinned requirement name, so CARE vendors the scheduler implementation needed by
``train_sam_med2d.py``.
"""
from __future__ import annotations

import math
from typing import Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


class CosineAnnealingWarmupRestarts(_LRScheduler):
    """Cosine annealing scheduler with linear warmup and optional restarts.

    Args mirror the commonly used ``cosine_annealing_warmup`` implementation.
    CARE uses a single cycle, but restart support is kept for compatibility
    with saved scheduler state dictionaries.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        first_cycle_steps: int,
        cycle_mult: float = 1.0,
        max_lr: float = 0.1,
        min_lr: float = 0.001,
        warmup_steps: int = 0,
        gamma: float = 1.0,
        last_epoch: int = -1,
    ) -> None:
        if first_cycle_steps <= 0:
            raise ValueError("first_cycle_steps must be positive")
        if cycle_mult < 1.0:
            raise ValueError("cycle_mult must be >= 1.0")
        if warmup_steps < 0 or warmup_steps >= first_cycle_steps:
            raise ValueError("warmup_steps must be in [0, first_cycle_steps)")
        self.first_cycle_steps = first_cycle_steps
        self.cycle_mult = cycle_mult
        self.base_max_lr = max_lr
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.gamma = gamma
        self.cur_cycle_steps = first_cycle_steps
        self.cycle = 0
        self.step_in_cycle = last_epoch
        super().__init__(optimizer, last_epoch)
        self.init_lr()

    def init_lr(self) -> None:
        self.base_lrs = []
        for group in self.optimizer.param_groups:
            group["lr"] = self.min_lr
            self.base_lrs.append(self.min_lr)

    def get_lr(self) -> list[float]:
        if self.step_in_cycle == -1:
            return self.base_lrs
        if self.step_in_cycle < self.warmup_steps and self.warmup_steps > 0:
            scale = self.step_in_cycle / self.warmup_steps
            return [base_lr + (self.max_lr - base_lr) * scale for base_lr in self.base_lrs]
        progress = (self.step_in_cycle - self.warmup_steps) / (self.cur_cycle_steps - self.warmup_steps)
        cosine = (1.0 + math.cos(math.pi * progress)) / 2.0
        return [self.min_lr + (self.max_lr - self.min_lr) * cosine for _ in self.base_lrs]

    def step(self, epoch: int | None = None) -> None:
        if epoch is None:
            epoch = self.last_epoch + 1
            self.step_in_cycle += 1
            if self.step_in_cycle >= self.cur_cycle_steps:
                self.cycle += 1
                self.step_in_cycle -= self.cur_cycle_steps
                self.cur_cycle_steps = int((self.cur_cycle_steps - self.warmup_steps) * self.cycle_mult) + self.warmup_steps
        else:
            if epoch >= self.first_cycle_steps:
                if self.cycle_mult == 1.0:
                    self.step_in_cycle = epoch % self.first_cycle_steps
                    self.cycle = epoch // self.first_cycle_steps
                else:
                    n = int(math.log((epoch / self.first_cycle_steps * (self.cycle_mult - 1) + 1), self.cycle_mult))
                    self.cycle = n
                    self.step_in_cycle = epoch - int(self.first_cycle_steps * (self.cycle_mult**n - 1) / (self.cycle_mult - 1))
                    self.cur_cycle_steps = self.first_cycle_steps * self.cycle_mult**n
            else:
                self.cur_cycle_steps = self.first_cycle_steps
                self.step_in_cycle = epoch
        self.max_lr = self.base_max_lr * (self.gamma ** self.cycle)
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group["lr"] = lr

    def state_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items() if key != "optimizer"}
