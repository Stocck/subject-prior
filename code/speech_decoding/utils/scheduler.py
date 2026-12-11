from __future__ import annotations

import math
import torch
from torch.optim.lr_scheduler import _LRScheduler


class ThreePhaseLRScheduler(_LRScheduler):
    """3-Phase Learning Rate Scheduler with Warmup, Stable plateau, and 1/x Inverse Decay.

    Phases:
    1. Start (Warmup): LR linearly increases from base_lr * warmup_start_factor to base_lr.
    2. Mid (Stable): LR remains constant at base_lr.
    3. End (Decay / Calibration): LR decays as base_lr / (1 + gamma * x),
       where x = step - decay_start_step + 1.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Wrapped optimizer.
    total_steps : int
        Total number of steps (or epochs).
    warmup_steps : int
        Number of steps/epochs for Phase 1 (Warmup).
    stable_steps : int
        Number of steps/epochs for Phase 2 (Stable plateau).
    decay_steps : int
        Number of steps/epochs for Phase 3 (Inverse 1/x Decay).
    gamma : float
        Decay rate coefficient for 1/x law: lr = base_lr / (1 + gamma * x). Default 0.5.
    warmup_start_factor : float
        Initial factor for warmup start: lr_start = base_lr * warmup_start_factor. Default 0.01.
    last_epoch : int
        The index of last epoch. Default -1.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: int,
        stable_steps: int,
        decay_steps: int,
        gamma: float = 0.5,
        warmup_start_factor: float = 0.01,
        last_epoch: int = -1,
    ) -> None:
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(0, warmup_steps)
        self.stable_steps = max(0, stable_steps)
        self.decay_steps = max(1, decay_steps)
        self.gamma = gamma
        self.warmup_start_factor = warmup_start_factor

        self.decay_start_step = self.warmup_steps + self.stable_steps

        super().__init__(optimizer, last_epoch)

    def get_phase(self, step: int | None = None) -> str:
        """Return the current training phase name ('warmup', 'stable', or 'decay')."""
        if step is None:
            step = self.last_epoch
        if step < self.warmup_steps:
            return "warmup"
        elif step < self.decay_start_step:
            return "stable"
        else:
            return "decay"

    def get_lr(self) -> list[float]:
        step = self.last_epoch
        phase = self.get_phase(step)

        lrs = []
        for base_lr in self.base_lrs:
            if phase == "warmup":
                # Phase 1: Linear warmup
                if self.warmup_steps == 0:
                    lr = base_lr
                else:
                    alpha = step / float(self.warmup_steps)
                    factor = self.warmup_start_factor + (1.0 - self.warmup_start_factor) * alpha
                    lr = base_lr * factor
            elif phase == "stable":
                # Phase 2: Constant stable plateau
                lr = base_lr
            else:
                # Phase 3: Inverse 1/x decay
                x = (step - self.decay_start_step) + 1  # 1, 2, 3...
                decay_factor = 1.0 / (1.0 + self.gamma * x)
                lr = base_lr * decay_factor
            lrs.append(lr)
        return lrs
