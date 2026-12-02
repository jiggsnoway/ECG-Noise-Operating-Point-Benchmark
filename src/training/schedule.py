"""Learning-rate schedules and early stopping.

Two schedules (decision D-38):
  cosine            : per-step linear warmup + cosine decay to min_lr_ratio * lr over optim.epochs.
                      Used ONLY in 15-epoch HPO trials (anneals fully inside the trial).
  reduce_on_plateau : per-step linear warmup over warmup_epochs, then torch ReduceLROnPlateau stepped once
                      per epoch on the Fold-9 selection macro-AUROC (mode="max"). Used for ALL final runs.
"""
from __future__ import annotations

import math

import torch

PLATEAU_DEFAULTS = {"factor": 0.5, "patience": 3, "threshold": 1e-4, "threshold_mode": "rel", "min_lr": 1e-6}


class LRController:
    """Uniform interface: .on_step() after every optimiser step, .on_epoch_end(epoch, metric) after validation.
    Records the epochs at which the LR was reduced (plateau schedule)."""

    def __init__(self, opt: torch.optim.Optimizer, optim_cfg: dict, steps_per_epoch: int):
        self.opt = opt
        self.kind = optim_cfg.get("scheduler", "cosine")
        self.base_lrs = [g["lr"] for g in opt.param_groups]
        self.warm_steps = int(round(float(optim_cfg.get("warmup_epochs", 0)) * steps_per_epoch))
        self.step_n = 0
        self.reductions: list[int] = []
        if self.kind == "cosine":
            total = steps_per_epoch * int(optim_cfg["epochs"])
            floor = float(optim_cfg.get("min_lr_ratio", 0.01))
            warm = self.warm_steps

            def lam(step: int) -> float:
                if warm > 0 and step < warm:
                    return (step + 1) / warm
                prog = min(1.0, (step - warm) / max(1.0, total - warm))
                return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog))

            self.sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
        elif self.kind == "reduce_on_plateau":
            p = {**PLATEAU_DEFAULTS, **optim_cfg.get("plateau", {})}
            self.plateau_cfg = p
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="max", factor=p["factor"], patience=p["patience"], threshold=p["threshold"],
                threshold_mode=p["threshold_mode"], min_lr=p["min_lr"])
            if self.warm_steps > 0:
                self._set_scale(1.0 / self.warm_steps)
        else:
            raise ValueError(f"unknown scheduler {self.kind}")

    def _set_scale(self, s: float) -> None:
        for g, b in zip(self.opt.param_groups, self.base_lrs):
            g["lr"] = b * s

    @property
    def lr(self) -> float:
        return float(self.opt.param_groups[0]["lr"])

    @property
    def in_warmup(self) -> bool:
        return self.step_n < self.warm_steps

    def on_step(self) -> None:
        self.step_n += 1
        if self.kind == "cosine":
            self.sched.step()
        elif self.warm_steps > 0 and self.step_n <= self.warm_steps:
            self._set_scale(min(1.0, (self.step_n + 1) / self.warm_steps))

    def on_epoch_end(self, epoch: int, metric: float) -> None:
        if self.kind != "reduce_on_plateau" or self.in_warmup:
            return
        before = self.lr
        self.sched.step(metric)
        if self.lr < before - 1e-15:
            self.reductions.append(epoch)


class EarlyStopper:
    """Stop after `patience` consecutive epochs without improvement of the monitored metric (mode max)."""

    def __init__(self, patience: int):
        self.patience = int(patience)
        self.best = -math.inf
        self.best_epoch = 0
        self.bad = 0

    def update(self, epoch: int, metric: float) -> tuple[bool, bool]:
        """Returns (improved, should_stop)."""
        if metric > self.best:
            self.best, self.best_epoch, self.bad = metric, epoch, 0
            return True, False
        self.bad += 1
        return False, self.bad >= self.patience
