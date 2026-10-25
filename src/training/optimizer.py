"""Custom SGD with momentum and Adam optimizers matching PyTorch semantics."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional

import torch
from torch.optim import Optimizer


class CustomSGDMomentum(Optimizer):
    """Custom SGD with momentum and optional L2 weight decay."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad
                if weight_decay != 0.0:
                    d_p = d_p + weight_decay * p

                if momentum != 0.0:
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = d_p.clone().detach()
                        state["momentum_buffer"] = buf
                    else:
                        buf.mul_(momentum).add_(d_p)
                    update = buf
                else:
                    update = d_p

                p.add_(update, alpha=-lr)
        return loss


class CustomAdam(Optimizer):
    """Custom Adam optimizer with exact first- and second-moment bias correction."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("CustomAdam does not support sparse gradients.")

                if weight_decay != 0.0:
                    grad = grad + weight_decay * p

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step_t = state["step"]

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                bias_correction1 = 1.0 - (beta1**step_t)
                bias_correction2 = 1.0 - (beta2**step_t)

                step_size = lr / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def build_optimizer(model: torch.nn.Module, training_cfg: Dict[str, Any]) -> Optimizer:
    """Instantiate configured optimizer (custom or PyTorch built-in)."""
    name = str(training_cfg.get("optimizer", "adam")).lower().strip()
    lr = float(training_cfg.get("learning_rate", 1e-3))
    weight_decay = float(training_cfg.get("weight_decay", 0.0))
    momentum = float(training_cfg.get("momentum", 0.9))

    if name in {"adam", "custom_adam"}:
        return CustomAdam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "torch_adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name in {"sgd", "custom_sgd"}:
        return CustomSGDMomentum(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    if name == "torch_sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    raise ValueError(f"Unknown optimizer '{name}'.")


def build_scheduler(
    optimizer: Optimizer,
    training_cfg: Dict[str, Any],
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    """Instantiate optional learning rate scheduler."""
    sched_name = str(training_cfg.get("scheduler", "none")).lower().strip()
    epochs = int(training_cfg.get("epochs", 10))
    if sched_name in {"none", ""}:
        return None
    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if sched_name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(training_cfg.get("lr_step_size", max(1, epochs // 3))),
            gamma=float(training_cfg.get("lr_gamma", 0.5)),
        )
    raise ValueError(f"Unknown scheduler '{sched_name}'.")
