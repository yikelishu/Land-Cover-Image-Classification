from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .layers import Parameter


class SGD:
    def __init__(
        self,
        lr: float,
        weight_decay: float = 0.0,
        momentum: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        self.lr = lr
        self.base_lr = lr
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.nesterov = nesterov
        self._velocity: dict[int, np.ndarray] = {}

    def step(self, parameters: list[Parameter]) -> None:
        for parameter in parameters:
            grad = parameter.grad
            if parameter.apply_weight_decay and self.weight_decay > 0.0:
                grad = grad + self.weight_decay * parameter.value

            if self.momentum > 0.0:
                velocity = self._velocity.get(id(parameter.value))
                if velocity is None:
                    velocity = np.zeros_like(parameter.value)
                    self._velocity[id(parameter.value)] = velocity
                velocity *= self.momentum
                velocity -= self.lr * grad
                if self.nesterov:
                    parameter.value += self.momentum * velocity - self.lr * grad
                else:
                    parameter.value += velocity
            else:
                parameter.value -= self.lr * grad


class LRScheduler:
    def step(self, epoch: int) -> float:
        raise NotImplementedError


class StepLRScheduler(LRScheduler):
    def __init__(self, optimizer: SGD, step_size: int, gamma: float) -> None:
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma

    def step(self, epoch: int) -> float:
        factor = self.gamma ** (epoch // self.step_size)
        self.optimizer.lr = self.optimizer.base_lr * factor
        return self.optimizer.lr


class CosineLRScheduler(LRScheduler):
    def __init__(self, optimizer: SGD, max_epochs: int, min_lr: float = 0.0) -> None:
        self.optimizer = optimizer
        self.max_epochs = max_epochs
        self.min_lr = min_lr

    def step(self, epoch: int) -> float:
        progress = min(max(epoch, 0), self.max_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress / self.max_epochs))
        self.optimizer.lr = self.min_lr + (self.optimizer.base_lr - self.min_lr) * cosine
        return self.optimizer.lr


class ConstantLRScheduler(LRScheduler):
    def __init__(self, optimizer: SGD) -> None:
        self.optimizer = optimizer

    def step(self, epoch: int) -> float:
        _ = epoch
        self.optimizer.lr = self.optimizer.base_lr
        return self.optimizer.lr


@dataclass
class SchedulerConfig:
    name: str
    step_size: int = 10
    gamma: float = 0.5
    min_lr: float = 0.0
    max_epochs: int = 1


def build_scheduler(optimizer: SGD, config: SchedulerConfig) -> LRScheduler:
    name = config.name.lower()
    if name == "step":
        return StepLRScheduler(optimizer, step_size=config.step_size, gamma=config.gamma)
    if name == "cosine":
        return CosineLRScheduler(optimizer, max_epochs=config.max_epochs, min_lr=config.min_lr)
    if name == "constant":
        return ConstantLRScheduler(optimizer)
    raise ValueError(f"Unsupported scheduler: {config.name}")

