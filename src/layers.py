from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Parameter:
    name: str
    value: np.ndarray
    grad: np.ndarray
    apply_weight_decay: bool = True


class Layer:
    def __init__(self) -> None:
        self.training = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def parameters(self) -> list[Parameter]:
        return []

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False


class Linear(Layer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator,
        name: str,
        init: str = "he",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.name = name

        if init == "he":
            scale = np.sqrt(2.0 / in_features)
            self.weights = (rng.standard_normal((in_features, out_features)) * scale).astype(np.float32)
        elif init == "xavier":
            limit = np.sqrt(6.0 / (in_features + out_features))
            self.weights = rng.uniform(-limit, limit, (in_features, out_features)).astype(np.float32)
        else:
            scale = np.sqrt(1.0 / in_features)
            self.weights = (rng.standard_normal((in_features, out_features)) * scale).astype(np.float32)

        self.bias = np.zeros((out_features,), dtype=np.float32)
        self.grad_weights = np.zeros_like(self.weights)
        self.grad_bias = np.zeros_like(self.bias)
        self._cached_input: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cached_input = x
        return x @ self.weights + self.bias

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._cached_input is None:
            raise RuntimeError("Linear.backward called before forward.")

        self.grad_weights[...] = self._cached_input.T @ grad_output
        self.grad_bias[...] = np.sum(grad_output, axis=0)
        grad_input = grad_output @ self.weights.T
        return grad_input

    def parameters(self) -> list[Parameter]:
        return [
            Parameter(
                name=f"{self.name}.weights",
                value=self.weights,
                grad=self.grad_weights,
                apply_weight_decay=True,
            ),
            Parameter(
                name=f"{self.name}.bias",
                value=self.bias,
                grad=self.grad_bias,
                apply_weight_decay=False,
            ),
        ]


class Dropout(Layer):
    def __init__(self, p: float, seed: int) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout probability must be in [0, 1).")
        self.p = p
        self.keep_prob = 1.0 - p
        self.rng = np.random.default_rng(seed)
        self._mask: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            self._mask = None
            return x
        self._mask = (self.rng.random(x.shape) < self.keep_prob).astype(np.float32) / self.keep_prob
        return x * self._mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._mask is None:
            return grad_output
        return grad_output * self._mask
