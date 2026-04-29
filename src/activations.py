from __future__ import annotations

import numpy as np

from .layers import Layer


class ReLU(Layer):
    def __init__(self) -> None:
        super().__init__()
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return np.maximum(x, 0.0)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._mask is None:
            raise RuntimeError("ReLU.backward called before forward.")
        return grad_output * self._mask


class LeakyReLU(Layer):
    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = negative_slope
        self._input: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        return np.where(x > 0, x, self.negative_slope * x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._input is None:
            raise RuntimeError("LeakyReLU.backward called before forward.")
        grad = np.ones_like(self._input, dtype=np.float32)
        grad[self._input < 0] = self.negative_slope
        return grad_output * grad


class Tanh(Layer):
    def __init__(self) -> None:
        super().__init__()
        self._output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._output = np.tanh(x)
        return self._output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._output is None:
            raise RuntimeError("Tanh.backward called before forward.")
        return grad_output * (1.0 - self._output * self._output)


class Sigmoid(Layer):
    def __init__(self) -> None:
        super().__init__()
        self._output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        clipped = np.clip(x, -50.0, 50.0)
        self._output = 1.0 / (1.0 + np.exp(-clipped))
        return self._output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._output is None:
            raise RuntimeError("Sigmoid.backward called before forward.")
        return grad_output * self._output * (1.0 - self._output)


def build_activation(name: str) -> Layer:
    normalized = name.lower()
    if normalized == "relu":
        return ReLU()
    if normalized == "leaky_relu":
        return LeakyReLU()
    if normalized == "tanh":
        return Tanh()
    if normalized == "sigmoid":
        return Sigmoid()
    raise ValueError(f"Unsupported activation: {name}")

