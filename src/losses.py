from __future__ import annotations

import numpy as np


class SoftmaxCrossEntropyLoss:
    def __init__(self) -> None:
        self._probs: np.ndarray | None = None
        self._targets: np.ndarray | None = None

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_partition = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True) + 1e-12)
        log_probs = shifted - log_partition
        probs = np.exp(log_probs)
        batch_indices = np.arange(targets.shape[0])
        loss = -float(np.mean(log_probs[batch_indices, targets]))
        self._probs = probs
        self._targets = targets
        return loss, probs

    def backward(self) -> np.ndarray:
        if self._probs is None or self._targets is None:
            raise RuntimeError("Loss.backward called before forward.")
        grad = self._probs.copy()
        batch_size = self._targets.shape[0]
        grad[np.arange(batch_size), self._targets] -= 1.0
        grad /= batch_size
        return grad
