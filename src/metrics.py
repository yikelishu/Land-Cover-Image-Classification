from __future__ import annotations

from typing import Sequence

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def accuracy_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    predictions = np.argmax(logits, axis=1)
    return float(np.mean(predictions == targets))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label), int(pred_label)] += 1
    return matrix


def per_class_accuracy(matrix: np.ndarray, class_names: Sequence[str]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for class_index, class_name in enumerate(class_names):
        total = matrix[class_index].sum()
        metrics[class_name] = float(matrix[class_index, class_index] / total) if total else 0.0
    return metrics


def balanced_accuracy(matrix: np.ndarray) -> float:
    class_totals = matrix.sum(axis=1)
    class_hits = np.diag(matrix)
    valid = class_totals > 0
    if not np.any(valid):
        return 0.0
    return float(np.mean(class_hits[valid] / class_totals[valid]))

