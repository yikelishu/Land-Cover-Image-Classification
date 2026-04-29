from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .utils import ensure_dir


def plot_training_curves(history: dict[str, list[float]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    epochs = history["epoch"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history["train_accuracy"], label="Train Acc", linewidth=2)
    axes[1].plot(epochs, history["val_accuracy"], label="Val Acc", linewidth=2)
    axes[1].set_title("Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_overfitting_gap(history: dict[str, list[float]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    epochs = np.array(history["epoch"])
    train_acc = np.array(history["train_accuracy"])
    val_acc = np.array(history["val_accuracy"])
    gap = train_acc - val_acc

    figure, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, gap, color="#C44E52", linewidth=2)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Train-Val Accuracy Gap")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy Gap")
    ax.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
    normalize: bool = True,
) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    display_matrix = matrix.astype(np.float32)
    title = "Confusion Matrix"
    value_format = "d"
    if normalize:
        row_sums = np.maximum(display_matrix.sum(axis=1, keepdims=True), 1.0)
        display_matrix = display_matrix / row_sums
        title = "Normalized Confusion Matrix"
        value_format = ".2f"

    figure, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(display_matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    threshold = float(display_matrix.max()) * 0.55 if display_matrix.size else 0.0
    for row in range(display_matrix.shape[0]):
        for col in range(display_matrix.shape[1]):
            value = display_matrix[row, col]
            text = format(int(value), value_format) if not normalize else format(value, value_format)
            color = "white" if value > threshold else "black"
            ax.text(col, row, text, ha="center", va="center", color=color, fontsize=8)

    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_first_layer_weights(
    weights: np.ndarray,
    output_path: str | Path,
    image_shape: tuple[int, int, int] = (64, 64, 3),
    max_units: int = 25,
) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    num_units = min(weights.shape[1], max_units)
    grid_size = int(np.ceil(np.sqrt(num_units)))
    figure, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    axes = np.atleast_2d(axes)

    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index >= num_units:
            continue
        weight_image = weights[:, index].reshape(image_shape)
        min_value = float(weight_image.min())
        max_value = float(weight_image.max())
        normalized = (weight_image - min_value) / (max_value - min_value + 1e-8)
        axis.imshow(normalized)
        axis.set_title(f"Unit {index}", fontsize=9)

    figure.suptitle("First Layer Weights", fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_per_class_accuracy(
    per_class_accuracy: dict[str, float],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    class_names = list(per_class_accuracy.keys())
    values = np.array([per_class_accuracy[name] for name in class_names], dtype=np.float32)
    order = np.argsort(values)
    sorted_names = [class_names[index] for index in order]
    sorted_values = values[order]

    figure, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(sorted_names, sorted_values, color="#4C72B0")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Accuracy")
    ax.set_title("Per-Class Test Accuracy")
    ax.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, sorted_values):
        ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_top_confusions(
    matrix: np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
    top_k: int = 10,
) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    pairs: list[tuple[int, str]] = []
    for true_idx in range(matrix.shape[0]):
        for pred_idx in range(matrix.shape[1]):
            if true_idx == pred_idx:
                continue
            count = int(matrix[true_idx, pred_idx])
            if count > 0:
                pairs.append((count, f"{class_names[true_idx]} -> {class_names[pred_idx]}"))

    pairs.sort(reverse=True, key=lambda item: item[0])
    selected = pairs[:top_k]
    if not selected:
        return

    counts = [item[0] for item in selected][::-1]
    labels = [item[1] for item in selected][::-1]

    figure, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(labels, counts, color="#DD8452")
    ax.set_xlabel("Number of Misclassified Samples")
    ax.set_title(f"Top {len(selected)} Most Frequent Confusions")
    ax.grid(axis="x", alpha=0.25)
    for bar, count in zip(bars, counts):
        ax.text(count + 1, bar.get_y() + bar.get_height() / 2, str(count), va="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_confidence_histogram(
    correct_confidences: Sequence[float],
    incorrect_confidences: Sequence[float],
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    figure, ax = plt.subplots(figsize=(8, 4.8))
    bins = np.linspace(0.0, 1.0, 21)
    ax.hist(correct_confidences, bins=bins, alpha=0.65, label="Correct", color="#55A868")
    ax.hist(incorrect_confidences, bins=bins, alpha=0.65, label="Incorrect", color="#C44E52")
    ax.set_xlabel("Prediction Confidence")
    ax.set_ylabel("Sample Count")
    ax.set_title("Confidence Distribution of Predictions")
    ax.grid(alpha=0.2)
    ax.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_search_ranked_bar(
    run_names: Sequence[str],
    scores: Sequence[float],
    output_path: str | Path,
    title: str = "Validation Accuracy by Hyperparameter Run",
) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    figure, ax = plt.subplots(figsize=(11, 5))
    positions = np.arange(len(run_names))
    ax.bar(positions, scores, color="#4C72B0")
    ax.set_xticks(positions)
    ax.set_xticklabels(run_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Best Validation Accuracy")
    ax.set_title(title)
    ax.set_ylim(0.0, max(scores) * 1.12 if scores else 1.0)
    ax.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_search_grouped_bar(
    labels: Sequence[str],
    means: Sequence[float],
    output_path: str | Path,
    title: str,
    ylabel: str = "Mean Best Validation Accuracy",
) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    figure, ax = plt.subplots(figsize=(8, 4.8))
    positions = np.arange(len(labels))
    bars = ax.bar(positions, means, color="#8172B3")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.003, f"{value:.3f}", ha="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_misclassified_examples(
    examples: list[dict[str, object]],
    class_names: Sequence[str],
    output_path: str | Path,
    max_examples: int = 16,
) -> None:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    if not examples:
        return

    shown = examples[:max_examples]
    grid_size = int(np.ceil(np.sqrt(len(shown))))
    figure, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    axes = np.atleast_2d(axes)

    for axis in axes.flat:
        axis.axis("off")

    for axis, example in zip(axes.flat, shown):
        axis.imshow(example["image"])
        true_idx = int(example["true_label"])
        pred_idx = int(example["pred_label"])
        confidence = float(example["confidence"])
        axis.set_title(
            f"T:{class_names[true_idx]}\nP:{class_names[pred_idx]} ({confidence:.2f})",
            fontsize=8,
        )

    figure.suptitle("Misclassified Test Examples", fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
