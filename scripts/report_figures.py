#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import EuroSATDataModule
from src.metrics import softmax
from src.model import MLP
from src.visualize import (
    plot_confidence_histogram,
    plot_overfitting_gap,
    plot_per_class_accuracy,
    plot_search_grouped_bar,
    plot_search_ranked_bar,
    plot_top_confusions,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate extra report figures for EuroSAT experiments.")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--run-name", type=str, default="eurosat-mlp-baseline")
    parser.add_argument("--search-name", type=str, default="eurosat-search-v1")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cache-images", action="store_true")
    return parser


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def collect_prediction_confidences(project_root: Path, run_name: str, batch_size: int, cache_images: bool) -> tuple[list[float], list[float]]:
    checkpoint_path = project_root / "outputs" / "experiments" / run_name / "checkpoints" / "best_model.npz"
    metadata = MLP.peek_checkpoint_metadata(checkpoint_path)
    model_config = metadata["model_config"]
    data_config = metadata["data_config"]

    model = MLP(**model_config)
    model.load_checkpoint(checkpoint_path)
    model.eval()

    data_module = EuroSATDataModule(
        data_dir=data_config["data_dir"],
        train_ratio=data_config["train_ratio"],
        val_ratio=data_config["val_ratio"],
        test_ratio=data_config["test_ratio"],
        seed=data_config["seed"],
        image_size=tuple(data_config["image_size"]),
        train_augment=False,
        subset_fraction=data_config["subset_fraction"],
        cache_dir=project_root / "outputs" / "cache",
        cache_images=cache_images,
        cache_size=2048,
        normalization_stats=data_config["normalization_stats"],
    )
    data_module.prepare()

    correct_confidences: list[float] = []
    incorrect_confidences: list[float] = []
    for features, labels in data_module.iterate_batches("test", batch_size=batch_size, shuffle=False, augment=False):
        logits = model.forward(features)
        probabilities = softmax(logits)
        predictions = np.argmax(probabilities, axis=1)
        confidences = probabilities[np.arange(labels.shape[0]), predictions]
        for pred, label, confidence in zip(predictions, labels, confidences):
            if int(pred) == int(label):
                correct_confidences.append(float(confidence))
            else:
                incorrect_confidences.append(float(confidence))
    return correct_confidences, incorrect_confidences


def generate_experiment_figures(project_root: Path, run_name: str, batch_size: int, cache_images: bool) -> None:
    run_root = project_root / "outputs" / "experiments" / run_name
    logs_dir = run_root / "logs"
    figures_dir = run_root / "figures"
    evaluation_dir = run_root / "evaluation"

    history = load_json(logs_dir / "history.json")
    summary = load_json(logs_dir / "summary.json")
    eval_metrics = load_json(evaluation_dir / "logs" / "test_metrics.json")

    plot_overfitting_gap(history, figures_dir / "overfitting_gap.png")
    plot_per_class_accuracy(summary["test_metrics"]["per_class_accuracy"], figures_dir / "per_class_accuracy.png")
    plot_top_confusions(
        np.array(summary["test_metrics"]["confusion_matrix"], dtype=np.int64),
        summary["data_summary"]["class_names"],
        figures_dir / "top_confusions.png",
    )

    correct_confidences, incorrect_confidences = collect_prediction_confidences(
        project_root,
        run_name,
        batch_size=batch_size,
        cache_images=cache_images,
    )
    if correct_confidences and incorrect_confidences:
        plot_confidence_histogram(
            correct_confidences,
            incorrect_confidences,
            figures_dir / "confidence_distribution.png",
        )


def generate_search_figures(project_root: Path, search_name: str) -> None:
    search_root = project_root / "outputs" / "searches" / search_name
    results_path = search_root / "results.csv"
    if not results_path.exists():
        raise FileNotFoundError(f"Search results not found: {results_path}")

    rows = list(csv.DictReader(results_path.open("r", encoding="utf-8")))
    run_names = [row["run_name"] for row in rows]
    scores = [float(row["best_val_accuracy"]) for row in rows]
    plot_search_ranked_bar(run_names, scores, search_root / "ranked_val_accuracy.png")

    for group_key in ("activation", "hidden_dims", "lr", "weight_decay", "dropout"):
        grouped: defaultdict[str, list[float]] = defaultdict(list)
        for row in rows:
            grouped[row[group_key]].append(float(row["best_val_accuracy"]))
        labels = list(grouped.keys())
        means = [sum(grouped[label]) / len(grouped[label]) for label in labels]
        order = np.argsort(means)[::-1]
        ordered_labels = [labels[index] for index in order]
        ordered_means = [means[index] for index in order]
        plot_search_grouped_bar(
            ordered_labels,
            ordered_means,
            search_root / f"grouped_{group_key}.png",
            title=f"Mean Validation Accuracy by {group_key}",
        )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    project_root = Path(args.project_root)
    generate_experiment_figures(project_root, args.run_name, batch_size=args.batch_size, cache_images=args.cache_images)
    generate_search_figures(project_root, args.search_name)
    print("Extra report figures generated successfully.")


if __name__ == "__main__":
    main()
