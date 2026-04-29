from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import EuroSATDataModule
from .losses import SoftmaxCrossEntropyLoss
from .metrics import accuracy_from_logits, balanced_accuracy, confusion_matrix, per_class_accuracy, softmax
from .model import MLP
from .optim import LRScheduler, SGD
from .utils import clip_grad_norm, ensure_dir, format_seconds, save_json
from .visualize import (
    plot_confusion_matrix,
    plot_first_layer_weights,
    plot_misclassified_examples,
    plot_training_curves,
)


@dataclass
class TrainerConfig:
    epochs: int
    batch_size: int
    grad_clip_norm: float
    early_stopping_patience: int
    min_delta: float
    run_name: str
    save_analysis: bool


class Trainer:
    def __init__(
        self,
        model: MLP,
        optimizer: SGD,
        scheduler: LRScheduler,
        data_module: EuroSATDataModule,
        output_dir: str | Path,
        config: TrainerConfig,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.data_module = data_module
        self.output_dir = Path(output_dir)
        self.config = config
        self.loss_fn = SoftmaxCrossEntropyLoss()

        self.checkpoint_dir = ensure_dir(self.output_dir / "checkpoints")
        self.figure_dir = ensure_dir(self.output_dir / "figures")
        self.log_dir = ensure_dir(self.output_dir / "logs")
        self.history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": [],
            "lr": [],
        }

    def fit(self, evaluate_test: bool = True) -> dict[str, Any]:
        self.data_module.prepare()
        best_val_accuracy = float("-inf")
        best_epoch = 0
        patience_counter = 0
        best_checkpoint = self.checkpoint_dir / "best_model.npz"
        start_time = time.time()

        for epoch in range(1, self.config.epochs + 1):
            epoch_start = time.time()
            train_metrics = self._train_epoch(epoch)
            val_metrics = self.evaluate_split("val")
            current_lr = self.scheduler.step(epoch)

            self.history["epoch"].append(epoch)
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["train_accuracy"].append(train_metrics["accuracy"])
            self.history["val_accuracy"].append(val_metrics["accuracy"])
            self.history["lr"].append(current_lr)

            improved = val_metrics["accuracy"] > best_val_accuracy + self.config.min_delta
            if improved:
                best_val_accuracy = val_metrics["accuracy"]
                best_epoch = epoch
                patience_counter = 0
                metadata = self._build_checkpoint_metadata(best_epoch, best_val_accuracy)
                self.model.save_checkpoint(best_checkpoint, metadata)
            else:
                patience_counter += 1

            elapsed = format_seconds(time.time() - epoch_start)
            print(
                f"[Epoch {epoch:03d}] "
                f"train_loss={train_metrics['loss']:.4f} "
                f"train_acc={train_metrics['accuracy']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} "
                f"lr={current_lr:.6f} "
                f"time={elapsed}"
            )

            if patience_counter >= self.config.early_stopping_patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

        summary = {
            "run_name": self.config.run_name,
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val_accuracy,
            "duration_seconds": time.time() - start_time,
            "data_summary": self.data_module.describe(),
        }

        self._save_training_logs(summary)

        if best_checkpoint.exists():
            self.model.load_checkpoint(best_checkpoint)

        if self.config.save_analysis:
            plot_training_curves(self.history, self.figure_dir / "training_curves.png")
            plot_first_layer_weights(self.model.first_layer_weights(), self.figure_dir / "first_layer_weights.png")

        if evaluate_test and best_checkpoint.exists():
            test_metrics = self.evaluate_split("test", collect_examples=self.config.save_analysis)
            if self.config.save_analysis:
                plot_confusion_matrix(
                    test_metrics["confusion_matrix"],
                    self.data_module.class_names,
                    self.figure_dir / "confusion_matrix.png",
                    normalize=True,
                )
                plot_misclassified_examples(
                    test_metrics["misclassified_examples"],
                    self.data_module.class_names,
                    self.figure_dir / "misclassified_examples.png",
                )
            summary["test_metrics"] = self._serialize_metrics(test_metrics)

        save_json(self.log_dir / "summary.json", summary)
        return summary

    def evaluate_split(self, split: str, collect_examples: bool = False) -> dict[str, Any]:
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        all_logits: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []
        all_paths: list[str] = []

        for batch in self.data_module.iterate_batches(
            split,
            batch_size=self.config.batch_size,
            shuffle=False,
            augment=False,
            include_paths=True,
        ):
            inputs, targets, paths = batch
            logits = self.model.forward(inputs)
            data_loss, _ = self.loss_fn.forward(logits, targets)
            reg_loss = 0.5 * self.optimizer.weight_decay * self.model.l2_penalty()
            batch_size = targets.shape[0]

            total_loss += (data_loss + reg_loss) * batch_size
            total_correct += int(np.sum(np.argmax(logits, axis=1) == targets))
            total_samples += batch_size
            all_logits.append(logits)
            all_targets.append(targets)
            all_paths.extend(paths.tolist())

        logits_array = np.concatenate(all_logits, axis=0)
        targets_array = np.concatenate(all_targets, axis=0)
        predictions = np.argmax(logits_array, axis=1)
        matrix = confusion_matrix(targets_array, predictions, num_classes=len(self.data_module.class_names))

        metrics: dict[str, Any] = {
            "loss": total_loss / max(total_samples, 1),
            "accuracy": total_correct / max(total_samples, 1),
            "balanced_accuracy": balanced_accuracy(matrix),
            "per_class_accuracy": per_class_accuracy(matrix, self.data_module.class_names),
            "confusion_matrix": matrix,
        }

        if collect_examples:
            metrics["misclassified_examples"] = self._collect_misclassified_examples(
                all_paths,
                targets_array,
                logits_array,
            )

        return metrics

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for inputs, targets in self.data_module.iterate_batches(
            "train",
            batch_size=self.config.batch_size,
            epoch=epoch,
            shuffle=True,
            augment=True,
        ):
            logits = self.model.forward(inputs)
            data_loss, _ = self.loss_fn.forward(logits, targets)
            reg_loss = 0.5 * self.optimizer.weight_decay * self.model.l2_penalty()
            total_batch_loss = data_loss + reg_loss

            grad_logits = self.loss_fn.backward()
            self.model.backward(grad_logits)
            if self.config.grad_clip_norm > 0.0:
                clip_grad_norm(self.model.parameters(), self.config.grad_clip_norm)
            self.optimizer.step(self.model.parameters())

            batch_size = targets.shape[0]
            total_loss += total_batch_loss * batch_size
            total_correct += int(np.sum(np.argmax(logits, axis=1) == targets))
            total_samples += batch_size

        return {
            "loss": total_loss / max(total_samples, 1),
            "accuracy": total_correct / max(total_samples, 1),
        }

    def _collect_misclassified_examples(
        self,
        paths: list[str],
        targets: np.ndarray,
        logits: np.ndarray,
        max_examples: int = 16,
    ) -> list[dict[str, object]]:
        predictions = np.argmax(logits, axis=1)
        probabilities = softmax(logits)
        examples: list[dict[str, object]] = []
        sorted_indices = np.argsort(-np.max(probabilities, axis=1))

        for index in sorted_indices:
            if predictions[index] == targets[index]:
                continue
            path = paths[int(index)]
            image = self.data_module._load_image(path)
            examples.append(
                {
                    "image": image,
                    "true_label": int(targets[index]),
                    "pred_label": int(predictions[index]),
                    "confidence": float(probabilities[index, predictions[index]]),
                    "path": path,
                }
            )
            if len(examples) >= max_examples:
                break
        return examples

    def _serialize_metrics(self, metrics: dict[str, Any]) -> dict[str, Any]:
        serialized = dict(metrics)
        if "confusion_matrix" in serialized:
            serialized["confusion_matrix"] = np.asarray(serialized["confusion_matrix"]).tolist()
        if "misclassified_examples" in serialized:
            serialized["misclassified_examples"] = [
                {
                    "path": example["path"],
                    "true_label": example["true_label"],
                    "pred_label": example["pred_label"],
                    "confidence": example["confidence"],
                }
                for example in serialized["misclassified_examples"]
            ]
        return serialized

    def _build_checkpoint_metadata(self, best_epoch: int, best_val_accuracy: float) -> dict[str, Any]:
        return {
            "model_config": self.model.get_config(),
            "data_config": {
                "data_dir": str(self.data_module.data_dir),
                "train_ratio": self.data_module.train_ratio,
                "val_ratio": self.data_module.val_ratio,
                "test_ratio": self.data_module.test_ratio,
                "seed": self.data_module.seed,
                "image_size": list(self.data_module.image_size),
                "subset_fraction": self.data_module.subset_fraction,
                "train_augment": self.data_module.train_augment,
                "normalization_stats": {
                    "mean": self.data_module.channel_mean.tolist(),
                    "std": self.data_module.channel_std.tolist(),
                },
            },
            "trainer_config": {
                "epochs": self.config.epochs,
                "batch_size": self.config.batch_size,
                "grad_clip_norm": self.config.grad_clip_norm,
                "early_stopping_patience": self.config.early_stopping_patience,
            },
            "class_names": self.data_module.class_names,
            "best_epoch": best_epoch,
            "best_val_accuracy": best_val_accuracy,
            "history": self.history,
        }

    def _save_training_logs(self, summary: dict[str, Any]) -> None:
        save_json(self.log_dir / "history.json", self.history)

        with (self.log_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "lr"])
            for row in zip(
                self.history["epoch"],
                self.history["train_loss"],
                self.history["val_loss"],
                self.history["train_accuracy"],
                self.history["val_accuracy"],
                self.history["lr"],
            ):
                writer.writerow(row)

        save_json(self.log_dir / "training_summary.json", summary)
