from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .dataset import EuroSATDataModule
from .model import MLP
from .optim import SGD, SchedulerConfig, build_scheduler
from .trainer import Trainer, TrainerConfig
from .utils import ensure_dir, save_json, set_random_seed, timestamp


def parse_hidden_dims(value: str | list[int]) -> list[int]:
    if isinstance(value, list):
        return [int(item) for item in value]
    tokens = [token.strip() for token in str(value).split(",") if token.strip()]
    if not tokens:
        raise ValueError("hidden_dims must not be empty")
    return [int(token) for token in tokens]


@dataclass
class ExperimentPaths:
    root: Path
    checkpoints: Path
    figures: Path
    logs: Path


def coerce_config(config: Any) -> SimpleNamespace:
    if isinstance(config, SimpleNamespace):
        return config
    if isinstance(config, dict):
        return SimpleNamespace(**config)
    return SimpleNamespace(**vars(config))


def make_experiment_paths(project_root: str | Path, run_name: str | None = None) -> ExperimentPaths:
    project_root = Path(project_root)
    experiments_root = ensure_dir(project_root / "outputs" / "experiments")
    resolved_run_name = run_name or f"run-{timestamp()}"
    root = ensure_dir(experiments_root / resolved_run_name)
    return ExperimentPaths(
        root=root,
        checkpoints=ensure_dir(root / "checkpoints"),
        figures=ensure_dir(root / "figures"),
        logs=ensure_dir(root / "logs"),
    )


def train_from_config(config: Any) -> dict[str, Any]:
    cfg = coerce_config(config)
    set_random_seed(cfg.seed)
    hidden_dims = parse_hidden_dims(cfg.hidden_dims)
    paths = make_experiment_paths(cfg.project_root, cfg.run_name)

    data_module = EuroSATDataModule(
        data_dir=cfg.data_dir,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
        image_size=(cfg.image_size, cfg.image_size),
        train_augment=cfg.train_augment,
        subset_fraction=cfg.subset_fraction,
        cache_dir=Path(cfg.project_root) / "outputs" / "cache",
        cache_images=cfg.cache_images,
        cache_size=cfg.cache_size,
    )

    model = MLP(
        input_dim=data_module.input_dim,
        hidden_dims=hidden_dims,
        num_classes=cfg.num_classes,
        activation=cfg.activation,
        dropout=cfg.dropout,
        seed=cfg.seed,
    )

    optimizer = SGD(
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        momentum=cfg.momentum,
        nesterov=cfg.nesterov,
    )
    scheduler = build_scheduler(
        optimizer,
        SchedulerConfig(
            name=cfg.scheduler,
            step_size=cfg.step_size,
            gamma=cfg.gamma,
            min_lr=cfg.min_lr,
            max_epochs=cfg.epochs,
        ),
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        data_module=data_module,
        output_dir=paths.root,
        config=TrainerConfig(
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            grad_clip_norm=cfg.grad_clip_norm,
            early_stopping_patience=cfg.early_stopping_patience,
            min_delta=cfg.min_delta,
            run_name=paths.root.name,
            save_analysis=cfg.save_analysis,
        ),
    )

    summary = trainer.fit(evaluate_test=cfg.evaluate_test)
    summary["experiment_dir"] = str(paths.root)
    summary["checkpoint_path"] = str(paths.checkpoints / "best_model.npz")
    save_json(paths.logs / "config.json", vars(cfg))
    return summary


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    project_root: str | Path,
    output_dir: str | Path | None = None,
    batch_size: int = 128,
    split: str = "test",
    cache_images: bool = False,
    cache_size: int = 2048,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    metadata = MLP.peek_checkpoint_metadata(checkpoint_path)
    model_config = metadata["model_config"]
    data_config = metadata["data_config"]

    model = MLP(**model_config)
    model.load_checkpoint(checkpoint_path)

    data_module = EuroSATDataModule(
        data_dir=data_config["data_dir"],
        train_ratio=data_config["train_ratio"],
        val_ratio=data_config["val_ratio"],
        test_ratio=data_config["test_ratio"],
        seed=data_config["seed"],
        image_size=tuple(data_config["image_size"]),
        train_augment=False,
        subset_fraction=data_config["subset_fraction"],
        cache_dir=Path(project_root) / "outputs" / "cache",
        cache_images=cache_images,
        cache_size=cache_size,
        normalization_stats=data_config["normalization_stats"],
    )

    optimizer = SGD(lr=0.0, weight_decay=0.0)
    scheduler = build_scheduler(optimizer, SchedulerConfig(name="constant"))
    target_dir = Path(output_dir) if output_dir else checkpoint_path.parent.parent / "evaluation"

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        data_module=data_module,
        output_dir=target_dir,
        config=TrainerConfig(
            epochs=1,
            batch_size=batch_size,
            grad_clip_norm=0.0,
            early_stopping_patience=1,
            min_delta=0.0,
            run_name=Path(target_dir).name,
            save_analysis=True,
        ),
    )
    metrics = trainer.evaluate_split(split, collect_examples=True)
    trainer.figure_dir.mkdir(parents=True, exist_ok=True)
    from .visualize import plot_confusion_matrix, plot_first_layer_weights, plot_misclassified_examples

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        data_module.class_names,
        trainer.figure_dir / f"{split}_confusion_matrix.png",
        normalize=True,
    )
    plot_first_layer_weights(model.first_layer_weights(), trainer.figure_dir / f"{split}_first_layer_weights.png")
    plot_misclassified_examples(
        metrics["misclassified_examples"],
        data_module.class_names,
        trainer.figure_dir / f"{split}_misclassified_examples.png",
    )
    serialized_metrics = trainer._serialize_metrics(metrics)
    save_json(Path(target_dir) / "logs" / f"{split}_metrics.json", serialized_metrics)
    return serialized_metrics
