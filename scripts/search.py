#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import make_experiment_paths, train_from_config
from src.utils import ensure_dir, save_json, timestamp


def parse_list(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grid or random search for EuroSAT MLP hyperparameters.")
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "EuroSAT_RGB"))
    parser.add_argument("--search-name", type=str, default=None)
    parser.add_argument("--mode", type=str, default="grid", choices=["grid", "random"])
    parser.add_argument("--max-runs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--subset-fraction", type=float, default=1.0)
    parser.add_argument("--train-augment", action="store_true")
    parser.add_argument("--cache-images", action="store_true")
    parser.add_argument("--cache-size", type=int, default=2048)
    parser.add_argument("--activation-options", type=str, default="relu,tanh")
    parser.add_argument("--hidden-dims-options", type=str, default="256,64;512,128;512,256")
    parser.add_argument("--lr-options", type=str, default="0.03,0.01,0.003")
    parser.add_argument("--weight-decay-options", type=str, default="0.0,0.0001,0.001")
    parser.add_argument("--dropout-options", type=str, default="0.0,0.1,0.2")
    parser.add_argument("--scheduler", type=str, default="step", choices=["constant", "step", "cosine"])
    parser.add_argument("--step-size", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--nesterov", action="store_true")
    parser.add_argument("--grad-clip-norm", type=float, default=5.0)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--save-analysis", action="store_true")
    return parser


def build_candidates(args: argparse.Namespace) -> list[dict[str, object]]:
    activations = parse_list(args.activation_options, str)
    hidden_dims_options = [
        [int(token.strip()) for token in item.split(",") if token.strip()]
        for item in args.hidden_dims_options.split(";")
        if item.strip()
    ]
    lrs = parse_list(args.lr_options, float)
    weight_decays = parse_list(args.weight_decay_options, float)
    dropouts = parse_list(args.dropout_options, float)

    candidates = []
    for activation, hidden_dims, lr, weight_decay, dropout in itertools.product(
        activations,
        hidden_dims_options,
        lrs,
        weight_decays,
        dropouts,
    ):
        candidates.append(
            {
                "activation": activation,
                "hidden_dims": hidden_dims,
                "lr": lr,
                "weight_decay": weight_decay,
                "dropout": dropout,
            }
        )
    return candidates


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    random.seed(args.seed)

    candidates = build_candidates(args)
    if args.mode == "random":
        random.shuffle(candidates)
    else:
        candidates = sorted(
            candidates,
            key=lambda item: (
                item["activation"],
                tuple(item["hidden_dims"]),
                item["lr"],
                item["weight_decay"],
                item["dropout"],
            ),
        )

    selected = candidates[: min(args.max_runs, len(candidates))]
    search_name = args.search_name or f"search-{timestamp()}"
    search_root = ensure_dir(Path(args.project_root) / "outputs" / "searches" / search_name)
    results_csv = search_root / "results.csv"
    results_json = search_root / "results.json"
    save_json(search_root / "search_space.json", {"num_candidates": len(candidates), "selected": selected})

    rows = []
    for index, candidate in enumerate(selected, start=1):
        run_name = f"{search_name}-run{index:02d}"
        config = argparse.Namespace(
            project_root=args.project_root,
            data_dir=args.data_dir,
            run_name=run_name,
            seed=args.seed + index,
            image_size=args.image_size,
            num_classes=args.num_classes,
            hidden_dims=",".join(str(v) for v in candidate["hidden_dims"]),
            activation=candidate["activation"],
            dropout=candidate["dropout"],
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=candidate["lr"],
            weight_decay=candidate["weight_decay"],
            momentum=args.momentum,
            nesterov=args.nesterov,
            scheduler=args.scheduler,
            step_size=args.step_size,
            gamma=args.gamma,
            min_lr=args.min_lr,
            grad_clip_norm=args.grad_clip_norm,
            early_stopping_patience=args.early_stopping_patience,
            min_delta=args.min_delta,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            subset_fraction=args.subset_fraction,
            train_augment=args.train_augment,
            cache_images=args.cache_images,
            cache_size=args.cache_size,
            evaluate_test=args.evaluate_test,
            save_analysis=args.save_analysis,
        )
        summary = train_from_config(config)
        test_metrics = summary.get("test_metrics", {})
        row = {
            "run_name": run_name,
            "activation": candidate["activation"],
            "hidden_dims": json.dumps(candidate["hidden_dims"]),
            "lr": candidate["lr"],
            "weight_decay": candidate["weight_decay"],
            "dropout": candidate["dropout"],
            "best_epoch": summary["best_epoch"],
            "best_val_accuracy": summary["best_val_accuracy"],
            "test_accuracy": test_metrics.get("accuracy"),
            "experiment_dir": summary["experiment_dir"],
            "checkpoint_path": summary["checkpoint_path"],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    rows = sorted(rows, key=lambda item: item["best_val_accuracy"], reverse=True)

    with results_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    save_json(results_json, {"search_name": search_name, "results": rows})
    print(f"Saved search results to {results_csv}")


if __name__ == "__main__":
    main()

