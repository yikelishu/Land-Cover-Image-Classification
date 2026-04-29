#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import evaluate_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a saved EuroSAT MLP checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--cache-images", action="store_true")
    parser.add_argument("--cache-size", type=int, default=2048)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    metrics = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        project_root=args.project_root,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        split=args.split,
        cache_images=args.cache_images,
        cache_size=args.cache_size,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

