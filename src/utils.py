from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np


class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, cls=NumpyJSONEncoder)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.gmtime())


def format_seconds(seconds: float) -> str:
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{sec:02d}s"
    if minutes:
        return f"{minutes:d}m{sec:02d}s"
    return f"{sec:d}s"


def clip_grad_norm(parameters: list[Any], max_norm: float) -> float:
    if max_norm <= 0:
        return 0.0

    total_norm_sq = 0.0
    for parameter in parameters:
        grad = parameter.grad
        total_norm_sq += float(np.sum(grad * grad))

    total_norm = float(np.sqrt(total_norm_sq))
    if total_norm <= max_norm or total_norm == 0.0:
        return total_norm

    scale = max_norm / (total_norm + 1e-12)
    for parameter in parameters:
        parameter.grad *= scale
    return total_norm

