from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from .utils import ensure_dir, load_json, save_json


DEFAULT_CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]


@dataclass
class SplitData:
    name: str
    paths: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return int(self.labels.shape[0])


class LRUImageCache:
    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._data: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, key: str) -> np.ndarray | None:
        if self.max_size <= 0 or key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: str, value: np.ndarray) -> None:
        if self.max_size <= 0:
            return
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.max_size:
            self._data.popitem(last=False)


class EuroSATDataModule:
    def __init__(
        self,
        data_dir: str | Path,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
        image_size: tuple[int, int] = (64, 64),
        train_augment: bool = False,
        subset_fraction: float = 1.0,
        cache_dir: str | Path | None = None,
        cache_images: bool = False,
        cache_size: int = 2048,
        normalization_stats: dict[str, list[float]] | None = None,
    ) -> None:
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

        self.data_dir = Path(data_dir)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self.image_size = image_size
        self.train_augment = train_augment
        self.subset_fraction = subset_fraction
        self.cache_dir = ensure_dir(cache_dir or self.data_dir.parent / "outputs" / "cache")
        self.cache = LRUImageCache(cache_size if cache_images else 0)
        self.class_names: list[str] = []
        self.class_to_idx: dict[str, int] = {}
        self.splits: dict[str, SplitData] = {}
        self.input_dim = image_size[0] * image_size[1] * 3
        self.channel_mean = np.array(
            normalization_stats["mean"] if normalization_stats else [0.0, 0.0, 0.0], dtype=np.float32
        )
        self.channel_std = np.array(
            normalization_stats["std"] if normalization_stats else [1.0, 1.0, 1.0], dtype=np.float32
        )
        self._prepared = False

    def prepare(self) -> None:
        if self._prepared:
            return

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        class_dirs = sorted(path for path in self.data_dir.iterdir() if path.is_dir())
        self.class_names = [path.name for path in class_dirs]
        self.class_to_idx = {name: index for index, name in enumerate(self.class_names)}

        rng = np.random.default_rng(self.seed)
        split_paths: dict[str, list[str]] = {"train": [], "val": [], "test": []}
        split_labels: dict[str, list[int]] = {"train": [], "val": [], "test": []}

        for class_name in self.class_names:
            paths = sorted(str(path) for path in (self.data_dir / class_name).glob("*.jpg"))
            if not paths:
                continue
            indices = rng.permutation(len(paths))
            n_total = len(paths)
            n_train = int(n_total * self.train_ratio)
            n_val = int(n_total * self.val_ratio)
            n_test = n_total - n_train - n_val

            train_indices = indices[:n_train]
            val_indices = indices[n_train : n_train + n_val]
            test_indices = indices[n_train + n_val : n_train + n_val + n_test]
            label = self.class_to_idx[class_name]

            for split_name, split_indices in (
                ("train", train_indices),
                ("val", val_indices),
                ("test", test_indices),
            ):
                for sample_index in split_indices:
                    split_paths[split_name].append(paths[int(sample_index)])
                    split_labels[split_name].append(label)

        for split_name in ("train", "val", "test"):
            paths = np.array(split_paths[split_name], dtype=object)
            labels = np.array(split_labels[split_name], dtype=np.int64)
            paths, labels = self._stratified_subset(paths, labels, split_name)
            self.splits[split_name] = SplitData(name=split_name, paths=paths, labels=labels)

        if np.allclose(self.channel_mean, 0.0) and np.allclose(self.channel_std, 1.0):
            self.channel_mean, self.channel_std = self._load_or_compute_stats()

        self._prepared = True

    def describe(self) -> dict[str, object]:
        self.prepare()
        return {
            "class_names": self.class_names,
            "split_sizes": {name: len(split) for name, split in self.splits.items()},
            "channel_mean": self.channel_mean.tolist(),
            "channel_std": self.channel_std.tolist(),
            "input_dim": self.input_dim,
        }

    def iterate_batches(
        self,
        split: str,
        batch_size: int,
        epoch: int = 0,
        shuffle: bool | None = None,
        augment: bool | None = None,
        include_paths: bool = False,
    ) -> Iterator[tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]]:
        self.prepare()
        split_data = self.splits[split]
        indices = np.arange(len(split_data))
        split_offset = {"train": 0, "val": 10_000, "test": 20_000}[split]
        rng = np.random.default_rng(self.seed + split_offset + epoch)

        if shuffle is None:
            shuffle = split == "train"
        if augment is None:
            augment = split == "train" and self.train_augment

        if shuffle:
            rng.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            batch_paths = split_data.paths[batch_indices]
            batch_labels = split_data.labels[batch_indices]

            batch_images = [
                self._vectorize_image(self._load_image(path), augment=bool(augment), rng=rng) for path in batch_paths
            ]
            features = np.stack(batch_images, axis=0).astype(np.float32)

            if include_paths:
                yield features, batch_labels, batch_paths
            else:
                yield features, batch_labels

    def class_distribution(self, split: str) -> dict[str, int]:
        self.prepare()
        labels = self.splits[split].labels
        counts = np.bincount(labels, minlength=len(self.class_names))
        return {self.class_names[index]: int(count) for index, count in enumerate(counts)}

    def _stratified_subset(
        self,
        paths: np.ndarray,
        labels: np.ndarray,
        split_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.subset_fraction >= 1.0:
            return paths, labels

        rng = np.random.default_rng(self.seed + {"train": 1, "val": 2, "test": 3}[split_name])
        kept_indices: list[int] = []
        for class_index in range(len(self.class_names)):
            class_indices = np.where(labels == class_index)[0]
            if class_indices.size == 0:
                continue
            target_count = max(1, int(round(class_indices.size * self.subset_fraction)))
            sampled = rng.choice(class_indices, size=min(target_count, class_indices.size), replace=False)
            kept_indices.extend(sampled.tolist())

        kept = np.array(sorted(kept_indices), dtype=np.int64)
        return paths[kept], labels[kept]

    def _stats_cache_path(self) -> Path:
        subset_tag = f"{self.subset_fraction:.4f}".replace(".", "p")
        return self.cache_dir / f"stats_seed{self.seed}_{subset_tag}.json"

    def _load_or_compute_stats(self) -> tuple[np.ndarray, np.ndarray]:
        cache_path = self._stats_cache_path()
        if cache_path.exists():
            stats = load_json(cache_path)
            return np.array(stats["mean"], dtype=np.float32), np.array(stats["std"], dtype=np.float32)

        split = self.splits["train"]
        pixel_sum = np.zeros((3,), dtype=np.float64)
        pixel_sum_sq = np.zeros((3,), dtype=np.float64)
        total_pixels = 0

        for path in split.paths:
            image = self._load_image(path).astype(np.float32) / 255.0
            flat = image.reshape(-1, 3)
            pixel_sum += flat.sum(axis=0)
            pixel_sum_sq += np.square(flat).sum(axis=0)
            total_pixels += flat.shape[0]

        mean = pixel_sum / total_pixels
        variance = np.maximum(pixel_sum_sq / total_pixels - np.square(mean), 1e-8)
        std = np.sqrt(variance)
        save_json(cache_path, {"mean": mean, "std": std})
        return mean.astype(np.float32), std.astype(np.float32)

    def _load_image(self, path: str) -> np.ndarray:
        cached = self.cache.get(path)
        if cached is not None:
            return cached.copy()

        with Image.open(path) as image:
            rgb_image = image.convert("RGB")
            if rgb_image.size != self.image_size:
                rgb_image = rgb_image.resize(self.image_size)
            array = np.asarray(rgb_image, dtype=np.uint8)

        self.cache.put(path, array)
        return array.copy()

    def _vectorize_image(
        self,
        image: np.ndarray,
        augment: bool,
        rng: np.random.Generator,
    ) -> np.ndarray:
        transformed = image
        if augment:
            transformed = self._augment_image(transformed, rng)
        transformed = transformed.astype(np.float32) / 255.0
        transformed = (transformed - self.channel_mean) / self.channel_std
        return transformed.reshape(-1)

    def _augment_image(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        transformed = image
        if rng.random() < 0.5:
            transformed = np.flip(transformed, axis=1)
        if rng.random() < 0.5:
            transformed = np.flip(transformed, axis=0)
        rotations = int(rng.integers(0, 4))
        if rotations:
            transformed = np.rot90(transformed, k=rotations)
        return np.ascontiguousarray(transformed)

