from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .activations import build_activation
from .layers import Dropout, Layer, Linear, Parameter


class MLP:
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        num_classes: int,
        activation: str = "relu",
        dropout: float = 0.0,
        seed: int = 42,
    ) -> None:
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one hidden layer.")

        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.num_classes = num_classes
        self.activation_name = activation
        self.dropout = dropout
        self.seed = seed

        dims = [input_dim] + self.hidden_dims + [num_classes]
        rng = np.random.default_rng(seed)
        init = "he" if activation in {"relu", "leaky_relu"} else "xavier"
        self.layers: list[Layer] = []

        for index in range(len(dims) - 1):
            self.layers.append(
                Linear(
                    in_features=dims[index],
                    out_features=dims[index + 1],
                    rng=rng,
                    name=f"linear_{index}",
                    init=init,
                )
            )
            if index < len(dims) - 2:
                self.layers.append(build_activation(activation))
                if dropout > 0.0:
                    self.layers.append(Dropout(dropout, seed=seed + index + 1))

    def forward(self, x: np.ndarray) -> np.ndarray:
        output = x
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad = grad_output
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def train(self) -> None:
        for layer in self.layers:
            layer.train()

    def eval(self) -> None:
        for layer in self.layers:
            layer.eval()

    def parameters(self) -> list[Parameter]:
        parameters: list[Parameter] = []
        for layer in self.layers:
            parameters.extend(layer.parameters())
        return parameters

    def state_dict(self) -> dict[str, np.ndarray]:
        return {parameter.name: parameter.value.copy() for parameter in self.parameters()}

    def load_state_dict(self, state_dict: dict[str, np.ndarray]) -> None:
        parameter_map = {parameter.name: parameter for parameter in self.parameters()}
        for name, array in state_dict.items():
            if name in parameter_map:
                parameter_map[name].value[...] = array.astype(np.float32)

    def l2_penalty(self) -> float:
        total = 0.0
        for parameter in self.parameters():
            if parameter.apply_weight_decay:
                total += float(np.sum(parameter.value * parameter.value))
        return total

    def first_layer_weights(self) -> np.ndarray:
        for layer in self.layers:
            if isinstance(layer, Linear):
                return layer.weights
        raise RuntimeError("No Linear layer found in model.")

    def get_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "num_classes": self.num_classes,
            "activation": self.activation_name,
            "dropout": self.dropout,
            "seed": self.seed,
        }

    def save_checkpoint(self, path: str | Path, metadata: dict[str, Any]) -> None:
        payload = self.state_dict()
        payload["metadata_json"] = np.array(json.dumps(metadata))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **payload)

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        checkpoint = np.load(Path(path), allow_pickle=False)
        metadata = json.loads(str(checkpoint["metadata_json"]))
        state_dict = {name: checkpoint[name] for name in checkpoint.files if name != "metadata_json"}
        self.load_state_dict(state_dict)
        return metadata

    @staticmethod
    def peek_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
        checkpoint = np.load(Path(path), allow_pickle=False)
        return json.loads(str(checkpoint["metadata_json"]))
