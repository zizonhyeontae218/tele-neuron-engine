"""A small, serializable NumPy MLP for 16-zone reservoir observations."""

from dataclasses import dataclass

import numpy as np


def probabilities(logits):
    return np.exp(-np.logaddexp(0.0, -logits))


@dataclass
class MLPReadout:
    mean: np.ndarray
    scale: np.ndarray
    weights: list[np.ndarray]
    biases: list[np.ndarray]

    def __post_init__(self):
        if self.mean.shape != (16,) or self.scale.shape != (16,) or np.any(self.scale <= 0):
            raise ValueError("Invalid feature normalization")
        if len(self.weights) != 3 or len(self.biases) != 3:
            raise ValueError("Expected two hidden layers and one output layer")
        width = 16
        for weight, bias in zip(self.weights, self.biases):
            if weight.ndim != 2 or weight.shape[0] != width or not weight.shape[1]:
                raise ValueError("Invalid MLP weight shape")
            width = weight.shape[1]
            if bias.shape != (width,):
                raise ValueError("Invalid MLP bias shape")
        if width != 1:
            raise ValueError("Expected one output logit")
        if not all(np.isfinite(value).all()
                   for value in (self.mean, self.scale, *self.weights, *self.biases)):
            raise ValueError("Non-finite MLP parameters")

    def layers(self, normalized):
        activations = [normalized]
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            activations.append(np.maximum(0, activations[-1] @ weight + bias))
        return activations

    def scores(self, features):
        activations = self.layers((features - self.mean) / self.scale)
        return probabilities(activations[-1] @ self.weights[-1] + self.biases[-1])

    def to_payload(self):
        return {
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": [value.tolist() for value in self.weights],
            "biases": [value.tolist() for value in self.biases],
        }

    @classmethod
    def from_payload(cls, payload):
        return cls(
            np.asarray(payload["mean"], dtype=np.float64),
            np.asarray(payload["scale"], dtype=np.float64),
            [np.asarray(value, dtype=np.float64) for value in payload["weights"]],
            [np.asarray(value, dtype=np.float64) for value in payload["biases"]],
        )
