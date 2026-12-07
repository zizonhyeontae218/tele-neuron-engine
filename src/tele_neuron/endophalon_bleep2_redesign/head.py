"""A stateless bilinear interpreter of current observation and its increment."""

import numpy as np

from tele_neuron.endophalon_bleem.readout import probabilities

SHAPES = {
    "delta": (32, 64), "delta_bias": (64,), "current": (32, 64),
    "fusion": (192, 64), "fusion_bias": (64,), "output": (64, 1),
    "skip": (64, 1), "bias": (1,),
}


def _scaled(features, center, scale):
    return np.asarray((features - center) / scale, dtype=np.float64)


class BilinearHead:
    def __init__(self, mean_delta, scale_delta, mean_current, scale_current, parameters):
        self.mean_delta, self.scale_delta, self.mean_current, self.scale_current = (
            np.asarray(value, dtype=np.float64) for value in (mean_delta, scale_delta, mean_current, scale_current)
        )
        columns = (self.mean_delta, self.scale_delta, self.mean_current, self.scale_current)
        if any(column.shape != (32,) or not np.isfinite(column).all() for column in columns):
            raise ValueError("Expected finite 32-zone normalization")
        if np.any(self.scale_delta <= 0) or np.any(self.scale_current <= 0):
            raise ValueError("Observation scales must be positive")
        self.parameters = {name: np.asarray(value, dtype=np.float64) for name, value in parameters.items()}
        if self.parameters.keys() != SHAPES.keys() or any(
            value.shape != SHAPES[name] or not np.isfinite(value).all() for name, value in self.parameters.items()
        ):
            raise ValueError("Invalid bilinear checkpoint")

    def layers(self, delta, current):
        p = self.parameters
        relative = np.tanh(delta @ p["delta"] + p["delta_bias"])
        absolute = np.tanh(current @ p["current"])
        joint = np.concatenate((relative, absolute, relative * absolute), axis=1)
        hidden = np.maximum(0., joint @ p["fusion"] + p["fusion_bias"])
        logits = hidden @ p["output"] + relative @ p["skip"] + p["bias"]
        return relative, absolute, joint, hidden, probabilities(logits)

    def inputs(self, delta, current):
        relative = _scaled(delta, self.mean_delta, self.scale_delta)
        absolute = np.zeros_like(relative) if current is None else _scaled(current, self.mean_current, self.scale_current)
        if relative.ndim != 2 or relative.shape[1] != 32 or absolute.shape != relative.shape:
            raise ValueError("Expected paired 32-zone observations")
        return relative, absolute

    def scores(self, delta, current):
        return self.layers(*self.inputs(delta, current))[-1]

    def to_payload(self):
        return {"stats": [value.tolist() for value in (self.mean_delta, self.scale_delta, self.mean_current, self.scale_current)],
                "parameters": {name: value.tolist() for name, value in self.parameters.items()}}

    @classmethod
    def from_payload(cls, payload):
        return cls(*payload["stats"], payload["parameters"])


def _initialize(delta, current, rng):
    current = np.zeros_like(delta) if current is None else current
    stats = []
    for column in (delta, current):
        scale = column.std(axis=0)
        stats.extend((column.mean(axis=0), np.where(scale > 1e-12, scale, 1.0)))
    p = {name: (np.zeros(shape) if len(shape) == 1 else
                rng.standard_normal(shape) / np.sqrt(shape[0])) for name, shape in SHAPES.items()}
    return BilinearHead(*stats, p)


def gradients(head, delta, current, targets, weights):
    p = head.parameters
    relative, absolute, joint, hidden, predicted = head.layers(delta, current)
    error = (predicted - targets) * weights / len(delta)
    fused_error = (error @ p["output"].T) * (hidden > 0)
    grad_r, grad_a, grad_cross = np.split(fused_error @ p["fusion"].T, 3, axis=1)
    grad_r = (grad_r + grad_cross * absolute + error @ p["skip"].T) * (1 - relative**2)
    grad_a = (grad_a + grad_cross * relative) * (1 - absolute**2)
    return {"delta": delta.T @ grad_r, "delta_bias": grad_r.sum(axis=0), "current": current.T @ grad_a,
            "fusion": joint.T @ fused_error, "fusion_bias": fused_error.sum(axis=0),
            "output": hidden.T @ error, "skip": relative.T @ error, "bias": error.sum(axis=0)}


def fit_epochs(delta, current, targets, weights, interventions, settings, seed):
    rng = np.random.default_rng(seed)
    head = _initialize(delta, current, rng)
    delta, current = head.inputs(delta, current)
    moment = {name: np.zeros_like(value) for name, value in head.parameters.items()}
    variance = {name: np.zeros_like(value) for name, value in head.parameters.items()}
    step = 0
    for epoch in range(1, settings["epochs"] + 1):
        if epoch <= 20:
            epoch_weight = .55 + .45 * weights
        elif epoch <= 75:
            epoch_weight = weights
        else:
            epoch_weight = weights * (1 + .40 * interventions)
        epoch_weight = (epoch_weight / epoch_weight.mean())[:, None]
        shuffled = rng.permutation(len(delta))
        for start in range(0, len(delta), settings["batch_size"]):
            ids = shuffled[start:start + settings["batch_size"]]
            absolute = current[ids]
            if settings["current_drop"]:
                absolute[rng.random(len(ids)) < settings["current_drop"]] = 0.
            derivatives = gradients(head, delta[ids], absolute, targets[ids], epoch_weight[ids])
            step += 1
            correction = np.sqrt(1 - .999**step)
            rate = settings["learning_rate"] * correction / (1 - .9**step)
            for name, value in head.parameters.items():
                grad = derivatives[name]
                if value.ndim == 2:
                    grad += settings["l2"] * value
                moment[name] *= .9
                moment[name] += .1 * grad
                variance[name] *= .999
                variance[name] += .001 * grad**2
                value -= rate * moment[name] / (np.sqrt(variance[name]) + 1e-8 * correction)
        if any(not np.isfinite(value).all() for value in head.parameters.values()):
            raise FloatingPointError("Non-finite redesigned readout")
        yield epoch, head
