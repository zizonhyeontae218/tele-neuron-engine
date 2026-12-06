"""A relative-first readout for 32 observed physical zones."""

from dataclasses import dataclass

import numpy as np

from tele_neuron.endophalon_bleem.readout import probabilities


ZONES = 32
SCHEMA = "endophalon-bleep2-head/v1"
CONTEXT_GAIN = 0.5


def _parameter_shapes(branch, fusion):
    return {
        "relative": (ZONES, branch),
        "relative_bias": (branch,),
        "context": (ZONES, branch),
        "context_gate": (branch, branch),
        "relative_fusion": (branch, fusion),
        "context_fusion": (branch, fusion),
        "fusion_bias": (fusion,),
        "relative_output": (branch, 1),
        "fusion_output": (fusion, 1),
        "output_bias": (1,),
    }


def _observations(values, name):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != ZONES:
        raise ValueError(f"{name} must have shape (N, {ZONES})")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite observations")
    return matrix


def _context_matrix(current, delta):
    if current is None:
        return None
    current = _observations(current, "Current input")
    if current.shape != delta.shape:
        raise ValueError("Current and relative inputs must have the same shape")
    return current


@dataclass
class _Activations:
    relative: np.ndarray
    context: np.ndarray
    gate: np.ndarray
    modulated: np.ndarray
    fused: np.ndarray
    logits: np.ndarray


@dataclass
class Bleep2Head:
    """Encode the difference, modulate it with the current frame, and fuse both.

    The relative branch has a direct path to the output logit. The context
    supplies a bounded gain and a residual in the fusion layer. Normalizing
    absent context to zero disables both context paths exactly.
    """

    delta_mean: np.ndarray
    delta_scale: np.ndarray
    current_mean: np.ndarray
    current_scale: np.ndarray
    parameters: dict[str, np.ndarray]

    def __post_init__(self):
        statistics = (self.delta_mean, self.delta_scale, self.current_mean, self.current_scale)
        if any(value.shape != (ZONES,) or not np.isfinite(value).all() for value in statistics):
            raise ValueError("Invalid Bleep2 observation normalization")
        if np.any(self.delta_scale <= 0) or np.any(self.current_scale <= 0):
            raise ValueError("Bleep2 observation scales must be positive")
        relative = self.parameters.get("relative")
        fusion = self.parameters.get("relative_fusion")
        if relative is None or fusion is None or relative.ndim != 2 or fusion.ndim != 2:
            raise ValueError("Invalid Bleep2 readout matrices")
        branch_width, fusion_width = relative.shape[1], fusion.shape[1]
        shapes = _parameter_shapes(branch_width, fusion_width)
        if min(branch_width, fusion_width) < 1 or self.parameters.keys() != shapes.keys():
            raise ValueError("Invalid Bleep2 parameter set")
        for name, shape in shapes.items():
            parameter = self.parameters[name]
            if parameter.shape != shape or not np.isfinite(parameter).all():
                raise ValueError(f"Invalid Bleep2 parameter: {name}")

    def _forward(self, delta, current):
        p = self.parameters
        relative = np.maximum(0.0, delta @ p["relative"] + p["relative_bias"])
        context = np.maximum(0.0, current @ p["context"])
        gate = np.tanh(context @ p["context_gate"])
        modulated = relative * (1.0 + CONTEXT_GAIN * gate)
        fused = np.maximum(
            0.0, modulated @ p["relative_fusion"] + context @ p["context_fusion"] + p["fusion_bias"]
        )
        logits = modulated @ p["relative_output"] + fused @ p["fusion_output"] + p["output_bias"]
        return _Activations(relative, context, gate, modulated, fused, logits)

    def logits(self, delta, current=None):
        delta = _observations(delta, "Relative input")
        current = _context_matrix(current, delta)
        normalized_delta = (delta - self.delta_mean) / self.delta_scale
        normalized_current = (np.zeros_like(delta) if current is None
                              else (current - self.current_mean) / self.current_scale)
        logits = self._forward(normalized_delta, normalized_current).logits
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite Bleep2 readout output")
        return logits

    def scores(self, delta, current=None):
        return probabilities(self.logits(delta, current))

    @property
    def parameter_count(self):
        return sum(value.size for value in self.parameters.values())

    def to_payload(self):
        return {
            "schema": SCHEMA,
            "delta_mean": self.delta_mean.tolist(),
            "delta_scale": self.delta_scale.tolist(),
            "current_mean": self.current_mean.tolist(),
            "current_scale": self.current_scale.tolist(),
            "parameters": {name: value.tolist() for name, value in self.parameters.items()},
        }

    @classmethod
    def from_payload(cls, payload):
        if payload.get("schema") != SCHEMA:
            raise ValueError("Unsupported Bleep2 readout schema")
        return cls(
            np.asarray(payload["delta_mean"], dtype=np.float64),
            np.asarray(payload["delta_scale"], dtype=np.float64),
            np.asarray(payload["current_mean"], dtype=np.float64),
            np.asarray(payload["current_scale"], dtype=np.float64),
            {name: np.asarray(value, dtype=np.float64) for name, value in payload["parameters"].items()},
        )


def _normalization(values):
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    return mean, np.where(scale > 1e-12, scale, 1.0)


def _initialize(delta, current, widths, rng):
    delta_mean, delta_scale = _normalization(delta)
    if current is None:
        current_mean, current_scale = np.zeros(ZONES), np.ones(ZONES)
    else:
        current_mean, current_scale = _normalization(current)
    parameters = {}
    for name, shape in _parameter_shapes(*widths).items():
        if len(shape) == 1:
            parameters[name] = np.zeros(shape)
        else:
            parameters[name] = rng.standard_normal(shape) * np.sqrt(1.0 / shape[0])
    # Start without an appreciable context gate or a dominant relative skip.
    parameters["context_gate"] *= 0.25
    parameters["relative_output"] *= 0.5
    return Bleep2Head(delta_mean, delta_scale, current_mean, current_scale, parameters)


def _gradients(head, delta, current, targets, weights):
    p = head.parameters
    a = head._forward(delta, current)
    output_grad = (probabilities(a.logits) - targets) * weights / len(delta)
    fused_grad = (output_grad @ p["fusion_output"].T) * (a.fused > 0)
    modulated_grad = output_grad @ p["relative_output"].T + fused_grad @ p["relative_fusion"].T
    gate_grad = CONTEXT_GAIN * modulated_grad * a.relative * (1.0 - a.gate ** 2)
    delta_grad = modulated_grad * (1.0 + CONTEXT_GAIN * a.gate) * (a.relative > 0)
    context_grad = (fused_grad @ p["context_fusion"].T + gate_grad @ p["context_gate"].T) * (a.context > 0)
    return {
        "relative": delta.T @ delta_grad,
        "relative_bias": delta_grad.sum(axis=0),
        "context": current.T @ context_grad,
        "context_gate": a.context.T @ gate_grad,
        "relative_fusion": a.modulated.T @ fused_grad,
        "context_fusion": a.context.T @ fused_grad,
        "fusion_bias": fused_grad.sum(axis=0),
        "relative_output": a.modulated.T @ output_grad,
        "fusion_output": a.fused.T @ output_grad,
        "output_bias": output_grad.sum(axis=0),
    }


def _sample_column(values, count, name):
    column = np.asarray(values, dtype=np.float64)
    if column.shape == (count,):
        column = column[:, None]
    if column.shape != (count, 1) or not np.isfinite(column).all():
        raise ValueError(f"{name} must contain one finite value per sample")
    return column


def fit_epochs(delta, current, targets, sample_weights, settings, seed):
    """Yield a live readout after each deterministic weighted-BCE Adam epoch.

    The caller owns selection and should snapshot a result via to_payload
    before advancing the iterator if that epoch will be retained.
    """
    delta = _observations(delta, "Relative input")
    current = _context_matrix(current, delta)
    count = len(delta)
    if not count:
        raise ValueError("Bleep2 training requires samples")
    targets = _sample_column(targets, count, "Targets")
    if not np.all((targets == 0) | (targets == 1)):
        raise ValueError("Bleep2 targets must be bits")
    weights = (np.ones((count, 1)) if sample_weights is None
               else _sample_column(sample_weights, count, "Sample weights"))
    total_weight = weights.sum()
    if np.any(weights < 0) or not np.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Bleep2 sample weights must be nonnegative with positive finite total")
    weights = weights / total_weight * count

    hidden = settings.get("hidden", 64)
    widths = (hidden, hidden) if isinstance(hidden, int) else tuple(hidden)
    epochs = settings["epochs"]
    batch_size = settings["batch_size"]
    rate = float(settings["learning_rate"])
    l2 = float(settings.get("l2", 0.0))
    current_drop = float(settings.get("current_drop", 0.0))
    if len(widths) != 2 or any(not isinstance(width, int) or width < 1 for width in widths):
        raise ValueError("Bleep2 hidden widths must be two positive integers")
    if (not isinstance(epochs, int) or epochs < 1
            or not isinstance(batch_size, int) or batch_size < 1
            or not np.isfinite([rate, l2, current_drop]).all()
            or rate <= 0 or l2 < 0 or not 0 <= current_drop < 1):
        raise ValueError("Invalid Bleep2 training settings")

    rng = np.random.default_rng(seed)
    head = _initialize(delta, current, widths, rng)
    delta = (delta - head.delta_mean) / head.delta_scale
    current = (np.zeros_like(delta) if current is None
               else (current - head.current_mean) / head.current_scale)
    first = {name: np.zeros_like(value) for name, value in head.parameters.items()}
    second = {name: np.zeros_like(value) for name, value in head.parameters.items()}
    step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(count)
        for start in range(0, count, batch_size):
            batch = order[start:start + batch_size]
            context = current[batch]
            if current_drop:
                context[rng.random(len(batch)) < current_drop] = 0
            gradients = _gradients(head, delta[batch], context, targets[batch], weights[batch])
            step += 1
            correction = np.sqrt(1.0 - 0.999 ** step)
            adjusted_rate = rate * correction / (1.0 - 0.9 ** step)
            for name, parameter in head.parameters.items():
                gradient = gradients[name]
                if l2 and parameter.ndim == 2:
                    gradient += l2 * parameter
                first[name] *= 0.9
                first[name] += 0.1 * gradient
                second[name] *= 0.999
                second[name] += 0.001 * gradient ** 2
                parameter -= adjusted_rate * first[name] / (np.sqrt(second[name]) + 1e-8 * correction)
        if not all(np.isfinite(value).all() for value in head.parameters.values()):
            raise ValueError("Non-finite Bleep2 parameters during training")
        yield epoch, head
