"""A masked two-output bilinear readout of physical observations."""

import numpy as np

from tele_neuron.endophalon_bleem.readout import probabilities


def shapes(zones, outputs=2):
    # Narrow the 48-zone fusion layer to keep parameter count within 0.6%.
    fusion = {32: 64, 48: 54}[zones]
    return {"delta": (zones, 64), "offset": (64,), "current": (zones, 64), "join": (192, fusion),
            "join_bias": (fusion,), "output": (fusion, outputs), "skip": (64, outputs), "bias": (outputs,)}


class ArithmeticHead:
    outputs = 2

    def __init__(self, moments, parameters):
        self.moments = tuple(np.asarray(value, dtype=np.float64) for value in moments)
        self.zones = self.moments[0].size
        if (self.zones not in (32, 48) or len(self.moments) != 4
                or any(value.shape != (self.zones,) or not np.isfinite(value).all() for value in self.moments)
                or any(np.any(self.moments[i] <= 0) for i in (1, 3))):
            raise ValueError("Invalid observation normalization")
        self.parameters = {name: np.asarray(value, dtype=np.float64) for name, value in parameters.items()}
        required = shapes(self.zones, self.outputs)
        if self.parameters.keys() != required.keys() or any(
            v.shape != required[k] or not np.isfinite(v).all() for k, v in self.parameters.items()
        ):
            raise ValueError("Invalid arithmetic head parameters")

    def normalize(self, delta, current):
        md, sd, mc, sc = self.moments
        if delta.shape != current.shape or delta.ndim != 2 or delta.shape[1] != self.zones:
            raise ValueError("Expected paired physical observations")
        return (delta - md) / sd, (current - mc) / sc

    def layers(self, delta, current):
        p = self.parameters
        r = np.tanh(delta @ p["delta"] + p["offset"])
        c = np.tanh(current @ p["current"])
        joint = np.column_stack((r, c, r*c))
        z = np.maximum(0., joint @ p["join"] + p["join_bias"])
        return r, c, joint, z, probabilities(z @ p["output"] + r @ p["skip"] + p["bias"])

    def scores(self, delta, current):
        return self.layers(*self.normalize(delta, current))[-1]

    def to_payload(self):
        return {"moments": [v.tolist() for v in self.moments],
                "parameters": {k: v.tolist() for k, v in self.parameters.items()}}

    @classmethod
    def from_payload(cls, p):
        return cls(p["moments"], p["parameters"])


def initialize(delta, current, rng, head_type=ArithmeticHead):
    moments = []
    for observation in (delta, current):
        scale = observation.std(axis=0)
        moments.extend((observation.mean(axis=0), np.where(scale > 1e-12, scale, 1.)))
    params = {name: (rng.standard_normal(s) / np.sqrt(s[0]) if len(s) == 2 else np.zeros(s))
              for name, s in shapes(delta.shape[1], head_type.outputs).items()}
    return head_type(moments, params)


def gradients(head, delta, current, labels, weights):
    r, c, joint, z, y = head.layers(delta, current)
    p = head.parameters
    error = (y - labels) * weights / len(delta)
    upstream = (error @ p["output"].T) * (z > 0)
    er, ec, eproduct = np.split(upstream @ p["join"].T, 3, axis=1)
    er = (er + eproduct*c + error @ p["skip"].T) * (1 - r*r)
    ec = (ec + eproduct*r) * (1 - c*c)
    return {"delta": delta.T @ er, "offset": er.sum(axis=0), "current": current.T @ ec,
            "join": joint.T @ upstream, "join_bias": upstream.sum(axis=0),
            "output": z.T @ error, "skip": r.T @ error, "bias": error.sum(axis=0)}


def fit_epochs(delta, current, labels, weights, settings, seed, *, initial=None):
    rng = np.random.default_rng(seed)
    head = initialize(delta, current, rng) if initial is None else initial
    delta, current = head.normalize(delta, current)
    first = {key: np.zeros_like(value) for key, value in head.parameters.items()}
    second = {key: np.zeros_like(value) for key, value in head.parameters.items()}
    iteration = 0
    for epoch in range(1, settings["epochs"] + 1):
        order = rng.permutation(len(delta))
        for start in range(0, len(order), settings["batch"]):
            batch = order[start:start + settings["batch"]]
            context = current[batch]
            context[rng.random(len(batch)) < settings["context_dropout"]] = 0.
            grad = gradients(head, delta[batch], context, labels[batch], weights[batch])
            iteration += 1
            correction = np.sqrt(1 - .999**iteration)
            rate = settings["learning_rate"] * correction / (1 - .9**iteration)
            for name, param in head.parameters.items():
                change = grad[name]
                if param.ndim == 2:
                    change += settings["l2"] * param
                first[name] *= .9
                first[name] += .1 * change
                second[name] *= .999
                second[name] += .001 * change**2
                param -= rate * first[name] / (np.sqrt(second[name]) + 1e-8 * correction)
        if any(not np.isfinite(value).all() for value in head.parameters.values()):
            raise FloatingPointError("Non-finite Endophalon 5 parameters")
        yield epoch, head
