"""Compose learned digit transitions from one shared physical trajectory."""

import numpy as np

from tele_neuron.endophalon_bleem.runtime import difference, stream_deltas
from tele_neuron.endophalon_bleep2.runtime import head_inputs
from tele_neuron.endophalon_bleep2_redesign.head import BilinearHead

from .head import ArithmeticHead
from .isa import ADD, OPCODE, START, SUB
from .physical import Reservoir
from .runtime import Interpreter, Model


class TransitionHead(ArithmeticHead):
    # Columns are (bit, flag) for incoming 0, followed by the pair for incoming 1.
    outputs = 4

    @classmethod
    def warm_start(cls, serial):
        parameters = {name: value.copy() for name, value in serial.parameters.items()}
        for name in ("output", "skip", "bias"):
            parameters[name] = np.concatenate((parameters[name], parameters[name]), axis=-1)
        return cls(serial.moments, parameters)


def advance(ops, legacy, tables, incoming):
    """Use the preceding prediction only within one framed arithmetic command."""
    digit = (ops == ADD) | (ops == SUB)
    scores = np.column_stack((legacy, np.zeros_like(legacy)))
    scores[ops == START] = 0.
    scores[digit] = tables.reshape(-1, 2, 2)[digit, incoming[digit].astype(np.intp)]
    return scores, digit & (scores[:, 1] >= .5)


def rollout(ops, legacy, tables):
    if not np.isfinite(legacy).all() or not np.isfinite(tables).all():
        raise FloatingPointError("Non-finite transition readout")
    out = np.empty((*ops.shape, 2))
    incoming = np.zeros(len(ops), dtype=bool)
    for step in range(ops.shape[1]):
        out[:, step], incoming = advance(ops[:, step], legacy[:, step], tables[:, step], incoming)
    return out


class TransitionModel(Model):
    def __init__(self, reservoir, head, provenance, legacy, legacy_mode):
        if reservoir.profile != "woven_bridge" or reservoir.zones != 48:
            raise ValueError("Transitions require the 48-zone woven_bridge reservoir")
        super().__init__(reservoir, head, provenance)
        head_inputs(np.empty((0, 32)), None, legacy_mode)
        self.legacy, self.legacy_mode = legacy, legacy_mode

    def to_payload(self):
        return {**super().to_payload(), "schema": "endophalon5-transitions/v1",
                "legacy": self.legacy.to_payload(), "legacy_mode": self.legacy_mode}

    @classmethod
    def from_payload(cls, data):
        reservoir = Reservoir(**data["reservoir"])
        if reservoir.fingerprint != data["realized_physics"]:
            raise ValueError("Realized physical configuration changed")
        return cls(reservoir, TransitionHead.from_payload(data["head"]), data["provenance"],
                   BilinearHead.from_payload(data["legacy"]), data["legacy_mode"])

    def logic_scores(self, delta, current):
        return self.legacy.scores(*head_inputs(delta[:, :32], current[:, :32], self.legacy_mode))[:, 0]

    def batch_scores(self, features, ops):
        delta = stream_deltas(features).reshape(-1, self.reservoir.zones)
        current = features.reshape(delta.shape)
        legacy = self.logic_scores(delta, current).reshape(ops.shape)
        tables = self.head.scores(delta, current).reshape(*ops.shape, 4)
        return rollout(ops, legacy, tables)

    def session(self, streams=(0,)):
        return TransitionInterpreter(self, streams)


class TransitionInterpreter(Interpreter):
    def __init__(self, model, streams=(0,)):
        super().__init__(model, streams)
        self.incoming = np.zeros(self.physical.count, dtype=bool)

    def step(self, commands):
        rows = self.physical.step(commands)
        current = np.stack([row.features for row in rows])
        delta = difference(current, self.previous)
        tables, legacy = self.model.head.scores(delta, current), self.model.logic_scores(delta, current)
        if not np.isfinite(tables).all() or not np.isfinite(legacy).all():
            self.physical.failed = True
            raise FloatingPointError("Non-finite digit transitions")
        ops = np.array([OPCODE[row.instruction.op] for row in rows])
        scores, self.incoming = advance(ops, legacy, tables, self.incoming)
        return self._predictions(rows, current, scores)

    def snapshot(self):
        return {**super().snapshot(), "schema": "endophalon5-transitions-session/v1",
                "incoming": self.incoming.tolist()}

    @classmethod
    def restore(cls, model, payload):
        if payload["schema"] != "endophalon5-transitions-session/v1":
            raise ValueError("Incompatible transition checkpoint")
        restored = super().restore(model, {**payload, "schema": "endophalon5-session/v1"})
        incoming = payload["incoming"]
        if (not isinstance(incoming, list) or len(incoming) != restored.physical.count
                or any(type(value) is not bool for value in incoming)
                or (not restored.physical.events and any(incoming))):
            raise ValueError("Invalid saved carry or borrow state")
        restored.incoming = np.asarray(incoming, dtype=bool)
        return restored
