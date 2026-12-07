"""One physical clock and a two-output interpretation of adjacent observations."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from tele_neuron.endophalon_bleem.runtime import difference
from tele_neuron.endophalon_bleem_followup.runtime import fingerprint

from .head import ArithmeticHead
from .isa import parse, word_steps
from .physical import PhysicalSession, Reservoir


@dataclass(frozen=True)
class Prediction:
    event: int
    score: float
    flag_score: float
    features: np.ndarray

    @property
    def bit(self):
        return int(self.score >= .5)

    @property
    def flag(self):
        return int(self.flag_score >= .5)


class Model:
    def __init__(self, reservoir, head, provenance):
        if reservoir.zones != head.zones:
            raise ValueError("Readout dimensions differ from the reservoir")
        self.reservoir, self.head, self.provenance = reservoir, head, provenance

    def to_payload(self):
        return {"schema": "endophalon5-serial/v1", "reservoir": self.reservoir.to_payload(),
                "realized_physics": self.reservoir.fingerprint,
                "head": self.head.to_payload(), "provenance": self.provenance}

    @property
    def fingerprint(self):
        return fingerprint(self.to_payload())

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data["schema"] == "endophalon5-transitions/v1":
            from .transitions import TransitionModel

            return TransitionModel.from_payload(data)
        if data["schema"] != "endophalon5-serial/v1":
            raise ValueError("Incompatible Endophalon 5 checkpoint")
        reservoir = Reservoir(**data["reservoir"])
        if reservoir.fingerprint != data["realized_physics"]:
            raise ValueError("Realized physical configuration changed")
        return cls(reservoir, ArithmeticHead.from_payload(data["head"]), data["provenance"])

    def session(self, streams=(0,)):
        return Interpreter(self, streams)


class Interpreter:
    def __init__(self, model, streams=(0,)):
        self.model = model
        self.physical = PhysicalSession(model.reservoir, streams)
        self.previous = None

    def step(self, commands):
        rows = self.physical.step(commands)
        current = np.stack([row.features for row in rows])
        scores = self.model.head.scores(difference(current, self.previous), current)
        return self._predictions(rows, current, scores)

    def _predictions(self, rows, current, scores):
        if not np.isfinite(scores).all():
            self.physical.failed = True
            raise FloatingPointError("Non-finite Endophalon 5 readout")
        self.previous = current
        return [Prediction(row.event, float(primary), float(flag), feature)
                for row, (primary, flag), feature in zip(rows, scores, current)]

    def execute(self, line):
        return self.step([parse(line)])[0]

    def execute_word(self, op, a, b, width=4):
        observations = [self.step([cmd])[0] for cmd in word_steps(op, a, b, width)]
        bits = [row.bit for row in observations[1:]]
        return {"low": sum(bit << i for i, bit in enumerate(bits)),
                "flag": observations[-1].flag, "bits_lsb_first": bits}

    def snapshot(self):
        return {"schema": "endophalon5-session/v1", "model": self.model.fingerprint,
                "physical": self.physical.snapshot(),
                "previous": None if self.previous is None else self.previous.tolist()}

    @classmethod
    def restore(cls, model, payload):
        if payload["schema"] != "endophalon5-session/v1" or payload["model"] != model.fingerprint:
            raise ValueError("Session and saved Endophalon 5 model differ")
        physics = PhysicalSession.restore(model.reservoir, payload["physical"])
        previous = payload["previous"]
        if physics.events:
            previous = np.asarray(previous, dtype=np.float64)
            if previous.shape != (physics.count, model.reservoir.zones) or not np.isfinite(previous).all():
                raise ValueError("Invalid stored prior observation")
        elif previous is not None:
            raise ValueError("An unstarted session has no previous observation")
        restored = cls.__new__(cls)
        restored.model, restored.physical, restored.previous = model, physics, previous
        return restored
