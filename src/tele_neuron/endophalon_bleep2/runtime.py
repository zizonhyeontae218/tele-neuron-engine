"""A shared A/B session whose head receives only adjacent physical observations."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from tele_neuron.endophalon3_software.isa import Instruction
from tele_neuron.endophalon3_software.session import Session
from tele_neuron.endophalon_bleem.runtime import difference
from tele_neuron.endophalon_bleem_followup.runtime import fingerprint, shared_instruction

from .head import Bleep2Head
from .physical import Bleep2Reservoir


def head_inputs(delta, current, mode):
    if mode == "relative":
        return delta, None
    if mode == "absolute":
        return np.zeros_like(delta), current
    if mode == "fused":
        return delta, current
    raise ValueError(f"Unknown interpreter mode {mode}")


class Bleep2Model:
    def __init__(self, reservoir, head, provenance, mode="fused"):
        self.reservoir = reservoir
        self.head = head
        self.provenance = provenance
        self.mode = mode
        head_inputs(np.empty((0, 32)), None, mode)

    def to_payload(self):
        return {
            "schema": "endophalon-bleep2/v1",
            "reservoir": self.reservoir.to_payload(),
            "head": self.head.to_payload(),
            "mode": self.mode,
            "provenance": self.provenance,
        }

    @property
    def fingerprint(self):
        return fingerprint(self.to_payload())

    def scores(self, delta, current):
        return self.head.scores(*head_inputs(delta, current, self.mode))

    def session(self, streams=(0,)):
        return Bleep2Session(self, streams)

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        if payload["schema"] != "endophalon-bleep2/v1":
            raise ValueError("Incompatible Bleep2 model")
        return cls(Bleep2Reservoir(**payload["reservoir"]),
                   Bleep2Head.from_payload(payload["head"]), payload["provenance"], payload["mode"])


class Bleep2Session:
    def __init__(self, model, streams=(0,)):
        self.model = model
        self.physical = Session(model.reservoir, streams)
        self._previous = None

    def step(self, instructions):
        rows = self.physical.step(instructions)
        current = np.stack([row.features for row in rows])
        scores = self.model.scores(difference(current, self._previous), current)[:, 0]
        if not np.isfinite(scores).all():
            self.physical.failed = True
            raise FloatingPointError("Non-finite Bleep2 output")
        self._previous = current
        return [replace(row, score=float(score), output=int(score >= .5)) for row, score in zip(rows, scores)]

    def execute(self, line):
        tokens = line.split()
        if len(tokens) == 4 and tokens[0].upper() == "A":
            parsed = Instruction.parse(line)
            op, a, b = parsed.op, parsed.a, parsed.b
        elif len(tokens) == 4 and tokens[0].upper() == "B":
            op, a, b = tokens[1].lower(), int(tokens[2]), int(tokens[3])
        elif len(tokens) == 3:
            op, a, b = tokens[0].lower(), int(tokens[1]), int(tokens[2])
        else:
            raise ValueError("Expected [A|B] OP BIT BIT")
        return self.step([shared_instruction(op, a, b, extended=True)])[0]

    def snapshot(self):
        return {
            "schema": "endophalon-bleep2-session/v1",
            "model": self.model.fingerprint,
            "physical": self.physical.snapshot(),
            "previous_observation": None if self._previous is None else self._previous.tolist(),
        }

    @classmethod
    def restore(cls, model, payload):
        if payload["schema"] != "endophalon-bleep2-session/v1" or payload["model"] != model.fingerprint:
            raise ValueError("Incompatible Bleep2 session state")
        physical = Session.restore(model.reservoir, payload["physical"])
        previous = payload["previous_observation"]
        if physical.events:
            previous = np.asarray(previous, dtype=np.float64)
            if previous.shape != (physical.count, 32) or not np.isfinite(previous).all():
                raise ValueError("Invalid adjacent Bleep2 observation")
        elif previous is not None:
            raise ValueError("An unstarted session cannot have a prior observation")
        restored = cls.__new__(cls)
        restored.model, restored.physical, restored._previous = model, physical, previous
        return restored
