"""Run the Bleem head on causal differences of Endophalon 3B readouts."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from tele_neuron.endophalon3_software.isa import Instruction
from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon3_software.session import Session

from .readout import MLPReadout


def difference(current, previous):
    return np.zeros_like(current) if previous is None else current - previous


def stream_deltas(features):
    first = difference(features[:, :1], None)
    return np.concatenate((first, difference(features[:, 1:], features[:, :-1])), axis=1)


class BleemModel:
    def __init__(self, physical_config, head, provenance):
        self.reservoir = Module(physical_config)
        if self.reservoir.level != "B":
            raise ValueError("This Bleem checkpoint requires the Endophalon 3B reservoir")
        self.head = head
        self.provenance = provenance

    def to_payload(self):
        return {
            "schema": "endophalon-bleem/v1",
            "family": "Endophalon Bleem",
            "observation": "readout_minus_previous_readout",
            "physical_config": self.reservoir.raw,
            "readout": self.head.to_payload(),
            "provenance": self.provenance,
        }

    @property
    def fingerprint(self):
        canonical = json.dumps(self.to_payload(), sort_keys=True, allow_nan=False)
        return hashlib.sha256(canonical.encode()).hexdigest()

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        if (payload.get("schema") != "endophalon-bleem/v1"
                or payload.get("observation") != "readout_minus_previous_readout"):
            raise ValueError("Unsupported Bleem checkpoint")
        return cls(payload["physical_config"], MLPReadout.from_payload(payload["readout"]),
                   payload["provenance"])


class BleemSession:
    def __init__(self, model, streams=(0,)):
        self.model = model
        self.physical = Session(model.reservoir, streams)
        self._previous = None

    def step(self, instructions):
        rows = self.physical.step(instructions)
        current = np.stack([row.features for row in rows])
        inputs = difference(current, self._previous)
        scores = self.model.head.scores(inputs)[:, 0]
        if not np.isfinite(scores).all():
            self.physical.failed = True
            raise FloatingPointError("Non-finite Bleem prediction")
        self._previous = current
        return [replace(row, score=float(score), output=int(score >= 0.5))
                for row, score in zip(rows, scores)]

    def execute(self, line):
        return self.step([Instruction.parse(line)])[0]

    def snapshot(self):
        return {
            "schema": "endophalon-bleem-session/v1",
            "model": self.model.fingerprint,
            "physical": self.physical.snapshot(),
            "previous": None if self._previous is None else self._previous.tolist(),
        }

    @classmethod
    def restore(cls, model, snapshot):
        if (snapshot.get("schema") != "endophalon-bleem-session/v1"
                or snapshot.get("model") != model.fingerprint):
            raise ValueError("Bleem model and session checkpoint differ")
        physical = Session.restore(model.reservoir, snapshot["physical"])
        previous = snapshot["previous"]
        if physical.events:
            previous = np.asarray(previous, dtype=np.float64)
            if previous.shape != (physical.count, model.reservoir.config.zones) or not np.isfinite(previous).all():
                raise ValueError("Invalid prior Bleem observation")
        elif previous is not None:
            raise ValueError("Unstarted Bleem session has a prior observation")
        restored = cls.__new__(cls)
        restored.model, restored.physical, restored._previous = model, physical, previous
        return restored
