"""Use the original spring session with a shared A/B history and an extended ISA."""

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from tele_neuron.endophalon3_software.isa import Instruction, OPS, evaluate
from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon_bleem.readout import MLPReadout
from tele_neuron.endophalon_bleem.runtime import BleemSession


EXTENDED_OPS = OPS + ("nand", "nor", "xnor", "implies", "copy_a", "recall_b1", "recall_b2", "xor_cross")


def fingerprint(payload):
    canonical = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ExtendedInstruction(Instruction):
    def __post_init__(self):
        if self.level != "B" or self.op not in EXTENDED_OPS or self.a not in (0, 1) or self.b not in (0, 1):
            raise ValueError("Invalid shared-state opcode or operand")

    def encode(self, encoding="binary"):
        if encoding != "binary":
            raise ValueError("The extended profile uses binary opcodes")
        index = EXTENDED_OPS.index(self.op)
        return np.array([1, (index >> 2) & 1, (index >> 1) & 1, index & 1,
                         self.a, self.b, index >> 3], dtype=np.int64)


def shared_instruction(op, a, b, *, extended=False):
    """Map a logical command to the same physical A/B profile."""
    kind = ExtendedInstruction if extended else Instruction
    return kind("B", op, a, b)


def extended_targets(ops, a, b):
    """Reference labels for training and evaluation."""
    original = evaluate(np.where(ops < len(OPS), ops, 0), a, b)[0]
    previous_b = np.r_[0, b[:-1]]
    previous_b2 = np.r_[0, 0, b[:-2]]
    extra = (1 - (a & b), 1 - (a | b), 1 - (a ^ b), 1 - (a & (1 - b)),
             a, previous_b, previous_b2, a ^ previous_b)
    for index, values in enumerate(extra, len(OPS)):
        original[ops == index] = values[ops == index]
    return original


class FollowupReservoir:
    def __init__(self, physical_config, lattice, new_opcode_point):
        base = Module(physical_config)
        self.physical_config = physical_config
        self.lattice = tuple(lattice)
        self.new_opcode_point = None if new_opcode_point is None else tuple(new_opcode_point)
        if len(self.lattice) != 3 or min(self.lattice) < 2:
            raise ValueError("Invalid reservoir lattice")
        if self.new_opcode_point is None and self.lattice != base.config.lattice:
            raise ValueError("Set the fourth opcode stimulus point when expanding")
        self.level, self.head = "B", None
        self.config = base.config
        if self.new_opcode_point is not None:
            point = np.asarray(self.new_opcode_point, dtype=np.float64)
            if point.shape != (3,) or not np.all((0 < point) & (point < 1)):
                raise ValueError("The opcode stimulus point must be inside the normalized world")
            self.config = self.expanded_config(point)
        self.network = self.config.network

    def expanded_config(self, point):
        base = self.config
        ratio = np.asarray(self.lattice) / base.lattice
        size = ratio * base.space_size
        theta = base.theta_init
        regions = base.regions
        if regions:
            regions = {**regions, "threshold": float(regions["threshold"] * ratio[regions["axis"]])}
        return replace(
            base, lattice=self.lattice, space_size=tuple(size), regions=regions,
            theta_init=replace(
                theta,
                stimulus_points=(*tuple(map(tuple, np.array(theta.stimulus_points) * ratio)),
                                 tuple(point * size)),
                readout_centers=tuple(map(tuple, np.array(theta.readout_centers) * ratio)),
            ),
        )

    @property
    def fingerprint(self):
        return fingerprint(self.to_payload())

    def to_payload(self):
        return {"physical_config": self.physical_config, "lattice": list(self.lattice),
                "new_opcode_point": None if self.new_opcode_point is None else list(self.new_opcode_point)}


class FollowupModel:
    def __init__(self, reservoir, head, provenance):
        self.reservoir, self.head, self.provenance = reservoir, head, provenance

    def to_payload(self):
        return {"schema": "endophalon-bleem-followup/v1", "reservoir": self.reservoir.to_payload(),
                "readout": self.head.to_payload(), "provenance": self.provenance}

    @property
    def fingerprint(self):
        return fingerprint(self.to_payload())

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text())
        if payload["schema"] != "endophalon-bleem-followup/v1":
            raise ValueError("Unsupported follow-up checkpoint")
        return cls(FollowupReservoir(**payload["reservoir"]), MLPReadout.from_payload(payload["readout"]),
                   payload["provenance"])

    def session(self, streams=(0,)):
        return FollowupSession(self, streams)


class FollowupSession(BleemSession):
    def execute(self, line):
        tokens = line.split()
        extended = self.model.reservoir.new_opcode_point is not None
        if len(tokens) == 4:
            instruction = Instruction.parse(line)
            op, a, b = instruction.op, instruction.a, instruction.b
        elif len(tokens) == 3:
            op, a, b = tokens[0].lower(), int(tokens[1]), int(tokens[2])
        else:
            raise ValueError("Expected [A|B] OP BIT BIT")
        return self.step([shared_instruction(op, a, b, extended=extended)])[0]
