"""Word framing, five-bit opcodes, and independent reference arithmetic."""

from dataclasses import dataclass

import numpy as np

from tele_neuron.endophalon3_software.isa import Instruction, LEVELS
from tele_neuron.endophalon_bleem_followup.runtime import EXTENDED_OPS

OPS = (*EXTENDED_OPS, "word_start", "add_bit", "sub_bit")
OPCODE = {name: i for i, name in enumerate(OPS)}
START, ADD, SUB = (OPCODE[name] for name in ("word_start", "add_bit", "sub_bit"))


@dataclass(frozen=True, slots=True)
class Command(Instruction):
    def __post_init__(self):
        if self.level != "B" or self.op not in OPCODE or self.a not in (0, 1) or self.b not in (0, 1):
            raise ValueError("Invalid Endophalon 5 command")
        if self.op == "word_start" and (self.a or self.b):
            raise ValueError("Word framing takes zero operands")

    def encode(self, encoding="binary"):
        if encoding != "binary":
            raise ValueError("Endophalon 5 uses binary addressing")
        code = OPCODE[self.op]
        return np.array([1, (code >> 2) & 1, (code >> 1) & 1, code & 1, self.a, self.b,
                         (code >> 3) & 1, (code >> 4) & 1], dtype=np.int64)


def parse(line):
    tokens = line.lower().split()
    if len(tokens) == 4:
        level, op, a, b = tokens
        if level not in ("a", "b") or (level == "a" and op not in LEVELS["A"]):
            raise ValueError("Invalid Endophalon 5 level or opcode")
    elif len(tokens) == 3:
        op, a, b = tokens
    else:
        raise ValueError("Expected [A|B] OP BIT BIT")
    return Command("B", op, int(a), int(b))


def word_steps(op, a, b, width):
    if op not in ("add", "sub") or type(width) is not int or not 1 <= width <= 16:
        raise ValueError("Expected add/sub and a word width of 1–16")
    if any(type(value) is not int or not 0 <= value < 1 << width for value in (a, b)):
        raise ValueError("Operands do not fit the unsigned word")
    return [Command("B", "word_start", 0, 0), *(
        Command("B", op + "_bit", (a >> i) & 1, (b >> i) & 1) for i in range(width)
    )]


def word_targets(steps):
    """Training/scoring only. Incoming state and both desired output bits."""
    flag = 0
    rows = []
    for row in steps[1:]:
        incoming = flag
        if row.op == "add_bit":
            value = row.a + row.b + incoming
            flag = int(value >= 2)
        elif row.op == "sub_bit":
            value = row.a - row.b - incoming
            flag = int(value < 0)
        else:
            raise ValueError("Expected only arithmetic digits after framing")
        rows.append((value & 1, flag, incoming))
    return np.asarray(rows, dtype=np.int64)
