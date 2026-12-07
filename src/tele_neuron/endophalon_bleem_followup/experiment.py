"""Generate paired programs and collect observations through the original session."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from tele_neuron.endophalon3_software.isa import Instruction, OPS, random_stream
from tele_neuron.endophalon3_software.session import Session
from tele_neuron.endophalon_bleem.runtime import stream_deltas

from .runtime import EXTENDED_OPS, extended_targets, shared_instruction


@dataclass(frozen=True)
class Program:
    ops: np.ndarray
    a: np.ndarray
    b: np.ndarray
    levels: np.ndarray
    targets: np.ndarray


def program(profile, seed, sid, events):
    if profile == "extended":
        rng = np.random.default_rng([seed, 0x424C4545, sid])
        ops = rng.integers(0, len(EXTENDED_OPS), events)
        a, b = rng.integers(0, 2, (2, events))
        return Program(ops, a, b, np.ones(events, dtype=int), extended_targets(ops, a, b))
    legacy = random_stream("AB" if profile == "legacy" else profile, seed, sid, events)
    return Program(legacy.ops, legacy.a, legacy.b, legacy.levels, legacy.targets()[0])


def instructions(programs, event, *, shared, extended):
    rows = []
    for row in programs:
        op, a, b = EXTENDED_OPS[row.ops[event]], int(row.a[event]), int(row.b[event])
        if shared:
            rows.append(shared_instruction(op, a, b, extended=extended))
        else:
            rows.append(Instruction("B" if row.levels[event] else "A", op, a, b))
    return rows


def _observe(job):
    reservoir, profile, ids, shared, extended = job
    events = reservoir.config.stream.pulses
    programs = [program(profile, reservoir.config.physics.seed, sid, events) for sid in ids]
    session = Session(reservoir, ids)
    observations = []
    for event in range(events):
        step = instructions(programs, event, shared=shared, extended=extended)
        observations.append(np.stack([row.features for row in session.step(step)]))
    return {
        "features": np.stack(observations, axis=1),
        "ops": np.stack([p.ops for p in programs]),
        "targets": np.stack([p.targets for p in programs]),
        "levels": np.stack([p.levels for p in programs]),
        "streams": np.asarray(ids),
    }


def collect(reservoir, profile, spec, config, *, shared, extended=False):
    first, size = spec
    chunks = config["streams_per_job"]
    jobs = [(reservoir, profile, tuple(range(start, min(start + chunks, first + size))), shared, extended)
            for start in range(first, first + size, chunks)]
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        results = list(pool.map(_observe, jobs))
    return {key: np.concatenate([part[key] for part in results]) for key in results[0]}


def rows(data, washout, *, relative):
    values = stream_deltas(data["features"]) if relative else data["features"]
    return (values[:, washout:].reshape(-1, 16), data["targets"][:, washout:].reshape(-1, 1),
            data["ops"][:, washout:].ravel(), data["levels"][:, washout:].ravel())


def metrics(head, values, memory_ops):
    features, targets, opcode, levels = values
    predictions = head.scores(features)
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Non-finite interpreter output")
    correct = ((predictions >= 0.5) == targets).ravel()

    def subgroup(mask):
        selected = correct[mask]
        return {"n": int(selected.size), "accuracy": float(selected.mean())}

    per_op = {op: subgroup(opcode == index)
              for index, op in enumerate(EXTENDED_OPS) if (opcode == index).any()}
    new = opcode >= len(OPS)
    return {
        "accuracy": float(correct.mean()),
        "mse": float(np.mean((predictions - targets)**2)),
        "memory": float(np.mean([per_op[op]["accuracy"] for op in memory_ops if op in per_op])),
        "per_op": per_op,
        "new_ops": subgroup(new) if new.any() else None,
        "legacy_ops": subgroup(~new),
        "per_level": {level: subgroup(levels == index)
                      for index, level in enumerate(("A", "B")) if (levels == index).any()},
    }
