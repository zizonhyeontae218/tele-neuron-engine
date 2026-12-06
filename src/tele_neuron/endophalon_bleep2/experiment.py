"""Paired cohorts and causal, lag-specific interventions for Bleep2."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np

from tele_neuron.endophalon3_software.session import Session
from tele_neuron.endophalon_bleem.runtime import stream_deltas
from tele_neuron.endophalon_bleem_followup.experiment import instructions, metrics, program
from tele_neuron.endophalon_bleem_followup.runtime import EXTENDED_OPS

LAG_OPS = ("recall2", "recall_b2")
LAG_CODES = tuple(EXTENDED_OPS.index(name) for name in LAG_OPS)


def ordinary_rows(data, washout):
    current = data["features"]
    width = current.shape[-1]
    return (
        stream_deltas(current)[:, washout:].reshape(-1, width),
        current[:, washout:].reshape(-1, width),
        data["targets"][:, washout:].reshape(-1, 1),
        data["ops"][:, washout:].ravel(),
        data["levels"][:, washout:].ravel(),
    )


def _paired_job(job):
    reservoir, ids, event = job
    seed = reservoir.config.physics.seed
    streams = [program("extended", seed, sid, reservoir.config.stream.pulses) for sid in ids]
    for stream, sid in zip(streams, ids):
        stream.ops[event] = LAG_CODES[sid % 2]
    physical = Session(reservoir, ids)
    for event_index in range(event - 2):
        physical.step(instructions(streams, event_index, shared=True, extended=True))
    snapshot = physical.snapshot()
    cases = []
    for assignment in product((0, 1), repeat=3):
        branch = Session.restore(reservoir, snapshot)
        prior = None
        for offset, bit in enumerate(assignment):
            step = instructions(streams, event - 2 + offset, shared=True, extended=True)
            step = [replace(row, **{"a" if sid % 2 == 0 else "b": bit}) for row, sid in zip(step, ids)]
            current = np.stack([row.features for row in branch.step(step)])
            if offset == 1:
                prior = current
        cases.append((current - prior, current))
    return {name: np.stack([case[index] for case in cases])
            for index, name in enumerate(("delta", "current"))}


def paired_observations(reservoir, config, split):
    start, count = config["interventions"][split]
    size = config["streams_per_job"]
    event = config["interventions"]["event"]
    if not 2 < event < reservoir.config.stream.pulses:
        raise ValueError("Invalid intervention event")
    ids = list(range(start, start + count))
    jobs = [(reservoir, tuple(ids[offset:offset + size]), event) for offset in range(0, count, size)]
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        batches = list(pool.map(_paired_job, jobs))
    return {**{key: np.concatenate([batch[key] for batch in batches], axis=1) for key in batches[0]},
            "streams": np.array(ids), "ops": np.array([LAG_CODES[sid % 2] for sid in ids]),
            "targets": np.repeat([0, 1], 4)[:, None] * np.ones((1, len(ids)), dtype=int)}


def training_rows(ordinary, paired):
    delta, current, labels, ops = ordinary[:4]
    count, width = len(paired["streams"]), delta.shape[1]
    shape = (-1, width)
    new_ops = np.tile(paired["ops"], 8)
    return (
        np.vstack((delta, paired["delta"].reshape(shape))),
        np.vstack((current, paired["current"].reshape(shape))),
        np.vstack((labels, paired["targets"].reshape(-1, 1))),
        np.concatenate((ops, new_ops)),
        np.r_[np.zeros(len(ops), dtype=bool), np.ones(8 * count, dtype=bool)],
    )


def score(scorer, rows, memory_ops):
    delta, current, labels, op, levels = rows
    raw = np.asarray(scorer(delta, current))
    if raw.shape != labels.shape:
        raise ValueError("Readout shape differs from target")
    report = metrics(SimpleNamespace(scores=lambda _: raw), (delta, labels, op, levels), memory_ops)
    return report, ((raw >= .5) == labels).ravel()


def causal_metrics(scorer, paired):
    width = paired["delta"].shape[-1]
    scores = scorer(paired["delta"].reshape(-1, width), paired["current"].reshape(-1, width))
    count = len(paired["streams"])
    if scores.shape != (8 * count, 1) or not np.isfinite(scores).all():
        raise ValueError("Invalid paired intervention scores")
    scores = scores.reshape(2, 2, 2, count)
    predicted = scores >= .5
    result = {}
    for op, opcode in zip(LAG_OPS, LAG_CODES):
        keep = paired["ops"] == opcode
        true_bit = scores[1] - scores[0]
        result[op] = {
            "programs": int(keep.sum()),
            "both_correct": float(np.mean((predicted[1] & ~predicted[0])[..., keep])),
            "target_signed_probability_change": float(true_bit[..., keep].mean()),
            "target_flip_rate": float((predicted[1] != predicted[0])[..., keep].mean()),
            "previous_distractor_flip_rate": float((predicted[:, 1] != predicted[:, 0])[..., keep].mean()),
            "current_distractor_flip_rate": float((predicted[:, :, 1] != predicted[:, :, 0])[..., keep].mean()),
        }
    return result
