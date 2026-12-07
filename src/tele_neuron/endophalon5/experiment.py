"""Disjoint word pairs, continuous mixed programs and held-out scores."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tele_neuron.endophalon_bleem.runtime import stream_deltas
from tele_neuron.endophalon_bleem_followup.experiment import program as legacy_program
from tele_neuron.endophalon_bleem_followup.runtime import EXTENDED_OPS, extended_targets

from .isa import ADD, OPCODE, OPS, START, SUB, Command, word_steps, word_targets
from .physical import PhysicalSession

# Earlier data is changed while the last digit's (a,b) inputs remain identical.
PROBES = {"add": ((14, 1), (15, 1), (6, 1), (7, 1)),
          "sub": ((0, 0), (0, 1), (8, 0), (8, 1))}


def split_pairs(seed):
    splits = {stage: {} for stage in ("train", "validation", "test")}
    all_pairs = [(a, b) for a in range(16) for b in range(16)]
    for index, (op, probes) in enumerate(PROBES.items()):
        population = [pair for pair in all_pairs if pair not in probes]
        order = np.random.default_rng([seed, index]).permutation(len(population))
        ordered = [population[i] for i in order]
        splits["train"][op] = ordered[:160]
        splits["validation"][op] = ordered[160:208]
        splits["test"][op] = [*ordered[208:], *probes]
    return splits


def program(profile, seed, sid, events, pairs=None):
    normal = legacy_program("extended" if profile == "mixed" else profile, seed, sid, events)
    ops, a, b = normal.ops.copy(), normal.a.copy(), normal.b.copy()
    levels = normal.levels.copy()
    y = np.zeros((events, 2), dtype=np.int8)
    word = np.full(events, -1, dtype=np.int16)
    digit = word.copy()
    carry_in = np.zeros(events, dtype=np.int8)
    if profile == "mixed":
        rng = np.random.default_rng([seed, 0x4535, sid])
        cursor, count = 4, 0
        while cursor + 5 <= events:
            if rng.random() > .76:
                cursor += 1
                continue
            op = ("add", "sub")[(count + sid) % 2]
            operands = pairs[op][int(rng.integers(len(pairs[op])))]
            steps = word_steps(op, *operands, 4)
            for j, command in enumerate(steps):
                ops[cursor+j], a[cursor+j], b[cursor+j] = OPCODE[command.op], command.a, command.b
            active = slice(cursor + 1, cursor + 5)
            targets = word_targets(steps)
            y[active] = targets[:, :2]
            carry_in[active] = targets[:, 2]
            word[active], digit[active] = count, np.arange(4)
            cursor += 5
            count += 1
        logic = ops < len(EXTENDED_OPS)
        y[logic, 0] = extended_targets(np.where(logic, ops, 0), a, b)[logic]
    else:
        y[:, 0] = normal.targets
    return {"ops": ops, "a": a, "b": b, "levels": levels, "targets": y,
            "word": word, "digit": digit, "carry_in": carry_in}


def commands(programs, index):
    return [Command("B", OPS[p["ops"][index]], int(p["a"][index]), int(p["b"][index])) for p in programs]


def _batch(job):
    reservoir, profile, ids, pairs = job
    events, seed = reservoir.config.stream.pulses, reservoir.config.physics.seed
    seq = [program(profile, seed, sid, events, pairs) for sid in ids]
    session = PhysicalSession(reservoir, ids)
    frames = [[row.features for row in session.step(commands(seq, i))] for i in range(events)]
    return {"features": np.stack(frames, axis=1), "streams": np.array(ids),
            **{name: np.stack([p[name] for p in seq]) for name in seq[0]}}


def collect(reservoir, profile, spec, config, stage):
    start, count = spec
    pairs = split_pairs(config["pair_seed"])[stage] if profile == "mixed" else None
    chunk = config["streams_per_job"]
    jobs = [(reservoir, profile, tuple(range(i, min(i+chunk, start+count))), pairs)
            for i in range(start, start+count, chunk)]
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        results = list(pool.map(_batch, jobs))
    return {name: np.concatenate([row[name] for row in results]) for name in results[0]}


def trim_zones(data, zones):
    return {**data, "features": data["features"][..., :zones].copy()}


def rows(data, washout):
    current = data["features"]
    width = current.shape[-1]
    return (stream_deltas(current)[:, washout:].reshape(-1, width),
            current[:, washout:].reshape(-1, width))


def fit_data(groups, washout):
    blocks = []
    for data in groups.values():
        delta, current = rows(data, washout)
        targets = data["targets"][:, washout:].reshape(-1, 2)
        ops = data["ops"][:, washout:].ravel()
        carry = data["carry_in"][:, washout:].ravel()
        digits, valid = ops >= ADD, ops != START
        weights = np.column_stack((np.where(digits, 1.7 + .35*carry, 1.),
                                   np.where(digits, .85 + .35*carry, 0.)))
        blocks.append((delta[valid], current[valid], targets[valid], weights[valid]))
    return tuple(np.concatenate(items) for items in zip(*blocks))


def accuracy(hits):
    count = int(hits.size)
    return {"accuracy": float(hits.mean()) if count else None, "n": count}


def score(data, raw, washout):
    ops = data["ops"][:, washout:]
    target = data["targets"][:, washout:]
    predictions = np.asarray(raw).reshape(*ops.shape, 2)
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite arithmetic scores")
    hits = (predictions >= .5) == target
    logic = ops < len(EXTENDED_OPS)
    out = {"logic": accuracy(hits[..., 0][logic]),
           "logic_ops": {name: accuracy(hits[..., 0][ops == idx]) for idx, name in enumerate(EXTENDED_OPS)
                         if (ops == idx).any()}}
    if (ops == ADD).any() or (ops == SUB).any():
        words = data["word"][:, washout:]
        digit = data["digit"][:, washout:]
        incoming = data["carry_in"][:, washout:]
        a, b = (data[name][:, washout:] for name in ("a", "b"))
        arithmetic = {}
        for op, code in (("add", ADD), ("sub", SUB)):
            matching = ops == code
            exact, long, final_flags = [], [], []
            for i, j in zip(*np.nonzero(matching & (digit == 3))):
                span = slice(j-3, j+1)
                if not np.all(words[i, span] == words[i, j]):
                    raise ValueError("A scored arithmetic word was truncated")
                correct = bool(hits[i, span, 0].all() and hits[i, j, 1])
                exact.append(correct)
                final_flags.append(hits[i, j, 1])
                middle = slice(j-2, j)
                propagate = (a[i, middle] != b[i, middle]) if code == ADD else (a[i, middle] == b[i, middle])
                if np.count_nonzero(incoming[i, span]) == 3 and propagate.all():
                    long.append(correct)
            arithmetic[op] = {"exact_word": accuracy(np.asarray(exact, dtype=bool)),
                              "long_propagation": accuracy(np.asarray(long, dtype=bool)),
                              "result_bits": accuracy(hits[..., 0][matching]),
                              "flag_bits": accuracy(hits[..., 1][matching]),
                              "final_flag": accuracy(np.asarray(final_flags, dtype=bool))}
        out["arithmetic"] = arithmetic
    return out
