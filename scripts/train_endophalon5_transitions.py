"""Fine-tune Endophalon 5 on digit transitions and confirm a frozen winner."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from tele_neuron.endophalon4.training import atomic, load
from tele_neuron.endophalon_bleem.runtime import stream_deltas
from tele_neuron.endophalon_bleem_followup.runtime import fingerprint
from tele_neuron.endophalon_bleep2_redesign.runtime import RedesignModel
from tele_neuron.endophalon5.experiment import commands, program, rows, score, split_pairs
from tele_neuron.endophalon5.head import fit_epochs, initialize
from tele_neuron.endophalon5.isa import ADD, SUB, word_steps
from tele_neuron.endophalon5.runtime import Model
from tele_neuron.endophalon5.transitions import TransitionHead, TransitionModel, rollout
from train_endophalon5 import ROOT, cohorts, evaluate, identity, independent_reference, intervention, settings


CONFIG = ROOT / "configs/endophalon5/transitions.json"
MODES = ("warm", "cold")


def resources(config):
    initial = Model.load(ROOT / config["serial_model"])
    legacy = RedesignModel.load(ROOT / config["source_model"])
    if initial.reservoir.source != legacy.reservoir.to_payload():
        raise ValueError("Serial and legacy checkpoints must share the source reservoir")
    return initial, legacy


def training_rows(data, washout):
    delta, current = rows(data, washout)
    ops = data["ops"][:, washout:].ravel()
    digit = (ops == ADD) | (ops == SUB)
    adding = ops[digit] == ADD
    a, b = [data[key][:, washout:].ravel()[digit] for key in ("a", "b")]
    # Both counterfactual transitions are supervised for the same physical event.
    zero = a + np.where(adding, b, -b)
    one = zero + np.where(adding, 1, -1)
    labels = np.column_stack((zero & 1, np.where(adding, zero >= 2, zero < 0),
                              one & 1, np.where(adding, one >= 2, one < 0)))
    return delta[digit], current[digit], labels, np.ones_like(labels)


def rank(mixed):
    rows = mixed["arithmetic"].values()
    exact = [row["exact_word"]["accuracy"] for row in rows]
    digits = [row["result_bits"]["accuracy"] for row in rows]
    flags = [row["flag_bits"]["accuracy"] for row in rows]
    return (-min(exact), -float(np.mean(exact)), -float(np.mean([*digits, *flags])))


def check_logic(model, data, reference):
    washout = model.reservoir.config.washout
    scores = {}
    for name in reference:
        entry = data[name]
        scores[name] = score(entry, model.batch_scores(entry["features"], entry["ops"])[:, washout:], washout)
        if scores[name] != reference[name]:
            raise ValueError(f"Frozen logic or common physics changed on profile {name}")
    return scores


def train(config, output, observed=None):
    output.mkdir(parents=True, exist_ok=False)
    initial, legacy = resources(config)
    reservoir, washout = initial.reservoir, initial.reservoir.config.washout
    training, validation = (observed if observed is not None else
                            (cohorts(reservoir, config, "train"), cohorts(reservoir, config, "validation")))
    inputs = training_rows(training["mixed"], washout)
    reference = independent_reference(legacy, config, validation, "validation")
    data = validation["mixed"]
    x, z = (stream_deltas(data["features"]).reshape(-1, reservoir.zones),
            data["features"].reshape(-1, reservoir.zones))
    meta = {**identity(config), "initial": initial.fingerprint, "legacy": legacy.fingerprint}
    probe = TransitionModel(reservoir, TransitionHead.warm_start(initial.head), meta, legacy.head, legacy.mode)
    same_logic = check_logic(probe, validation, reference)
    mixed_logic = probe.logic_scores(x, z).reshape(data["ops"].shape)
    learning = config["learning"]
    best, histories, winners = None, {}, {}
    for mode in MODES:
        histories[mode] = []
        for seed in learning["seeds"]:
            start = time.monotonic()
            starter = (TransitionHead.warm_start(initial.head) if mode == "warm" else
                       initialize(*inputs[:2], np.random.default_rng(seed), TransitionHead))
            seed_best = None
            for epoch, head in fit_epochs(*inputs, learning, seed, initial=starter):
                model = TransitionModel(reservoir, head, {**meta, "mode": mode, "seed": seed, "epoch": epoch},
                                        legacy.head, legacy.mode)
                tables = head.scores(x, z).reshape(*data["ops"].shape, 4)
                predictions = rollout(data["ops"], mixed_logic, tables)
                mixed = score(data, predictions[:, washout:], washout)
                order = rank(mixed)
                entry = {"mode": mode, "seed": seed, "epoch": epoch, "mixed": mixed, "order": list(order)}
                histories[mode].append(entry)
                if seed_best is None or order < tuple(seed_best["order"]):
                    seed_best = entry
                if best is None or order < tuple(best["order"]):
                    best = {**entry, "fingerprint": model.fingerprint}
                    atomic(output / "model.json", model.to_payload())
            winners[f"{mode}-{seed}"] = {**seed_best, "seconds": time.monotonic() - start}
            exact = seed_best["mixed"]["arithmetic"]
            print(mode, seed, seed_best["epoch"], *(f"{exact[op]['exact_word']['accuracy']:.2%}"
                                                  for op in ("add", "sub")), flush=True)
    chosen = Model.load(output / "model.json")
    replay = verify_stream(chosen, config, data)
    atomic(output / "history.json", histories, envelope=True)
    atomic(output / "validation.json", {**meta, "logic": same_logic, "best": best, "by_seed": winners,
                                         "training_events": len(inputs[0]), "replay": replay}, envelope=True)


def verify_stream(model, config, data):
    ids = tuple(int(sid) for sid in data["streams"][:2])
    count, seed = data["ops"].shape[1], model.reservoir.config.physics.seed
    pairs = split_pairs(config["pair_seed"])["validation"]
    programs = [program("mixed", seed, sid, count, pairs) for sid in ids]
    live = model.session(ids)
    resume = None
    observed = []
    for step in range(count):
        instructions = commands(programs, step)
        output = live.step(instructions)
        np.testing.assert_array_equal([row.features for row in output], data["features"][:len(ids), step])
        raw = [(row.score, row.flag_score) for row in output]
        observed.append(raw)
        if resume is not None:
            assert raw == [(row.score, row.flag_score) for row in resume.step(instructions)]
        # Include a nonzero carry/borrow in the saved interpreter state.
        if resume is None and step >= count//3 and live.incoming.any():
            resume = type(live).restore(model, json.loads(json.dumps(live.snapshot())))
    assert resume is not None and resume.snapshot() == live.snapshot()
    batch = model.batch_scores(data["features"][:len(ids)], data["ops"][:len(ids)])
    np.testing.assert_allclose(np.array(observed).transpose(1, 0, 2), batch, atol=1e-12, rtol=0)
    return {"streams": list(ids), "events": count, "clock": live.physical.clock,
            "resume_exact": True, "saved_nonzero_incoming": True}


def sweep(model, config):
    """One new mixed prefix and physical noise stream per possible 4-bit input."""
    prefix_events = config["intervention"]["prefix_events"]
    spec = config["confirmation"]
    if spec["programs_per_op"] != 256:
        raise ValueError("The 4-bit sweep must contain all 256 ordered pairs")
    seed = model.reservoir.config.physics.seed
    results = {}
    for index, op in enumerate(("add", "sub")):
        first = spec["first_stream"] + index*256
        records = []
        for start in range(0, 256, config["streams_per_job"]):
            pairs = [divmod(i, 16) for i in range(start, min(start + config["streams_per_job"], 256))]
            ids = tuple(range(first + start, first + start + len(pairs)))
            live = model.session(ids)
            prefix = [program("extended", seed, sid, prefix_events) for sid in ids]
            for step in range(prefix_events):
                live.step(commands(prefix, step))
            words = [word_steps(op, a, b, 4) for a, b in pairs]
            raw = [live.step(list(step)) for step in zip(*words)]
            for j, (a, b) in enumerate(pairs):
                low = sum(row[j].bit << i for i, row in enumerate(raw[1:]))
                records.append({"a": a, "b": b, "stream": ids[j], "low": low, "flag": raw[-1][j].flag})
        errors = []
        for row in records:
            a, b = row["a"], row["b"]
            expected = a + b if op == "add" else a - b
            if (row["low"], row["flag"]) != (expected & 15, int(expected < 0 or expected >= 16)):
                errors.append(row)
        results[op] = {"accuracy": 1 - len(errors)/256, "n": 256, "errors": errors, "predictions": records}
        print("all pairs", op, "errors", len(errors), flush=True)
    return results


def compare(config, trained, output):
    output.mkdir(parents=True, exist_ok=False)
    initial, legacy = resources(config)
    model = Model.load(trained / "model.json")
    validation = load(trained / "validation.json")
    meta = {**identity(config), "initial": initial.fingerprint, "legacy": legacy.fingerprint}
    if any(validation[k] != value for k, value in meta.items()) or validation["best"]["fingerprint"] != model.fingerprint:
        raise ValueError("The candidate and validation record do not match this run")
    if not validation["replay"]["resume_exact"]:
        raise ValueError("The selected checkpoint has no verified replay")
    atomic(output / "selection.json", validation, envelope=True)
    atomic(output / "test.started.json", {"selection_hash": fingerprint(validation)}, envelope=True)
    observations = output / "observations"
    observations.mkdir()
    data = cohorts(model.reservoir, config, "test", observations)
    source_folder = output / "legacy_observations"
    source_folder.mkdir()
    reference = independent_reference(legacy, config, data, "test", source_folder)
    scores = check_logic(model, data, reference)
    mixed = data["mixed"]
    washout = model.reservoir.config.washout
    predictions = model.batch_scores(mixed["features"], mixed["ops"])
    scores["mixed"] = score(mixed, predictions[:, washout:], washout)
    np.save(output / "mixed_predictions.npy", predictions, allow_pickle=False)
    control = evaluate(initial, data)
    probes, detail = intervention(model, config)
    all_pairs = sweep(model, config)
    drops = {name: reference[name]["logic"]["accuracy"] - scores[name]["logic"]["accuracy"] for name in ("A", "B")}
    passed = all(drop <= config["logic_drop_limit"] for drop in drops.values()) and all(
        row["exact_word"]["accuracy"] >= config["exact_word_target"] for row in scores["mixed"]["arithmetic"].values())
    result = {**meta, "selection_hash": fingerprint(validation), "fingerprint": model.fingerprint,
              "reference": reference, "serial_control": control, "scores": scores, "logic_drop": drops,
              "intervention": probes, "all_pairs": all_pairs, "gate_passed": passed}
    atomic(output / "result.json", result, envelope=True)
    atomic(output / "intervention.json", detail, envelope=True)
    atomic(output / "model.json", model.to_payload())
    exact = scores["mixed"]["arithmetic"]
    report = (f"**Gate {'PASS' if passed else 'MISS'}**\n\n"
              f"Add {exact['add']['exact_word']['accuracy']:.2%}, sub {exact['sub']['exact_word']['accuracy']:.2%}, "
              f"A {scores['A']['logic']['accuracy']:.2%}, B {scores['B']['logic']['accuracy']:.2%}.\n")
    print(report, flush=True)
    (output / "summary.md").write_text(report)


def audit(config, trained, comparison):
    initial, legacy = resources(config)
    selection = load(comparison / "selection.json")
    validation = load(trained / "validation.json")
    history = load(trained / "history.json")
    result = load(comparison / "result.json")
    assert selection == validation
    assert result["selection_hash"] == fingerprint(selection)
    assert result["config_hash"] == fingerprint(config)
    assert result["initial"] == initial.fingerprint and result["legacy"] == legacy.fingerprint
    model = Model.load(comparison / "model.json")
    assert model.fingerprint == result["fingerprint"] == selection["best"]["fingerprint"]
    records = [record for mode in MODES for record in history[mode]]
    assert len(records) == len(MODES) * len(config["learning"]["seeds"]) * config["learning"]["epochs"]
    assert all(tuple(record["order"]) == rank(record["mixed"]) for record in records)
    best = min(records, key=lambda record: rank(record["mixed"]))
    assert best == {key: selection["best"][key] for key in best}
    washout = model.reservoir.config.washout
    observations, references = {}, {}
    for name, (start, count) in config["splits"]["test"].items():
        for folder, records in (("observations", observations), ("legacy_observations", references)):
            if folder == "legacy_observations" and name == "mixed":
                continue
            with np.load(comparison / folder / f"{name}.npz", allow_pickle=False) as stored:
                records[name] = dict(stored)
            np.testing.assert_array_equal(records[name]["streams"], np.arange(start, start+count))
    for name, data in references.items():
        for key in ("streams", "ops", "targets"):
            np.testing.assert_array_equal(data[key], observations[name][key])
        legacy_scores = legacy.scores(*rows(data, washout))[:, 0]
        assert score(data, np.column_stack((legacy_scores, np.zeros_like(legacy_scores))), washout) == result["reference"][name]
    actual = check_logic(model, observations, result["reference"])
    mixed = observations["mixed"]
    predictions = model.batch_scores(mixed["features"], mixed["ops"])
    expected = np.load(comparison / "mixed_predictions.npy", allow_pickle=False)
    np.testing.assert_allclose(predictions, expected, atol=1e-12, rtol=0)
    actual["mixed"] = score(mixed, predictions[:, washout:], washout)
    assert actual == result["scores"] and evaluate(initial, observations) == result["serial_control"]
    print("Validation selection and all stored test scores reproduced", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "test", "audit"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = settings(args.config)
    stream = config["confirmation"]["first_stream"]
    sweep_ids = set(range(stream, stream + 2 * config["confirmation"]["programs_per_op"]))
    spec = config["intervention"]
    other = [split for group in config["splits"].values() for split in group.values()]
    other.append((spec["first_stream"], 4*spec["streams_per_pair"]))
    if any(sweep_ids.intersection(range(start, start+size)) for start, size in other):
        raise ValueError("Exhaustive confirmation stream IDs must be disjoint")
    if args.command == "train":
        train(config, args.output)
    elif args.command == "test" and args.trained is not None:
        compare(config, args.trained, args.output)
    elif args.command == "audit" and args.trained is not None:
        audit(config, args.trained, args.output)
    else:
        parser.error("test and audit require --trained")


if __name__ == "__main__":
    main()
