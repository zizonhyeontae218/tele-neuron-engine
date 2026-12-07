"""Fit the three controlled Endophalon 5 serial-arithmetic candidates."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from tele_neuron.endophalon4.training import atomic, load
from tele_neuron.endophalon_bleem.runtime import stream_deltas
from tele_neuron.endophalon_bleem_followup.experiment import collect as reference_collect
from tele_neuron.endophalon_bleem_followup.runtime import fingerprint
from tele_neuron.endophalon_bleep2_redesign.runtime import RedesignModel
from tele_neuron.endophalon5.experiment import (
    PROBES, collect, commands, fit_data, program, rows, score, split_pairs, trim_zones,
)
from tele_neuron.endophalon5.head import fit_epochs, shapes
from tele_neuron.endophalon5.isa import word_steps, word_targets
from tele_neuron.endophalon5.physical import Reservoir
from tele_neuron.endophalon5.runtime import Interpreter, Model

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/endophalon5/serial.json"
GROUPS = {"woven_bridge": ("base32", "base48"), "modular": ("modular48",)}


def settings(path):
    config = json.loads(path.read_text())
    seen = set()
    for group in config["splits"].values():
        for first, count in group.values():
            ids = set(range(first, first + count))
            if not ids or seen.intersection(ids):
                raise ValueError("Training, validation and test streams must be disjoint")
            seen.update(ids)
    start = config["intervention"]["first_stream"]
    count = config["intervention"]["streams_per_pair"] * 4
    if count < 4 or seen.intersection(range(start, start + count)):
        raise ValueError("Intervention stream namespace overlaps another split")
    return config


def identity(config):
    revision = os.environ.get("GITHUB_SHA") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return {"revision": revision, "config_hash": fingerprint(config), "run": os.environ.get("GITHUB_RUN_ID")}


def cohorts(reservoir, config, stage, folder=None):
    result = {}
    for group, spec in config["splits"][stage].items():
        start = time.monotonic()
        value = collect(reservoir, group, spec, config, stage)
        result[group] = value
        if folder is not None:
            np.savez_compressed(folder / f"{group}.npz", **value)
        print(stage, reservoir.profile, group, spec[1], round(time.monotonic() - start, 2), flush=True)
    return result


def independent_reference(model, config, data, stage, folder=None):
    washout = model.reservoir.config.washout
    result = {}
    for name, spec in config["splits"][stage].items():
        if name == "mixed":
            continue
        observed = reference_collect(model.reservoir, name, spec, config, shared=True, extended=True)
        for key in ("streams", "ops", "levels"):
            np.testing.assert_array_equal(observed[key], data[name][key])
        np.testing.assert_array_equal(observed["targets"], data[name]["targets"][..., 0])
        observed["targets"] = data[name]["targets"]
        x, z = rows(observed, washout)
        predicted = model.scores(x, z)
        result[name] = score(observed, np.column_stack((predicted, np.zeros_like(predicted))), washout)
        if folder is not None:
            np.savez_compressed(folder / f"{name}.npz", **observed)
    return result


def evaluate(model, data, cached=None):
    washout = model.reservoir.config.washout
    return {profile: score(group, model.head.scores(*(rows(group, washout) if cached is None else cached[profile])),
                           washout) for profile, group in data.items()}


def rank(config, scores, source):
    drop = {name: source[name]["logic"]["accuracy"] - scores[name]["logic"]["accuracy"] for name in ("A", "B")}
    floor = max(0., max(drop.values()) - config["logic_drop_limit"])
    exact = [x["exact_word"]["accuracy"] for x in scores["mixed"]["arithmetic"].values()]
    return (floor > 0., floor, -min(exact), -float(np.mean(exact)), -scores["extended"]["logic"]["accuracy"])


def fit(config, reservoir, train, validation, reference, provenance):
    train_rows = fit_data(train, reservoir.config.washout)
    cached = {profile: rows(data, reservoir.config.washout) for profile, data in validation.items()}
    best, payload, history = None, None, []
    settings = config["learning"]
    start = time.monotonic()
    for seed in settings["seeds"]:
        for epoch, head in fit_epochs(*train_rows, settings, seed):
            model = Model(reservoir, head, {**provenance, "seed": seed, "epoch": epoch})
            scores = evaluate(model, validation, cached)
            item = {"seed": seed, "epoch": epoch, "scores": scores, "order": rank(config, scores, reference)}
            history.append(item)
            if best is None or item["order"] < best["order"]:
                best, payload = item, model.to_payload()
        print("trained", provenance["variant"], seed, epoch, "epochs", flush=True)
    parameters = sum(int(np.prod(shape)) for shape in shapes(reservoir.zones).values())
    return payload, {**best, "parameters": parameters, "training_events": len(train_rows[0]),
                     "optimizer_seconds": time.monotonic() - start}, history


def verify_stream(model, config, data):
    ids = tuple(int(sid) for sid in data["streams"][:2])
    events, seed = model.reservoir.config.stream.pulses, model.reservoir.config.physics.seed
    pairs = split_pairs(config["pair_seed"])["validation"]
    seq = [program("mixed", seed, sid, events, pairs) for sid in ids]
    live = model.session(ids)
    resume = None
    raw = []
    for i in range(events):
        command = commands(seq, i)
        observed = live.step(command)
        np.testing.assert_array_equal([row.features for row in observed], data["features"][:len(ids), i])
        measurements = [(row.score, row.flag_score) for row in observed]
        raw.append(measurements)
        if resume is not None:
            restored = resume.step(command)
            assert measurements == [(row.score, row.flag_score) for row in restored]
        if i == events // 2 - 1:
            resume = Interpreter.restore(model, json.loads(json.dumps(live.snapshot())))
    assert resume.snapshot() == live.snapshot()
    z = data["features"][:len(ids)]
    scores = model.head.scores(stream_deltas(z).reshape(-1, model.reservoir.zones),
                               z.reshape(-1, model.reservoir.zones)).reshape(len(ids), events, 2)
    np.testing.assert_allclose(scores, np.array(raw).transpose(1, 0, 2), atol=1e-12, rtol=0)
    return {"streams": list(ids), "events": events, "clock": live.physical.clock, "resume_exact": True}


def train(config, profile, output):
    output.mkdir(parents=True, exist_ok=False)
    source = RedesignModel.load(ROOT / config["source_model"])
    raw = source.reservoir.to_payload()
    expanded = Reservoir(raw, profile, 48)
    training = cohorts(expanded, config, "train")
    validation = cohorts(expanded, config, "validation")
    original = independent_reference(source, config, validation, "validation")
    records = {}
    for variant in GROUPS[profile]:
        mode, zones = config["variants"][variant]
        reservoir = Reservoir(raw, mode, zones)
        fit_set = {name: trim_zones(data, zones) for name, data in training.items()}
        validation_set = {name: trim_zones(data, zones) for name, data in validation.items()}
        provenance = {**identity(config), "variant": variant, "source_model": source.fingerprint}
        payload, entry, history = fit(config, reservoir, fit_set, validation_set, original, provenance)
        path = output / f"{variant}.json"
        atomic(path, payload)
        model = Model.load(path)
        records[variant] = {**entry, "fingerprint": model.fingerprint,
                            "replay": verify_stream(model, config, validation_set["mixed"])}
        atomic(output / f"{variant}_history.json", history, envelope=True)
    atomic(output / "validation.json", {**identity(config), "reference": original,
                                        "reference_model": source.fingerprint, "candidates": records}, envelope=True)


def intervention(model, config):
    spec = config["intervention"]
    count = spec["streams_per_pair"]
    every = []
    reports = {}
    trial = 0
    for op, combos in PROBES.items():
        for index in (0, 2):
            alternatives = combos[index:index+2]
            ids = tuple(range(spec["first_stream"] + trial*count, spec["first_stream"] + (trial+1)*count))
            trial += 1
            shared = model.session(ids)
            programs = [program("extended", model.reservoir.config.physics.seed, sid,
                                spec["prefix_events"]) for sid in ids]
            for i in range(spec["prefix_events"]):
                shared.step(commands(programs, i))
            snapshot = shared.snapshot()
            truth, probabilities = [], []
            a_steps, b_steps = [word_steps(op, a, b, 4) for a, b in alternatives]
            assert a_steps[-1] == b_steps[-1] and a_steps[2:] == b_steps[2:]
            for steps in (a_steps, b_steps):
                branch = type(shared).restore(model, snapshot)
                for command in steps:
                    observed = branch.step([command]*count)
                truth.append(word_targets(steps)[-1, :2].tolist())
                probabilities.append([[row.score, row.flag_score] for row in observed])
            raw = np.array(probabilities)
            expected = np.array(truth)
            changes = expected[0] != expected[1]
            correct = (raw >= .5) == expected[:, None, :]
            reports[f"{op}_{index//2}"] = {
                "operands": alternatives, "programs": count, "last_bit_or_flag_changes": changes.tolist(),
                "both_last_outputs": float(correct.all(axis=(0, 2)).mean()),
                "changed_channels_both_correct": float(correct[..., changes].all(axis=(0, 2)).mean()),
            }
            every.append({"key": f"{op}_{index//2}", "targets": truth, "scores": probabilities, "streams": list(ids)})
    return reports, every


def test(config, runs, output):
    output.mkdir(parents=True, exist_ok=False)
    source = RedesignModel.load(ROOT / config["source_model"])
    validation, checkpoints = {}, {}
    for name, modes in GROUPS.items():
        folder = runs / name
        record = load(folder / "validation.json")
        assert all(record[k] == v for k, v in identity(config).items())
        assert record["reference_model"] == source.fingerprint
        for variant in modes:
            model = Model.load(folder / f"{variant}.json")
            item = record["candidates"][variant]
            assert item["fingerprint"] == model.fingerprint and item["replay"]["resume_exact"]
            validation[variant] = {**item, "reference": record["reference"]}
            checkpoints[variant] = model
    chosen = min(validation, key=lambda v: rank(config, validation[v]["scores"], validation[v]["reference"]))
    selection = {**identity(config), "chosen": chosen, "validation": validation, "source": source.fingerprint}
    atomic(output / "selection.json", selection, envelope=True)
    with (output / "test.started.json").open("x") as marker:
        json.dump({"selection_hash": fingerprint(selection)}, marker)
        marker.write("\n")
        marker.flush()
        os.fsync(marker.fileno())

    grouped = {}
    for profile, mode in (("woven_bridge", "base48"), ("modular", "modular48")):
        observed = output / f"{profile}_data"
        observed.mkdir()
        grouped[profile] = cohorts(checkpoints[mode].reservoir, config, "test", observed)
    ref_folder = output / "source_data"
    ref_folder.mkdir()
    original = independent_reference(source, config, grouped["woven_bridge"], "test", ref_folder)
    for group, data in grouped["modular"].items():
        for k in data:
            if k != "features":
                np.testing.assert_array_equal(data[k], grouped["woven_bridge"][group][k])

    results = {}
    for variant, model in checkpoints.items():
        raw = grouped[model.reservoir.profile]
        data = {group: trim_zones(value, model.reservoir.zones) for group, value in raw.items()}
        scored = evaluate(model, data)
        drop = {key: original[key]["logic"]["accuracy"] - scored[key]["logic"]["accuracy"] for key in ("A", "B")}
        probes, detail = intervention(model, config)
        results[variant] = {
            "scores": scored, "logic_drop": drop, "logic_gate": max(drop.values()) <= config["logic_drop_limit"],
            "arithmetic_gate": all(row["exact_word"]["accuracy"] >= config["exact_word_target"]
                                   for row in scored["mixed"]["arithmetic"].values()),
            "interventions": probes, "fingerprint": model.fingerprint,
        }
        atomic(output / f"{variant}.json", model.to_payload())
        atomic(output / f"{variant}_interventions.json", detail, envelope=True)
    result = {**identity(config), "selection_hash": fingerprint(selection), "chosen": chosen,
              "reference": original, "results": results}
    atomic(output / "result.json", result, envelope=True)
    report = ["## Endophalon 5 serial arithmetic", "", f"Validation-selected: `{chosen}`", "",
              "| Model | Add exact | Sub exact | Mixed logic | Existing 16 | A/B preserved | Arithmetic gate |",
              "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for variant, info in results.items():
        scores = info["scores"]
        values = [scores["mixed"]["arithmetic"][op]["exact_word"]["accuracy"] for op in ("add", "sub")]
        values += [scores[name]["logic"]["accuracy"] for name in ("mixed", "extended")]
        report.append("| " + " | ".join((variant, *(f"{v:.2%}" for v in values),
                                         "pass" if info["logic_gate"] else "miss",
                                         "pass" if info["arithmetic_gate"] else "miss")) + " |")
    summary = "\n".join(report) + "\n"
    print(summary, flush=True)
    (output / "summary.md").write_text(summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("train", "test"))
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--profile", choices=GROUPS)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cfg = settings(args.config)
    if args.command == "train" and args.profile:
        train(cfg, args.profile, args.output)
    elif args.command == "test" and args.runs:
        test(cfg, args.runs, args.output)
    else:
        ap.error("train requires --profile and test requires --runs")


if __name__ == "__main__":
    main()
