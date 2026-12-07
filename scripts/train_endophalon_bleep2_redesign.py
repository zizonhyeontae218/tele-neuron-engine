"""Train redesigned Bleep2 candidates and compare with the frozen original models."""

import argparse
from pathlib import Path
import time

import numpy as np

from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon4.training import atomic, load
from tele_neuron.endophalon_bleem_followup.runtime import fingerprint
from tele_neuron.endophalon_bleep2.experiment import LAG_OPS, causal_metrics, ordinary_rows, paired_observations, score, training_rows
from tele_neuron.endophalon_bleep2.runtime import Bleep2Model, head_inputs
from tele_neuron.endophalon_bleep2_redesign.head import SHAPES, fit_epochs
from tele_neuron.endophalon_bleep2_redesign.physical import PROFILES, RedesignReservoir
from tele_neuron.endophalon_bleep2_redesign.runtime import RedesignModel
from train_endophalon_bleep2 import (
    ROOT, baseline, cohorts, compare_arrays, evaluate, file_hash, freeze_test,
    hashed_record, lag_ci, legacy_gate, ordering, read_config, sample_weights, scores_ci, verify_streaming,
)

DEFAULT = ROOT / "configs/endophalon_bleep2_redesign/experiment.json"
ORIGINAL = ROOT / "configs/endophalon_bleep2/experiment.json"


def budget(config):
    original = read_config(ORIGINAL)
    learn = config["learning"]
    for key in ("batch_size", "epochs", "seeds"):
        if learn[key] != original["learning"][key]:
            raise ValueError("The fitting budget or seeds differ from original Bleep2")
    if (config["splits"]["train"] != original["splits"]["train"]
            or config["interventions"]["train"] != original["interventions"]["train"]):
        raise ValueError("Training programs differ from original Bleep2")
    modes = sum(len(modes) for modes in config["designs"].values())
    if modes != 7 or config["designs"].keys() != PROFILES.keys():
        raise ValueError("Expected seven interpreters across three designs")
    for stage in ("validation", "test"):
        for key, (start, count) in config["splits"][stage].items():
            if start < 93000 or count != original["splits"][stage][key][1]:
                raise ValueError("Validation/test counts must match and stream IDs must be fresh")
    if (config["interventions"]["test"][0] < 93000
            or config["interventions"]["test"][1] != original["interventions"]["test"][1]):
        raise ValueError("Intervention test counts must match and stream IDs must be fresh")
    events = sum(spec[1] for spec in config["splits"]["train"].values()) * 60
    events += config["interventions"]["train"][1] * 8
    updates = (events + learn["batch_size"] - 1) // learn["batch_size"]
    per_interpreter = len(learn["seeds"]) * learn["epochs"]
    return {
        "modes": modes, "per_interpreter_epochs": per_interpreter, "total_epochs": per_interpreter * modes,
        "training_events_per_epoch": events, "updates_per_epoch": updates,
        "total_optimizer_updates": per_interpreter * modes * updates,
        "parameters_per_interpreter": sum(int(np.prod(shape)) for shape in SHAPES.values()),
    }


def fit(config, reservoir, training, validation, old, mode, identity):
    delta, current, targets, ops, intervened = training
    weights = sample_weights(config, ops, intervened)
    inputs = head_inputs(delta, current, mode)
    schedule = {**config["learning"]}
    if mode != "fused":
        schedule["current_drop"] = 0.
    best, history, model = None, [], None
    started = time.monotonic()
    for seed in schedule["seeds"]:
        for epoch, head in fit_epochs(*inputs, targets, weights, intervened, schedule, seed):
            scorer = lambda d, c: head.scores(*head_inputs(d, c, mode))
            scores = {profile: score(scorer, rows, config["memory_ops"])[0]
                      for profile, rows in validation.items()}
            order = ordering(config, scores, old)
            row = {"seed": seed, "epoch": epoch, "scores": scores, "order": order}
            history.append(row)
            if best is None or order < best["order"]:
                best = row
                model = RedesignModel(reservoir, head, {**identity, "seed": seed, "epoch": epoch}, mode).to_payload()
        print("trained", mode, seed, epoch, "epochs", flush=True)
    return model, {**best, "seconds": time.monotonic() - started}, history


def train(config, profile, output):
    output.mkdir(parents=True, exist_ok=False)
    source = Module.load(ROOT / config["physical_source"])
    reservoir = RedesignReservoir(source.raw, profile)
    training = cohorts(config, reservoir, "train")
    validation = cohorts(config, reservoir, "validation")
    old, _ = baseline(config, "validation")
    washout = reservoir.config.washout
    ordinary = tuple(np.concatenate(parts) for parts in zip(*(ordinary_rows(group, washout) for group in training.values())))
    augmented = training_rows(ordinary, paired_observations(reservoir, config, "train"))
    if len(augmented[0]) != budget(config)["training_events_per_epoch"]:
        raise ValueError("Measured training event count differs from budget")
    validation_rows = {group: ordinary_rows(data, washout) for group, data in validation.items()}
    identity = {**hashed_record(config), "profile": profile, "physical_source": source.fingerprint}
    entries = {}
    for mode in config["designs"][profile]:
        payload, best, history = fit(config, reservoir, augmented, validation_rows, old, mode, identity)
        path = output / f"{mode}.json"
        atomic(path, payload)
        model = RedesignModel.load(path)
        entries[mode] = {**best, "fingerprint": model.fingerprint, "sha256": file_hash(path),
                         "verification": verify_streaming(model, validation["legacy"])}
        atomic(output / f"{mode}_history.json", history, envelope=True)
    atomic(output / "validation.json", {
        **identity, "legacy": old, "models": entries, "edges": reservoir.network.edges,
        "zones": reservoir.config.zones, "nodes": reservoir.network.nodes, "budget": budget(config),
    }, envelope=True)


def collect_and_evaluate(config, model, folder):
    folder.mkdir()
    data = cohorts(config, model.reservoir, "test", output=folder)
    paired = paired_observations(model.reservoir, config, "test")
    np.savez_compressed(folder / "interventions.npz", **paired)
    return data, paired


def test(config, runs, output):
    output.mkdir(parents=True, exist_ok=False)
    validation = {name: load(runs / name / "validation.json") for name in config["designs"]}
    identity = hashed_record(config)
    for name, record in validation.items():
        if (record["profile"] != name or any(record[k] != v for k, v in identity.items() if k != "action_attempt")
                or record["budget"] != budget(config)
                or list(record["models"]) != config["designs"][name]):
            raise ValueError("Candidate training provenance differs")
    chosen = min(validation, key=lambda name: ordering(config, validation[name]["models"]["fused"]["scores"],
                                                        validation[name]["legacy"]))
    models = {}
    for mode, details in validation[chosen]["models"].items():
        path = runs / chosen / f"{mode}.json"
        model = RedesignModel.load(path)
        if (model.fingerprint != details["fingerprint"] or file_hash(path) != details["sha256"]
                or not details["verification"]["resume_exact"]):
            raise ValueError("A selected checkpoint differs from validation")
        models[mode] = model
    references = {name: Bleep2Model.load(ROOT / path) for name, path in config["references"].items()}
    selection = {**identity, "profile": chosen, "validation": validation, "budget": budget(config),
                 "selected": {name: model.fingerprint for name, model in models.items()},
                 "references": {name: model.fingerprint for name, model in references.items()}}
    atomic(output / "selection.json", selection, envelope=True)
    freeze_test(output / "test.started.json", {"selection_sha256": fingerprint(selection)})

    old_folder = output / "independent_data"
    old_folder.mkdir()
    old, old_data = baseline(config, "test", old_folder)
    chosen_data, chosen_pairs = collect_and_evaluate(config, models["fused"], output / "chosen_data")
    compare_arrays(chosen_data, old_data)
    reports, hits = {}, {}
    for name, model in {**models, **references}.items():
        if name in models:
            data, pairs = chosen_data, chosen_pairs
            atomic(output / f"{name}.json", model.to_payload())
        else:
            data, pairs = collect_and_evaluate(config, model, output / f"{name}_data")
        compare_arrays(chosen_data, data)
        for key in ("streams", "ops", "targets"):
            np.testing.assert_array_equal(pairs[key], chosen_pairs[key])
        stats, correct = evaluate(config, model.scores, model.reservoir, data)
        reports[name] = {"scores": stats, "legacy_gate": legacy_gate(config, stats, old),
                         "interventions": causal_metrics(model.scores, pairs)}
        hits[name] = correct
    new = hits["fused"]
    intervals = {}
    for name in references:
        intervals[name] = {profile: scores_ci(config, values, hits[name][profile],
                                               len(chosen_data[profile]["streams"]))
                           for profile, values in new.items()}
        intervals[name]["lag2"] = lag_ci(config, new["extended"], hits[name]["extended"], chosen_data["extended"],
                                          models["fused"].reservoir.config.washout)
    result = {"selection_sha256": fingerprint(selection), **identity, "profile": chosen, "budget": budget(config),
              "models": reports, "baseline": old, "paired_vs_original": intervals}
    atomic(output / "result.json", result, envelope=True)
    lines = ["## Redesigned Bleep2 held-out result", "", f"Selected: `{chosen}`", "",
             "| Model | 16 ops | Mixed A/B | recall2 | recall_b2 | A/B gate |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for name, report in reports.items():
        scores = report["scores"]
        values = [scores[group]["accuracy"] for group in ("extended", "legacy")]
        values.extend(scores["extended"]["per_op"][op]["accuracy"] for op in LAG_OPS)
        lines.append("| " + " | ".join((name, *(f"{value:.2%}" for value in values),
                                        "pass" if report["legacy_gate"]["passed"] else "miss")) + " |")
    summary = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "test"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--profile")
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    budget(config)
    if args.command == "train":
        if args.profile not in config["designs"]:
            parser.error("train requires a known physical --profile")
        train(config, args.profile, args.output)
    else:
        if args.runs is None:
            parser.error("test requires --runs")
        test(config, args.runs, args.output)


if __name__ == "__main__":
    main()
