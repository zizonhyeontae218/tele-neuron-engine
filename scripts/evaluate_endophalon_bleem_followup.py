"""Run the frozen A/B unification and 144/432-node Bleem comparisons."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon4.training import atomic, load
from tele_neuron.endophalon_bleem.readout import MLPReadout
from tele_neuron.endophalon_bleem.runtime import BleemModel
from tele_neuron.endophalon_bleem.training import epochs
from tele_neuron.endophalon_bleem_followup.experiment import collect, instructions, metrics, program, rows
from tele_neuron.endophalon_bleem_followup.runtime import FollowupModel, FollowupReservoir, fingerprint

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/endophalon_bleem/followup.json"


def rates(config, model, split, *, keep=None):
    report, observed = {}, {}
    reservoir = model.reservoir
    for profile, spec in config["splits"][split].items():
        started = time.monotonic()
        data = collect(reservoir, profile, spec, config, shared=True,
                       extended=reservoir.new_opcode_point is not None)
        report[profile] = metrics(model.head, rows(data, reservoir.config.washout, relative=True),
                                  config["memory_ops"])
        observed[profile] = data
        if keep is not None:
            np.savez_compressed(keep / f"{profile}.npz", **data)
        print(split, profile, reservoir.network.nodes, round(time.monotonic()-started, 2), flush=True)
    return report, observed


def old_scores(config, split, *, keep=None):
    counters = {}
    for level, path in config["baselines"].items():
        if level not in config["splits"][split]:
            continue
        module = Module.load(ROOT / path)
        data = collect(module, level, config["splits"][split][level], config, shared=False)
        counters[level] = metrics(module.head, rows(data, module.config.washout, relative=False),
                                  config["memory_ops"])
        if keep is not None:
            np.savez_compressed(keep / f"{level}.npz", **data)
    return counters


def preservation(config, scores, baseline):
    drops = {level: old["accuracy"] - scores[level]["accuracy"] for level, old in baseline.items()}
    return {"drop": drops, "passed": all(drop <= config["max_accuracy_drop"] for drop in drops.values())}


def order(config, scores, baseline, primary):
    gate = preservation(config, scores, baseline)
    worst = max(0, max(gate["drop"].values()) - config["max_accuracy_drop"])
    return not gate["passed"], worst, -primary, -scores["legacy"]["memory"], -scores["legacy"]["accuracy"]


def freeze(folder, selection, config):
    atomic(folder / "selection.json", selection, envelope=True)
    with (folder / "test.started.json").open("x") as handle:
        json.dump({"selection": fingerprint(selection), "config": fingerprint(config)}, handle)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def stable_replay(model, data, profile):
    seed = model.reservoir.config.physics.seed
    sid = int(data["streams"][0])
    count = model.reservoir.config.stream.pulses
    sample = program(profile, seed, sid, count)
    current = model.session((sid,))
    resumed = None
    for event in range(count):
        inputs = instructions([sample], event, shared=True,
                              extended=model.reservoir.new_opcode_point is not None)
        live = current.step(inputs)[0]
        np.testing.assert_array_equal(live.features, data["features"][0, event])
        if resumed:
            restore = resumed.step(inputs)[0]
            if (live.score, live.output) != (restore.score, restore.output):
                raise ValueError("Resumed prediction differs")
        if event + 1 == count // 2:
            resumed = type(current).restore(model, json.loads(json.dumps(current.snapshot())))
    if current.snapshot() != resumed.snapshot():
        raise ValueError("Resumed state differs")
    return True


def save_and_verify(folder, label, model, data, profile):
    path = folder / f"{label}.json"
    atomic(path, model.to_payload())
    reloaded = FollowupModel.load(path)
    if reloaded.fingerprint != model.fingerprint:
        raise ValueError("Reloaded model is different")
    return stable_replay(reloaded, data, profile)


def unify(config, folder):
    folder.mkdir(parents=True, exist_ok=False)
    base_validation = old_scores(config, "unified_validation")
    models, validation, replay = {}, {}, {}
    for name, path in config["unified_sources"].items():
        native = BleemModel.load(ROOT / path)
        reservoir = FollowupReservoir(native.reservoir.raw, native.reservoir.config.lattice, None)
        model = FollowupModel(reservoir, native.head, {"experiment": "unified", "source": native.fingerprint})
        metrics_by_profile, observed = rates(config, model, "unified_validation")
        validation[name] = metrics_by_profile
        replay[name] = save_and_verify(folder, name, model, observed["legacy"], "legacy")
        models[name] = model
    chosen = min(models, key=lambda name: order(config, validation[name], base_validation,
                                               validation[name]["legacy"]["accuracy"]))
    selection = {"model": chosen, "fingerprints": {name: m.fingerprint for name, m in models.items()},
                 "validation": validation, "baseline": base_validation, "resume": replay}
    freeze(folder, selection, config)
    ref = folder / "baseline_observations"
    ref.mkdir()
    base_test = old_scores(config, "unified_test", keep=ref)
    results = {}
    # Only the validation-selected unified model is scored on final test streams.
    candidate = folder / "selected_observations"
    candidate.mkdir()
    values, _ = rates(config, models[chosen], "unified_test", keep=candidate)
    results[chosen] = {"scores": values, "gate": preservation(config, values, base_test)}
    result = {"selection": selection, "baseline_test": base_test, "test": results}
    atomic(folder / "result.json", result, envelope=True)
    return result


def score_profiles(config, head, rows_by_profile):
    return {profile: metrics(head, values, config["memory_ops"]) for profile, values in rows_by_profile.items()}


def fit(config, train, validation, baseline):
    starts = time.monotonic()
    history = []
    best, chosen, head = None, None, None
    for seed in config["readout"]["seed"]:
        for epoch, candidate in epochs(train[0], train[1], config["readout"], seed):
            values = score_profiles(config, candidate, validation)
            key = order(config, values, baseline, values["extended"]["new_ops"]["accuracy"])
            history.append({"seed": seed, "epoch": epoch, "scores": values})
            if best is None or key < best:
                best, chosen = key, history[-1]
                head = candidate.to_payload()
    return MLPReadout.from_payload(head), {
        **chosen, "seconds": time.monotonic() - starts, "history": history,
    }


def training_data(config, reservoir):
    blocks = []
    for profile, spec in config["splits"]["expanded_train"].items():
        observation = collect(reservoir, profile, spec, config, shared=True, extended=True)
        blocks.append(rows(observation, reservoir.config.washout, relative=True))
    return tuple(np.concatenate(items) for items in zip(*blocks))


def expand(config, folder, unified_folder):
    folder.mkdir(parents=True, exist_ok=False)
    unified = load(unified_folder / "result.json")
    previous = FollowupModel.load(unified_folder / f"{unified['selection']['model']}.json")
    if previous.fingerprint != unified["selection"]["fingerprints"][unified["selection"]["model"]]:
        raise ValueError("The unified source checkpoint changed")
    base_validation = old_scores(config, "expanded_validation")
    models, validation, replay = {}, {}, {}
    for name, lattice in config["lattices"].items():
        reservoir = FollowupReservoir(previous.reservoir.physical_config, lattice, config["new_opcode_point"])
        train = training_data(config, reservoir)
        val_observed = {profile: collect(reservoir, profile, spec, config, shared=True, extended=True)
                        for profile, spec in config["splits"]["expanded_validation"].items()}
        val = {profile: rows(data, reservoir.config.washout, relative=True)
               for profile, data in val_observed.items()}
        head, info = fit(config, train, val, base_validation)
        model = FollowupModel(reservoir, head, {
            "experiment": "expanded", "unified_source": previous.fingerprint, "config": fingerprint(config),
            "seed": info["seed"], "epoch": info["epoch"],
        })
        replay[name] = save_and_verify(folder, name, model, val_observed["extended"], "extended")
        models[name], validation[name] = model, info
        print(name, "fitted", info["seed"], "at epoch", info["epoch"], flush=True)
    winner = min(models, key=lambda name: order(
        config, validation[name]["scores"], base_validation,
        validation[name]["scores"]["extended"]["new_ops"]["accuracy"],
    ))
    selection = {"model": winner, "unified_source": previous.fingerprint, "validation": validation,
                 "baseline": base_validation, "resume": replay,
                 "fingerprints": {name: model.fingerprint for name, model in models.items()}}
    freeze(folder, selection, config)
    ref = folder / "baseline_observations"
    ref.mkdir()
    base_test = old_scores(config, "expanded_test", keep=ref)
    results = {}
    for name, model in models.items():
        observed = folder / f"{name}_observations"
        observed.mkdir()
        scores, _ = rates(config, model, "expanded_test", keep=observed)
        results[name] = {"scores": scores, "gate": preservation(config, scores, base_test)}
    result = {"selection": selection, "baseline_test": base_test, "test": results}
    atomic(folder / "result.json", result, envelope=True)
    return result


def summary(stage, report):
    def pct(rate):
        return f"{rate * 100:.2f}%"

    body = [f"## Bleem {stage}", "", f"Validation-selected model: `{report['selection']['model']}`", "",
            "| Model | A standalone | B standalone | Mixed A/B | Extended 16 | New operations | A/B gate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    baseline = report["baseline_test"]
    body.append(f"| Published independent | {pct(baseline['A']['accuracy'])} | "
                f"{pct(baseline['B']['accuracy'])} | — | — | — | reference |")
    for name, result in report["test"].items():
        rows_by_profile = result["scores"]
        fields = [pct(rows_by_profile[profile]["accuracy"]) for profile in ("A", "B", "legacy")]
        extended = rows_by_profile.get("extended")
        fields += [pct(extended["accuracy"]), pct(extended["new_ops"]["accuracy"])] if extended else ["—", "—"]
        fields += ["pass" if result["gate"]["passed"] else "miss"]
        body.append("| " + " | ".join([name, *fields]) + " |")
    return "\n".join(body) + "\n"


def run(config, output, stage):
    split_ids = set()
    for groups in config["splits"].values():
        for first, count in groups.values():
            current = set(range(first, first + count))
            if count < 1 or split_ids.intersection(current):
                raise ValueError("Empty or overlapping experiment split")
            split_ids.update(current)
    if stage == "unify":
        atomic(output / "provenance.json", {
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "action_run": os.environ.get("GITHUB_RUN_ID"),
            "config": config, "config_sha256": fingerprint(config), "numpy": np.__version__,
        })
        result = unify(config, output / "unified")
    else:
        result = expand(config, output / "expanded", output / "unified")
    report = summary(stage, result)
    (output / f"{stage}.md").write_text(report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("unify", "expand"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(json.loads(args.config.read_text()), args.output, args.stage)


if __name__ == "__main__":
    main()
