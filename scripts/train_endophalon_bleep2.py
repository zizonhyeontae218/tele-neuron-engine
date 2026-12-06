"""Fit Bleep2 on fixed physical designs, then evaluate the validation choice."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon4.training import atomic, load
from tele_neuron.endophalon_bleem.runtime import stream_deltas
from tele_neuron.endophalon_bleem_followup.experiment import collect, instructions, program
from tele_neuron.endophalon_bleem_followup.runtime import EXTENDED_OPS, FollowupModel, fingerprint
from tele_neuron.endophalon_bleep2.experiment import (
    LAG_OPS, causal_metrics, ordinary_rows, paired_observations, score, training_rows,
)
from tele_neuron.endophalon_bleep2.head import fit_epochs
from tele_neuron.endophalon_bleep2.physical import Bleep2Reservoir
from tele_neuron.endophalon_bleep2.runtime import Bleep2Model, Bleep2Session, head_inputs

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs/endophalon_bleep2/experiment.json"
CONTROL = "coverage_control"


def read_config(path):
    config = json.loads(path.read_text())
    groups = [spec for split in config["splits"].values() for spec in split.values()]
    groups.extend(config["interventions"][name] for name in ("train", "test"))
    seen = set()
    for start, count in groups:
        ids = set(range(start, start + count))
        if not ids or start < 90000 or seen.intersection(ids):
            raise ValueError("Split IDs must be fresh, nonempty and disjoint")
        seen.update(ids)
    if any(config["interventions"][stage][1] < 2 for stage in ("train", "test")):
        raise ValueError("Both lag opcodes must appear in the interventions")
    return config


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def revision():
    action_sha = os.environ.get("GITHUB_SHA")
    return action_sha or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def hashed_record(config):
    return {"revision": revision(), "config_sha256": fingerprint(config), "action_run": os.environ.get("GITHUB_RUN_ID"),
            "action_attempt": os.environ.get("GITHUB_RUN_ATTEMPT")}


def baseline(config, stage, output=None):
    scores, sets = {}, {}
    for profile, path in config["legacy_models"].items():
        model = Module.load(ROOT / path)
        data = collect(model, profile, config["splits"][stage][profile], config, shared=False)
        scorer = lambda delta, current: model.head.scores(current)
        scores[profile], _ = score(scorer, ordinary_rows(data, model.config.washout), config["memory_ops"])
        sets[profile] = data
        if output is not None:
            np.savez_compressed(output / f"{profile}.npz", **data)
    return scores, sets


def cohorts(config, reservoir, stage, *, output=None):
    data = {}
    for profile, spec in config["splits"][stage].items():
        started = time.monotonic()
        data[profile] = collect(reservoir, profile, spec, config, shared=True, extended=True)
        if output is not None:
            np.savez_compressed(output / f"{profile}.npz", **data[profile])
        print(reservoir.network.nodes, stage, profile, spec[1],
              round(time.monotonic() - started, 1), "seconds", flush=True)
    return data


def evaluate(config, scorer, reservoir, data):
    reports, hits = {}, {}
    for profile, group in data.items():
        reports[profile], hits[profile] = score(
            scorer, ordinary_rows(group, reservoir.config.washout), config["memory_ops"]
        )
    return reports, hits


def legacy_gate(config, scores, reference):
    drop = {level: reference[level]["accuracy"] - scores[level]["accuracy"] for level in ("A", "B")}
    return {"drop": drop, "passed": max(drop.values()) <= config["legacy_drop_limit"]}


def lag_mean(result):
    return float(np.mean([result["extended"]["per_op"][op]["accuracy"] for op in LAG_OPS]))


def ordering(config, result, old):
    gate = legacy_gate(config, result, old)
    shortfall = max(0., max(gate["drop"].values()) - config["legacy_drop_limit"])
    return (
        not gate["passed"], shortfall,
        -(.60 * lag_mean(result) + .40 * result["extended"]["accuracy"]),
        -result["legacy"]["accuracy"],
    )


def sample_weights(config, op, interventions):
    settings = config["learning"]
    count = np.bincount(op[~interventions], minlength=len(EXTENDED_OPS))
    if np.any(count == 0):
        raise ValueError("Training omits an opcode")
    weights = (np.mean(count) / count[op]) ** settings["opcode_weight_exponent"]
    long = [EXTENDED_OPS.index(name) for name in config["memory_ops"]]
    weights[np.isin(op, long)] *= settings["long_lag_weight"]
    weights[interventions] *= settings["intervention_weight"]
    return weights / weights.mean()


def fit(config, data, validation, old, mode):
    delta, current, targets, op, intervened = data
    weights = sample_weights(config, op, intervened)
    delta, current = head_inputs(delta, current, mode)
    best_key, best, history = None, None, []
    settings = dict(config["learning"])
    if mode != "fused":
        settings["current_drop"] = 0.0
    started = time.monotonic()
    for seed in settings["seeds"]:
        for epoch, head in fit_epochs(delta, current, targets, weights, settings, seed):
            scorer = lambda d, c: head.scores(*head_inputs(d, c, mode))
            records = {profile: score(scorer, rows, config["memory_ops"])[0]
                       for profile, rows in validation.items()}
            key = ordering(config, records, old)
            history.append({"seed": seed, "epoch": epoch, "order": key, "scores": records})
            if best_key is None or key < best_key:
                best_key = key
                best = {"head": head.to_payload(), "scores": records, "seed": seed, "epoch": epoch}
        print("Fit", mode, "seed", seed, epoch, "epochs", flush=True)
    return best, history, time.monotonic() - started


def verify_streaming(model, validation):
    ids = tuple(int(x) for x in validation["streams"][:2])
    programs = [program("legacy", model.reservoir.config.physics.seed, sid,
                        model.reservoir.config.stream.pulses) for sid in ids]
    live = model.session(ids)
    resumed = None
    observed = [[], []]
    for event in range(model.reservoir.config.stream.pulses):
        command = instructions(programs, event, shared=True, extended=True)
        result = live.step(command)
        np.testing.assert_array_equal([row.features for row in result], validation["features"][:len(ids), event])
        for index, row in enumerate(result):
            observed[index].append(row.score)
        if event == 31:
            resumed = Bleep2Session.restore(model, json.loads(json.dumps(live.snapshot())))
        elif resumed is not None:
            other = resumed.step(command)
            if [(row.score, row.output) for row in result] != [(row.score, row.output) for row in other]:
                raise ValueError("Bleep2 resume changed a prediction")
    if resumed is None or resumed.snapshot() != live.snapshot():
        raise ValueError("Resumed Bleep2 final state differs")
    observations = validation["features"][:len(ids)]
    offline = model.scores(stream_deltas(observations).reshape(-1, 32), observations.reshape(-1, 32))
    np.testing.assert_allclose(offline.reshape(len(ids), -1), observed, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(offline.reshape(len(ids), -1) >= .5, np.asarray(observed) >= .5)
    return {"events": live.physical.events, "clock": live.physical.clock, "streams": list(ids),
            "resume_exact": True, "stream_and_batch_bits_exact": True}


def train(config, profile, output):
    output.mkdir(parents=True, exist_ok=False)
    source = Module.load(ROOT / config["physical_source"])
    reservoir = Bleep2Reservoir(source.raw, config["designs"][profile])
    if reservoir.config.physics.seed != source.config.physics.seed:
        raise ValueError("Physical candidates must share input and noise seed namespaces")
    train_data = cohorts(config, reservoir, "train")
    val_data = cohorts(config, reservoir, "validation")
    old, _ = baseline(config, "validation")
    replay_rows = paired_observations(reservoir, config, "train")
    rows = tuple(np.concatenate(parts) for parts in zip(
        *(ordinary_rows(group, reservoir.config.washout) for group in train_data.values())
    ))
    augmented = training_rows(rows, replay_rows)
    val_rows = {name: ordinary_rows(group, reservoir.config.washout) for name, group in val_data.items()}
    models = {}
    provenance = {**hashed_record(config), "profile": profile, "physical_source": source.fingerprint}
    modes = ("fused",) if profile == CONTROL else ("fused", "relative", "absolute")
    for mode in modes:
        best, history, seconds = fit(config, augmented, val_rows, old, mode)
        head = best.pop("head")
        path = output / f"{mode}.json"
        atomic(path, {"schema": "endophalon-bleep2/v1", "reservoir": reservoir.to_payload(),
                      "head": head, "mode": mode,
                      "provenance": {**provenance, "seed": best["seed"], "epoch": best["epoch"]}})
        model = Bleep2Model.load(path)
        models[mode] = {
            **best, "fingerprint": model.fingerprint, "checkpoint_sha256": file_hash(path),
            "seconds": seconds, "verification": verify_streaming(model, val_data["legacy"]),
        }
        atomic(output / f"{mode}_history.json", history, envelope=True)
    atomic(output / "validation.json", {
        **provenance, "models": models, "legacy": old, "ordinary_events": len(rows[0]),
        "intervention_events": int(augmented[-1].sum()), "nodes": reservoir.network.nodes,
        "zones": reservoir.config.zones,
    }, envelope=True)


def saved_model(folder, mode, entry):
    path = folder / f"{mode}.json"
    model = Bleep2Model.load(path)
    if (model.fingerprint != entry["fingerprint"] or file_hash(path) != entry["checkpoint_sha256"]
            or not entry["verification"]["resume_exact"]):
        raise ValueError("Candidate checkpoint does not match its validated record")
    return model


def compare_arrays(reference, other):
    for name, group in other.items():
        for key in ("streams", "ops", "targets", "levels"):
            np.testing.assert_array_equal(group[key], reference[name][key])


def scores_ci(config, first, second, count):
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    draws = rng.integers(0, count, (config["bootstrap"]["replicates"], count))
    changes = first.reshape(count, -1).mean(axis=1) - second.reshape(count, -1).mean(axis=1)
    return {"delta": float(changes.mean()), "interval95": np.percentile(changes[draws].mean(axis=1), [2.5, 97.5]).tolist()}


def lag_ci(config, first, second, data, washout):
    op = data["ops"][:, washout:]
    count = len(op)
    rng = np.random.default_rng(config["bootstrap"]["seed"])
    samples = rng.integers(0, count, (config["bootstrap"]["replicates"], count))
    changes = first.reshape(op.shape).astype(int) - second.reshape(op.shape).astype(int)
    effects, bootstraps = [], []
    valid = np.ones(len(samples), dtype=bool)
    for name in LAG_OPS:
        mask = op == EXTENDED_OPS.index(name)
        effect_by_stream = (changes * mask).sum(axis=1)
        n = mask.sum(axis=1)
        if not n.sum():
            raise ValueError(f"Missing held-out opcode {name}")
        effects.append(effect_by_stream.sum() / n.sum())
        denominator = n[samples].sum(axis=1)
        valid &= denominator > 0
        bootstraps.append(effect_by_stream[samples].sum(axis=1) / np.maximum(denominator, 1))
    if not valid.any():
        raise ValueError("No lag-2 bootstrap sample covers both opcodes")
    return {"delta": float(np.mean(effects)),
            "interval95": np.percentile(np.mean(bootstraps, axis=0)[valid], [2.5, 97.5]).tolist()}


def freeze_test(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def test(config, runs, output):
    output.mkdir(parents=True, exist_ok=False)
    validation = {name: load(runs / name / "validation.json") for name in config["designs"]}
    expected = hashed_record(config)
    for name, record in validation.items():
        if name != record["profile"] or any(record[k] != value for k, value in expected.items() if k != "action_attempt"):
            raise ValueError("Physical runs belong to another fixed experiment")
    chosen = min((name for name in validation if name != CONTROL),
                 key=lambda name: ordering(config, validation[name]["models"]["fused"]["scores"],
                                           validation[name]["legacy"]))
    models = {
        mode: saved_model(runs / chosen, mode, validation[chosen]["models"][mode])
        for mode in ("fused", "relative", "absolute")
    }
    models[CONTROL] = saved_model(runs / CONTROL, "fused", validation[CONTROL]["models"]["fused"])
    reference = FollowupModel.load(ROOT / config["bleem_reference"])
    selection = {"profile": chosen, "reference": reference.fingerprint, "validation": validation,
                 "checkpoints": {mode: model.fingerprint for mode, model in models.items()}, **expected}
    atomic(output / "selection.json", selection, envelope=True)
    freeze_test(output / "test.started.json", {"selection_sha256": fingerprint(selection)})

    reference_folder = output / "bleem_reference_data"
    reference_folder.mkdir()
    ref_data = cohorts(config, reference.reservoir, "test", output=reference_folder)
    old_folder = output / "independent_data"
    old_folder.mkdir()
    old, old_data = baseline(config, "test", old_folder)
    compare_arrays(ref_data, old_data)
    reference_score = lambda delta, current: reference.head.scores(delta)
    ref_results, ref_hits = evaluate(config, reference_score, reference.reservoir, ref_data)
    interventions = paired_observations(reference.reservoir, config, "test")
    np.savez_compressed(reference_folder / "interventions.npz", **interventions)
    records = {"bleem_reference": {
        "scores": ref_results, "legacy_gate": legacy_gate(config, ref_results, old),
        "interventions": causal_metrics(reference_score, interventions),
    }}
    del ref_data
    heldouts, predictions = {}, {}
    for name, model in models.items():
        data_key = CONTROL if name == CONTROL else "chosen"
        if data_key not in heldouts:
            folder = output / f"{data_key}_data"
            folder.mkdir()
            data = cohorts(config, model.reservoir, "test", output=folder)
            with_data = {}
            for profile in data:
                with np.load(reference_folder / f"{profile}.npz") as source:
                    with_data[profile] = {key: source[key] for key in ("streams", "ops", "targets", "levels")}
            compare_arrays(with_data, data)
            paired = paired_observations(model.reservoir, config, "test")
            for key in ("streams", "ops", "targets"):
                np.testing.assert_array_equal(paired[key], interventions[key])
            np.savez_compressed(folder / "interventions.npz", **paired)
            heldouts[data_key] = data, paired
        data, paired = heldouts[data_key]
        values, hits = evaluate(config, model.scores, model.reservoir, data)
        predictions[name] = hits
        records[name] = {
            "scores": values, "legacy_gate": legacy_gate(config, values, old),
            "interventions": causal_metrics(model.scores, paired),
            "paired_vs_bleem": {
                group: scores_ci(config, hits[group], ref_hits[group], len(data[group]["streams"])) for group in hits
            },
        }
        atomic(output / f"{name}.json", model.to_payload())
    main = records["fused"]
    comparison = {
        "legacy": main["legacy_gate"]["passed"],
        "better_16_ops_than_bleem": main["scores"]["extended"]["accuracy"] > ref_results["extended"]["accuracy"],
        "better_lag2_than_bleem": lag_mean(main["scores"]) > lag_mean(ref_results),
        "better_lag2_than_coverage_control": lag_mean(main["scores"]) > lag_mean(records[CONTROL]["scores"]),
    }
    chosen_extended = heldouts["chosen"][0]["extended"]
    fused = predictions["fused"]["extended"]
    paired = {
        "lag2_vs_bleem": lag_ci(config, fused, ref_hits["extended"], chosen_extended,
                                models["fused"].reservoir.config.washout),
        "lag2_vs_coverage_control": lag_ci(config, fused, predictions[CONTROL]["extended"],
                                           chosen_extended, models["fused"].reservoir.config.washout),
    }
    result = {"selection_sha256": fingerprint(selection), "profile": chosen, "baseline": old,
              "models": records, "comparison": comparison, "paired_lag2_comparison": paired, **expected}
    atomic(output / "result.json", result, envelope=True)
    lines = [
        "## Bleep2 held-out comparison", "",
        f"Validation-selected physical redesign: `{chosen}`", "",
        "| Configuration | 16 ops | Mixed A/B | A | B | recall2 | recall_b2 | A/B gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, item in records.items():
        values = item["scores"]
        cols = [values[g]["accuracy"] for g in ("extended", "legacy", "A", "B")]
        cols.extend(values["extended"]["per_op"][op]["accuracy"] for op in LAG_OPS)
        lines.append("| " + " | ".join([name, *(f"{val:.2%}" for val in cols),
                                       "pass" if item["legacy_gate"]["passed"] else "miss"]) + " |")
    summary = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(summary)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "test"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--profile")
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    if args.command == "train":
        if args.profile not in config["designs"]:
            parser.error("train requires a known physical --profile")
        train(config, args.profile, args.output)
    else:
        if not args.runs:
            parser.error("test requires --runs")
        test(config, args.runs, args.output)


if __name__ == "__main__":
    main()
