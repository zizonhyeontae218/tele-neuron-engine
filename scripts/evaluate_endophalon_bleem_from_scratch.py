"""Fit the final heads, verify physical search and test the four paired models."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from compare_endophalon_learning import advance_search, build_model, search_coordinates
from tele_neuron.endophalon3_software.isa import Instruction, OPS, random_stream
from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon4.training import atomic, load
from tele_neuron.endophalon_bleem.experiment import ROOT
from tele_neuron.endophalon_bleem.readout import MLPReadout
from tele_neuron.endophalon_bleem.runtime import BleemModel, BleemSession, stream_deltas
from train_endophalon_bleem import (
    features, file_hash, load_settings, prepare_observations, read_observations, score,
    selection_order, train_mlp, value_hash,
)
from train_endophalon_bleem_from_scratch import CONFIG, fresh_module

PHYSICS = ("damping", "k_linear", "k_cubic", "mass_spread", "anchor", "bath",
           "damping_slow", "stiffness_slow")


def search_models(config, base, output):
    search = load(output / "physical_search.json")
    settings = config["search"]
    initial = fresh_module(base, config["initialization"])
    if (search["identity"]["config_sha256"] != value_hash(config)
            or search["initial_physical_config"] != initial.raw
            or search["optimizer"]["generation"] != settings["generations"]
            or search["optimizer"]["evaluations"] != 1 + settings["generations"] * settings["population"]):
        raise ValueError("Physical search is incomplete or incompatible")
    learned = build_model(initial, np.asarray(search["selected"]["coordinates"]))
    if learned.raw != json.loads((output / "selected_physical_config.json").read_text()):
        raise ValueError("The selected physical configuration differs from the optimizer")
    return search, {"baseline": base, "initial": initial, "learned": learned}


def audit_search(config, search, initial):
    settings = config["search"]
    _, indices, _, io_count = search_coordinates(initial)
    zeros = [0.0] * len(indices)
    state = {"identity": search["identity"], "optimizer": {
        "generation": -1, "evaluations": 0, "mean": zeros, "best_u": zeros,
        "sigma": [settings["initial_sigma"]] * len(zeros), "best": None, "history": [],
        "rng": np.random.default_rng(settings["seed"]).bit_generator.state,
    }}
    candidates = []
    for batch in search["batches"]:
        generation = batch["generation"]

        def assess(offsets):
            np.testing.assert_array_equal(offsets, batch["coordinates"])
            locked = generation <= settings["io_generations"]
            if bool(np.any(offsets[:, io_count:])) == locked:
                raise ValueError("Physics coordinates violate the staged search")
            return batch["results"]

        state["optimizer"] = advance_search(state, settings, io_count, assess)
        for index, result in enumerate(batch["results"]):
            if result["finite"]:
                order = selection_order(result["validation"], search["baseline"], config["max_accuracy_drop"])
                candidates.append((order, generation, index))
    if state["optimizer"] != search["optimizer"]:
        raise ValueError("Physical optimizer replay differs")
    _, generation, index = min(candidates)
    winner = search["selected"]
    batch = search["batches"][generation]
    if (generation != winner["generation"] or index != winner["index"]
            or batch["coordinates"][index] != winner["coordinates"]
            or batch["results"][index] != winner["score"]):
        raise ValueError("Physical candidate selection replay differs")
    return {"coordinates_and_optimizer_exact": True, "selection_exact": True,
            "evaluations": state["optimizer"]["evaluations"],
            "finite_candidates": len(candidates)}


def observations(config, reservoirs, output, split, *, cached=False):
    results, receipts = {}, {}
    read = read_observations if cached else prepare_observations
    for name, reservoir in reservoirs.items():
        folder = output / f"{name}_data"
        if not cached:
            folder.mkdir(exist_ok=True)
        results[name], receipts[name] = read(config, reservoir, folder, split)
    reference = next(iter(results.values()))
    for dataset in results.values():
        for key in ("streams", "targets", "ops"):
            np.testing.assert_array_equal(dataset[key], reference[key])
    return results, receipts


def fit(config, base, output):
    if (output / "selection.json").exists():
        raise FileExistsError("Use a fresh directory to refit the final heads")
    search, reservoirs = search_models(config, base, output)
    audit = audit_search(config, search, reservoirs["initial"])
    validation, validation_info = observations(config, reservoirs, output, "validation")
    trained, receipts = observations(
        config, {name: reservoirs[name] for name in ("initial", "learned")}, output, "train"
    )
    baseline_abs = features(base, validation["baseline"])
    baseline = score(config, base.head, baseline_abs)[0]
    old_model = BleemModel.load(ROOT / config["frozen_bleem"])
    if old_model.reservoir.raw != base.raw:
        raise ValueError("Frozen Bleem model uses a different 3B reservoir")
    frozen = score(config, old_model.head, features(base, validation["baseline"], relative=True))[0]
    records = {"baseline": {"validation": baseline}, "frozen_bleem": {"validation": frozen}}
    for name in ("initial", "learned"):
        reservoir = reservoirs[name]
        print("Fit from zero:", name, flush=True)
        training_rows = features(reservoir, trained[name], relative=True)
        validation_rows = features(reservoir, validation[name], relative=True)
        payload, record = train_mlp(config, training_rows, validation_rows, baseline)
        provenance = {
            "experiment": "endophalon-bleem-from-scratch",
            "configuration": value_hash(config),
            "physical_search": file_hash(output / "physical_search.json"),
            "physical_model": name,
            "seed": record["seed"], "epoch": record["epoch"],
            "train_observations": receipts[name]["sha256"],
            "train_streams": trained[name]["streams"].tolist(),
            "validation_streams": validation[name]["streams"].tolist(),
        }
        model = BleemModel(reservoir.raw, MLPReadout.from_payload(payload), provenance)
        atomic(output / f"{name}_model.json", model.to_payload())
        records[name] = {**record, "model_fingerprint": model.fingerprint}
    before = reservoirs["initial"].config.theta_init
    after = reservoirs["learned"].config.theta_init
    atomic(output / "selection.json", {
        "config": config, "search_sha256": file_hash(output / "physical_search.json"),
        "search_audit": audit, "selected_candidate": search["selected"],
        "optimizer_seconds": search["seconds"], "baseline_fingerprint": base.fingerprint,
        "frozen_bleem_fingerprint": old_model.fingerprint,
        "changed_physics": {name: [getattr(before, name), getattr(after, name)]
                            for name in PHYSICS if getattr(before, name) != getattr(after, name)},
        "validation": records, "train_observations": receipts, "validation_observations": validation_info,
    }, envelope=True)


def frozen_models(config, base, output):
    record = load(output / "selection.json")
    _, reservoirs = search_models(config, base, output)
    if (record["config"] != config or record["baseline_fingerprint"] != base.fingerprint
            or record["search_sha256"] != file_hash(output / "physical_search.json")):
        raise ValueError("Frozen physical selection differs")
    frozen = BleemModel.load(ROOT / config["frozen_bleem"])
    if frozen.fingerprint != record["frozen_bleem_fingerprint"] or frozen.reservoir.raw != base.raw:
        raise ValueError("Frozen comparison model differs")
    models = {"frozen_bleem": frozen}
    for name in ("initial", "learned"):
        model = BleemModel.load(output / f"{name}_model.json")
        if (model.fingerprint != record["validation"][name]["model_fingerprint"]
                or model.reservoir.raw != reservoirs[name].raw):
            raise ValueError(f"Frozen model differs for {name}")
        models[name] = model
    return record, reservoirs, models


def measure(config, base, models, data):
    results = {"baseline": score(config, base.head, features(base, data["baseline"]))}
    for name, model in models.items():
        rows = data["baseline" if name == "frozen_bleem" else name]
        results[name] = score(config, model.head, features(model.reservoir, rows, relative=True))
    return {name: result[0] for name, result in results.items()}, {
        name: result[1] for name, result in results.items()
    }


def replay(model, data):
    sid = int(data["streams"][0])
    reservoir = model.reservoir.config
    length = reservoir.stream.pulses
    program = random_stream("B", reservoir.physics.seed, sid, length)
    session = BleemSession(model, (sid,))
    resumed = None
    live_scores = []
    for event in range(length):
        instruction = Instruction("B", OPS[program.ops[event]], int(program.a[event]), int(program.b[event]))
        row = session.step([instruction])[0]
        np.testing.assert_array_equal(row.features, data["features"][0, event])
        live_scores.append(row.score)
        if resumed is not None:
            row_again = resumed.step([instruction])[0]
            if row_again.score != row.score or row_again.output != row.output:
                raise ValueError("Saved physical and readout state failed exact replay")
        if event == length // 2 - 1:
            snapshot = json.loads(json.dumps(session.snapshot(), allow_nan=False))
            resumed = BleemSession.restore(model, snapshot)
    batch = model.head.scores(stream_deltas(data["features"][:1])[0])[:, 0]
    np.testing.assert_allclose(live_scores, batch, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(np.asarray(live_scores) >= 0.5, batch >= 0.5)
    if resumed is None or session.snapshot() != resumed.snapshot():
        raise ValueError("End-of-stream checkpoint differs after resume")
    return {"stream": sid, "events": length, "resumed_scores_exact": True, "observations_exact": True}


def fit_verification(config, base, output):
    frozen, reservoirs, models = frozen_models(config, base, output)
    search_state = load(output / "physical_search.json")
    if audit_search(config, search_state, reservoirs["initial"]) != frozen["search_audit"]:
        raise ValueError("The recorded optimizer audit differs")
    data, receipts = observations(config, reservoirs, output, "validation", cached=True)
    scores, _ = measure(config, base, models, data)
    if (receipts != frozen["validation_observations"]
            or any(values != frozen["validation"][name]["validation"] for name, values in scores.items())):
        raise ValueError("Loaded model validation scores differ from selection")
    atomic(output / "verification.json", {
        "selection_sha256": value_hash(frozen),
        "validation_scores_exact": True,
        "replay": {name: replay(models[name], data[name]) for name in ("initial", "learned")},
    }, envelope=True)
    print("PASS exact physical search history and saved Bleem models", flush=True)


def intervals(hits, count):
    rng = np.random.default_rng(98105)
    sampled = rng.integers(count, size=(2000, count))
    learned = hits["learned"].reshape(count, -1).mean(axis=1)
    return {name: np.percentile(
        (learned - hits[name].reshape(count, -1).mean(axis=1))[sampled].mean(axis=1),
        [2.5, 97.5],
    ).tolist() for name in ("baseline", "frozen_bleem", "initial")}


def test(config, base, output):
    frozen, reservoirs, models = frozen_models(config, base, output)
    verified = load(output / "verification.json")
    if verified["selection_sha256"] != value_hash(frozen) or not verified["validation_scores_exact"]:
        raise ValueError("Verify the saved selection before testing")
    marker = {"selection_sha256": value_hash(frozen), "model": models["learned"].fingerprint}
    with (output / "test.started.json").open("x") as handle:
        json.dump(marker, handle)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    data, receipts = observations(config, reservoirs, output, "test")
    scores, hits = measure(config, base, models, data)
    gate = scores["learned"]["accuracy"] - scores["baseline"]["accuracy"] >= -config["max_accuracy_drop"]
    atomic(output / "test.json", {
        **marker, "test_observations": receipts, "scores": scores, "gate": gate,
        "paired_accuracy_difference_ci95": intervals(hits, len(data["baseline"]["streams"])),
    }, envelope=True)
    print("PASS" if gate else "MISSED", "scratch-trained Bleem test gate", flush=True)


def audit_test(config, base, output):
    frozen, reservoirs, models = frozen_models(config, base, output)
    record = load(output / "test.json")
    marker = json.loads((output / "test.started.json").read_text())
    if (marker != {"selection_sha256": value_hash(frozen), "model": models["learned"].fingerprint}
            or any(record[key] != value for key, value in marker.items())):
        raise ValueError("Test record does not match the selection")
    data, receipts = observations(config, reservoirs, output, "test", cached=True)
    scores, hits = measure(config, base, models, data)
    if scores != record["scores"] or receipts != record["test_observations"]:
        raise ValueError("Stored held-out observations replay differs")
    if intervals(hits, len(data["baseline"]["streams"])) != record["paired_accuracy_difference_ci95"]:
        raise ValueError("Stored intervals differ")
    print("PASS all four saved held-out scores", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "verify", "test", "audit-test"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config, base = load_settings(args.config)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        actions = {"fit": fit, "verify": fit_verification, "test": test, "audit-test": audit_test}
        actions[args.command](config, base, args.output)


if __name__ == "__main__":
    main()
