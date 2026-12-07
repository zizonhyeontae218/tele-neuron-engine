"""Train, test and audit Bleem and its paired 3B readout controls."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from tele_neuron.endophalon.readout import RidgeReadout
from tele_neuron.endophalon3_software.isa import Instruction, OPS, random_stream
from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon3_software.training import flatten
from tele_neuron.endophalon4.training import atomic, encoded, load
from tele_neuron.endophalon_bleem.experiment import DEFAULT_CONFIG, ROOT, collect, stream_ids
from tele_neuron.endophalon_bleem.readout import MLPReadout
from tele_neuron.endophalon_bleem.runtime import BleemModel, BleemSession, stream_deltas
from tele_neuron.endophalon_bleem.training import epochs


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def value_hash(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def load_settings(path):
    config = json.loads(path.read_text())
    base = Module.load(ROOT / config["base_model"])
    prior = {sid for split in base.raw["training_stream_ids"].values() for sid in split}
    prior.update(range(62100, 62164))
    for name in ("train", "validation", "test"):
        ids = stream_ids(config, name)
        if not ids or ids[0] < 0 or prior.intersection(ids):
            raise ValueError(f"Invalid or overlapping stream IDs for {name}")
        prior.update(ids)
    mlp = config["mlp"]
    if (base.level != "B" or base.head is None or len(mlp["hidden"]) != 2
            or min(*mlp["hidden"], mlp["epochs"], mlp["batch_size"], *config["collection"].values()) < 1
            or not mlp["seed"] or len(set(mlp["seed"])) != len(mlp["seed"])
            or not np.isfinite(mlp["learning_rate"]) or mlp["learning_rate"] <= 0):
        raise ValueError("Invalid Bleem experiment settings")
    return config, base


def data_file(output, split):
    return output / f"{split}_observations.npz"


def read_observations(config, base, output, split):
    path = data_file(output, split)
    info = json.loads(path.with_suffix(".json").read_text())
    ids = stream_ids(config, split)
    if info["model"] != base.fingerprint or info["streams"] != ids or info["sha256"] != file_hash(path):
        raise ValueError(f"Invalid observation receipt for {split}")
    with np.load(path) as cached:
        data = {key: cached[key] for key in cached.files}
    np.testing.assert_array_equal(data["streams"], ids)
    return data, info


def prepare_observations(config, base, output, split):
    path = data_file(output, split)
    if not path.exists():
        start = time.monotonic()
        ids = stream_ids(config, split)
        observations = collect(base, ids, config["collection"])
        pending = path.with_suffix(".npz.tmp")
        with pending.open("wb") as handle:
            np.savez_compressed(handle, **observations)
            handle.flush()
            os.fsync(handle.fileno())
        pending.replace(path)
        atomic(path.with_suffix(".json"), {
            "model": base.fingerprint, "streams": ids, "sha256": file_hash(path),
            "seconds": time.monotonic() - start,
        })
    return read_observations(config, base, output, split)


def features(base, data, *, relative=False):
    if relative:
        data = {**data, "features": stream_deltas(data["features"])}
    return flatten(base, data)


def score(config, head, rows):
    x, y, ops = rows
    probability = head.scores(x)
    if not np.isfinite(probability).all():
        raise FloatingPointError("Non-finite readout scores")
    hits = ((probability >= 0.5) == y).ravel()
    per_op = {}
    for index, op in enumerate(OPS):
        op_hits = hits[ops == index]
        per_op[op] = {"n": int(op_hits.size), "accuracy": float(op_hits.mean())}
    return {
        "accuracy": float(hits.mean()),
        "mse": float(np.mean((probability - y) ** 2)),
        "memory": float(np.mean([per_op[op]["accuracy"] for op in config["memory_ops"]])),
        "per_op": per_op,
    }, hits


def selection_order(score, baseline, drop_limit):
    miss = max(0.0, baseline["accuracy"] - score["accuracy"] - drop_limit)
    return (miss > 0, miss, -score["memory"], -score["accuracy"], score["mse"])


def train_mlp(config, training, validation, baseline):
    start = time.monotonic()
    best_order, selected, record, runs = None, None, None, []
    for seed in config["mlp"]["seed"]:
        history = []
        for epoch, head in epochs(training[0], training[1], config["mlp"], seed):
            metrics, _ = score(config, head, validation)
            order = selection_order(metrics, baseline, config["max_accuracy_drop"])
            history.append({"epoch": epoch, "validation": metrics})
            if best_order is None or order < best_order:
                best_order = order
                selected = head.to_payload()
                record = {"seed": seed, "epoch": epoch, "validation": metrics}
        runs.append({"seed": seed, "history": history})
        print("MLP seed", seed, "completed", config["mlp"]["epochs"], "epochs", flush=True)
    return selected, {**record, "seconds": time.monotonic() - start, "runs": runs}


def train(config, base, output):
    completed = output / "selection.json"
    if completed.exists():
        raise FileExistsError("Selection already exists; use another output directory")
    training, train_info = prepare_observations(config, base, output, "train")
    validation, validation_info = prepare_observations(config, base, output, "validation")
    absolute_train, absolute_val = features(base, training), features(base, validation)
    delta_train = features(base, training, relative=True)
    delta_val = features(base, validation, relative=True)
    baseline, _ = score(config, base.head, absolute_val)
    start = time.monotonic()
    ridge = RidgeReadout(base.config.ridge_alpha).fit(*delta_train[:2])
    ridge_score, _ = score(config, ridge, delta_val)
    ridge_time = time.monotonic() - start

    print("Train absolute MLP", flush=True)
    absolute, absolute_record = train_mlp(config, absolute_train, absolute_val, baseline)
    print("Train relative MLP (Bleem)", flush=True)
    delta, delta_record = train_mlp(config, delta_train, delta_val, baseline)
    provenance = {
        "base_model_fingerprint": base.fingerprint,
        "config_sha256": value_hash(config),
        "train_observations_sha256": train_info["sha256"],
        "validation_observations_sha256": validation_info["sha256"],
        "optimizer_seed": delta_record["seed"],
        "epoch": delta_record["epoch"],
        "sources": {str(path.relative_to(ROOT)): file_hash(path)
                    for path in [Path(__file__).resolve(),
                                 *sorted((ROOT / "src/tele_neuron/endophalon_bleem").glob("*.py"))]},
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    model = BleemModel(base.raw, MLPReadout.from_payload(delta), provenance)
    atomic(output / "model.json", model.to_payload())
    atomic(output / "controls.json", {"absolute_mlp": absolute, "delta_ridge": ridge.to_payload()})
    atomic(completed, {
        "config": config, "base_model_fingerprint": base.fingerprint,
        "model_fingerprint": model.fingerprint, "controls_sha256": file_hash(output / "controls.json"),
        "collection": {"train": train_info, "validation": validation_info},
        "validation": {
            "original_ridge": {"validation": baseline, "seconds": 0.0},
            "absolute_mlp": absolute_record,
            "delta_ridge": {"validation": ridge_score, "seconds": ridge_time},
            "bleem": delta_record,
        },
    }, envelope=True)
    print("Frozen Bleem selection:", delta_record["seed"], delta_record["epoch"], flush=True)


def frozen_selection(config, base, output):
    selection = load(output / "selection.json")
    model = BleemModel.load(output / "model.json")
    if (selection["config"] != config or selection["base_model_fingerprint"] != base.fingerprint
            or model.reservoir.raw != base.raw or selection["model_fingerprint"] != model.fingerprint
            or selection["controls_sha256"] != file_hash(output / "controls.json")):
        raise ValueError("Frozen selection and saved models differ")
    return selection, model


def verify(config, base, output):
    selection, model = frozen_selection(config, base, output)
    validation, info = read_observations(config, base, output, "validation")
    if info != selection["collection"]["validation"]:
        raise ValueError("Validation receipt differs from the frozen selection")
    controls = json.loads((output / "controls.json").read_text())
    metrics, _ = measure(config, base, model, controls, validation)
    if any(values != selection["validation"][name]["validation"] for name, values in metrics.items()):
        raise ValueError("Reloaded model validation scores differ")

    ids = [int(value) for value in validation["streams"][:4]]
    events = base.config.stream.pulses
    streams = [random_stream("B", base.config.physics.seed, sid, events) for sid in ids]
    uninterrupted = BleemSession(model, ids)
    resumed = None
    observed, scores = [], []
    for event in range(events):
        instructions = [Instruction("B", OPS[stream.ops[event]], int(stream.a[event]), int(stream.b[event]))
                        for stream in streams]
        rows = uninterrupted.step(instructions)
        observed.append(np.stack([row.features for row in rows]))
        scores.append([row.score for row in rows])
        if resumed is not None:
            resumed_rows = resumed.step(instructions)
            np.testing.assert_array_equal([row.features for row in rows], [row.features for row in resumed_rows])
            if [row.output for row in rows] != [row.output for row in resumed_rows]:
                raise ValueError("Resumed Bleem outputs differ")
            np.testing.assert_array_equal([row.score for row in rows], [row.score for row in resumed_rows])
        if event == events // 2 - 1:
            checkpoint = json.loads(json.dumps(uninterrupted.snapshot(), allow_nan=False))
            resumed = BleemSession.restore(BleemModel.load(output / "model.json"), checkpoint)
    if resumed is None or resumed.snapshot() != uninterrupted.snapshot():
        raise ValueError("Restored Bleem final state differs")
    same_features = np.stack(observed, axis=1)
    np.testing.assert_array_equal(same_features, validation["features"][:len(ids)])
    batch_scores = model.head.scores(stream_deltas(same_features).reshape(-1, 16)).reshape(len(ids), events)
    live_scores = np.array(scores).T
    np.testing.assert_allclose(live_scores, batch_scores, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(live_scores >= 0.5, batch_scores >= 0.5)
    atomic(output / "verification.json", {
        "model_fingerprint": model.fingerprint, "validation_streams": ids, "events": events,
        "snapshot_event": events // 2, "physics_exact": True, "resumed_scores_exact": True,
        "offline_and_streaming_bits_exact": True, "all_validation_metrics_exact": True,
        "max_offline_streaming_score_error": float(np.max(np.abs(live_scores - batch_scores))),
    }, envelope=True)
    print("PASS saved validation, streaming observations and resumed predictions", flush=True)


def measure(config, base, model, controls, data):
    absolute = features(base, data)
    delta = features(base, data, relative=True)
    checks = {
        "original_ridge": (base.head, absolute),
        "absolute_mlp": (MLPReadout.from_payload(controls["absolute_mlp"]), absolute),
        "delta_ridge": (RidgeReadout.from_payload(controls["delta_ridge"]), delta),
        "bleem": (model.head, delta),
    }
    metrics, hits = {}, {}
    for name, (head, rows) in checks.items():
        metrics[name], hits[name] = score(config, head, rows)
    return metrics, hits


def paired_intervals(hits, n_streams):
    rng = np.random.default_rng(98003)
    sampled = rng.integers(n_streams, size=(2000, n_streams))
    bleem = hits["bleem"].reshape(n_streams, -1).mean(axis=1)
    intervals = {}
    for name in ("original_ridge", "absolute_mlp", "delta_ridge"):
        delta = bleem - hits[name].reshape(n_streams, -1).mean(axis=1)
        intervals[name] = np.percentile(delta[sampled].mean(axis=1), [2.5, 97.5]).tolist()
    return intervals


def test(config, base, output):
    selection, model = frozen_selection(config, base, output)
    verification = load(output / "verification.json")
    if verification["model_fingerprint"] != model.fingerprint or not verification["resumed_scores_exact"]:
        raise ValueError("The selected model has not passed replay verification")
    with (output / "test.started.json").open("x") as handle:
        json.dump({"selection_sha256": value_hash(selection), "model": model.fingerprint}, handle)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

    test_data, info = prepare_observations(config, base, output, "test")
    controls = json.loads((output / "controls.json").read_text())
    metrics, hits = measure(config, base, model, controls, test_data)
    delta = metrics["bleem"]["accuracy"] - metrics["original_ridge"]["accuracy"]
    passed = delta >= -config["max_accuracy_drop"]
    atomic(output / "test.json", {
        "selection_sha256": value_hash(selection), "model": model.fingerprint, "collection": info,
        "scores": metrics, "accuracy_difference_from_3B": delta,
        "bleem_paired_accuracy_difference_ci95": paired_intervals(hits, len(test_data["streams"])),
        "passed": passed,
    }, envelope=True)
    print("PASS" if passed else "MISSED", "Bleem test gate", delta, flush=True)


def audit_test(config, base, output):
    selection, model = frozen_selection(config, base, output)
    marker = json.loads((output / "test.started.json").read_text())
    record = load(output / "test.json")
    if marker != {"selection_sha256": value_hash(selection), "model": model.fingerprint}:
        raise ValueError("Test marker differs from frozen validation selection")
    if any(record[key] != value for key, value in marker.items()):
        raise ValueError("Test result differs from frozen validation selection")
    data, info = read_observations(config, base, output, "test")
    controls = json.loads((output / "controls.json").read_text())
    metrics, hits = measure(config, base, model, controls, data)
    if metrics != record["scores"] or info != record["collection"]:
        raise ValueError("Saved test observation scores differ")
    if paired_intervals(hits, len(data["streams"])) != record["bleem_paired_accuracy_difference_ci95"]:
        raise ValueError("Saved test uncertainty differs")
    print("PASS all saved held-out scores and paired intervals", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "verify", "test", "audit-test"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config, base = load_settings(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        actions = {"train": train, "verify": verify, "test": test, "audit-test": audit_test}
        actions[args.command](config, base, args.output)


if __name__ == "__main__":
    main()
