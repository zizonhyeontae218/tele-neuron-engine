"""Train and checkpoint the three budget-matched Endophalon learners."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon3_software.theta import NAMES
from tele_neuron.endophalon3_software.training import advance, metrics, observe
from tele_neuron.endophalon4.training import atomic, encoded, load
from train_endophalon3_io import score_model, search_space

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/endophalon_learning/comparison.json"
PHYSICS = ("damping", "k_linear", "k_cubic", "mass_spread", "anchor", "bath",
           "damping_slow", "stiffness_slow")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def read_config(path):
    config = json.loads(Path(path).read_text())
    if not 0 < config["io_generations"] < config["generations"]:
        raise ValueError("The staged search needs both I/O and joint generations")
    if not 1 <= config["elite"] <= config["population"] or config["workers"] < 1:
        raise ValueError("Invalid population, elite or worker count")
    for level in config["baseline_models"]:
        base = base_model(config, level)
        prior = {sid for ids in base.raw["training_stream_ids"].values() for sid in ids}
        # The IO120 confirmation streams also used the base model as a control.
        prior.update(range(62000 if level == "A" else 62100, 62064 if level == "A" else 62164))
        for name in ("train", "validation", "test"):
            ids = streams(config, level, name)
            if not ids or prior.intersection(ids):
                raise ValueError(f"Empty or overlapping split for {level}/{name}")
            prior.update(ids)
    return config


def base_model(config, level):
    model = Module.load(ROOT / config["baseline_models"][level])
    if model.level != level or model.config.encoding != "binary" or model.head is None:
        raise ValueError(f"Expected a saved binary model for {level}")
    return model


def streams(config, level, split):
    first, count = config["streams"][level][split]
    return list(range(first, first + count))


def memory(config, level, score):
    return sum(score["per_op"][op]["accuracy"] for op in config["memory_ops"][level]) / len(
        config["memory_ops"][level]
    )


def candidate_order(config, level, baseline, result):
    validation = result["validation"]
    drop = baseline["accuracy"] - validation["accuracy"]
    miss = max(0.0, drop - config["max_accuracy_drop"])
    return (miss > 0, miss, -memory(config, level, validation), result["j"])


def search_coordinates(base):
    origin, io_indices, active_channels = search_space(base)
    io = np.sort(np.append(io_indices, NAMES.index("readout_width")))
    physics = np.array([NAMES.index(name) for name in PHYSICS])
    return origin, np.concatenate((io, physics)), active_channels, len(io)


def build_model(base, offsets):
    origin, indices, active_channels, _ = search_coordinates(base)
    active = indices[offsets != 0]
    vector = origin.copy()
    vector[indices] += offsets
    decoded = base.config.space.decode(vector).to_payload()
    raw = deepcopy(base.raw)
    theta = raw["theta_init"]
    for index in active:
        if index < len(NAMES):
            key = NAMES[index]
            theta[key] = decoded[key]
    points_start = len(NAMES)
    centers_start = points_start + 3 * len(theta["stimulus_points"])
    for name, start, rows in (
        ("stimulus_points", points_start, active_channels),
        ("readout_centers", centers_start, range(base.config.zones)),
    ):
        for row in rows:
            for axis in range(3):
                if start + 3 * row + axis in active:
                    theta[name][row][axis] = decoded[name][row][axis]
    return Module(raw)


def evaluate_candidate(task):
    raw, offsets, train, validation = task
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            fitted, result = score_model(build_model(Module(raw), offsets), train, validation)
        return result, fitted.to_payload()
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        return {"j": 1e100, "finite": False, "failure": str(exc)}, None


def run_identity(config, base, method, seed):
    sources = [Path(__file__), ROOT / "scripts/train_endophalon3_io.py"]
    for subpackage in ("endophalon", "endophalon2", "endophalon2_pro",
                       "endophalon3_software", "endophalon4"):
        sources.extend((ROOT / "src/tele_neuron" / subpackage).glob("*.py"))
    return {
        "method": method,
        "level": base.level,
        "seed": seed,
        "config_sha256": digest(config),
        "base_model_fingerprint": base.fingerprint,
        "source_sha256": {
            str(path.resolve().relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(sources)
        },
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def advance_search(state, config, io_count, score):
    optimizer = state["optimizer"]
    generation = optimizer["generation"] + 1
    method = state["identity"]["method"]
    population = config["population"]
    if method == "random":
        rng = np.random.default_rng()
        rng.bit_generator.state = optimizer["rng"]
        dim = len(optimizer["mean"])
        offsets = (np.zeros((1, dim)) if generation == 0 else
                   rng.normal(0, config["initial_sigma"], (population, dim)))
        score(offsets)
        return {
            **optimizer,
            "generation": generation,
            "evaluations": optimizer["evaluations"] + len(offsets),
            "rng": rng.bit_generator.state,
        }

    locked = method == "staged_cem" and generation <= config["io_generations"]
    if locked:
        optimizer = {
            **optimizer,
            "mean": optimizer["mean"][:io_count] + [0.0] * (len(optimizer["mean"]) - io_count),
            "sigma": optimizer["sigma"][:io_count] + [0.0] * (len(optimizer["mean"]) - io_count),
        }
    updated = advance(optimizer, score, population, config["elite"])
    if locked:
        updated["mean"][io_count:] = [0.0] * (len(updated["mean"]) - io_count)
        updated["sigma"][io_count:] = [config["initial_sigma"]] * (len(updated["mean"]) - io_count)
    # The experiment records the complete candidates in batches below.
    updated["history"] = []
    return updated


def run_directory(output, seed, method, level):
    return output / str(seed) / method / level


def baselines(config, output):
    path = output / "baseline_validation.json"
    scores = {}
    for level in config["baseline_models"]:
        model = base_model(config, level)
        ids = streams(config, level, "validation")
        scores[level] = {"fingerprint": model.fingerprint, "streams": ids}
    identity = {"config_sha256": digest(config), "sources": {
        level: values.copy() for level, values in scores.items()
    }}
    if path.exists():
        record = load(path)
        if record["identity"] != identity:
            raise ValueError("Validation baseline settings changed")
        return record["scores"]
    for level, values in scores.items():
        model = base_model(config, level)
        values.update(metrics(model, observe(model, values["streams"])))
    atomic(path, {"identity": identity, "scores": scores}, envelope=True)
    return scores


def run_level(config, output, method, seed, level, baseline, stop=None):
    directory = run_directory(output, seed, method, level)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return train_locked(config, directory, method, seed, level, baseline, stop)


def train_locked(config, directory, method, seed, level, baseline, stop):
    base = base_model(config, level)
    identity = run_identity(config, base, method, seed)
    _, indices, _, io_count = search_coordinates(base)
    checkpoint = directory / "checkpoint.json"
    stop = config["generations"] if stop is None else stop
    if not 0 <= stop <= config["generations"]:
        raise ValueError("Stop generation is outside the configured budget")
    if checkpoint.exists():
        state = load(checkpoint)
        if state["identity"] != identity:
            raise ValueError("Checkpoint method, seed, sources, settings, or environment mismatch")
        generation = state["optimizer"]["generation"]
        if generation > stop or [r["generation"] for r in state["batches"]] != list(range(generation + 1)):
            raise ValueError("Checkpoint/stop generation mismatch")
        counts = [len(r["coordinates"]) for r in state["batches"]]
        if counts != [1] + [config["population"]] * generation or sum(counts) != state["optimizer"]["evaluations"]:
            raise ValueError("Checkpoint evaluation count mismatch")
    else:
        state = {
            "identity": identity,
            "optimizer": {
                "generation": -1, "evaluations": 0, "mean": [0.0] * len(indices),
                "sigma": [config["initial_sigma"]] * len(indices), "best_u": [0.0] * len(indices),
                "best": None, "rng": np.random.default_rng(seed).bit_generator.state, "history": [],
            },
            "batches": [], "selected": None, "seconds": 0.0,
        }
    train = streams(config, level, "train")
    validation = streams(config, level, "validation")
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        while state["optimizer"]["generation"] < stop:
            started = time.monotonic()
            generation = state["optimizer"]["generation"] + 1

            def score(offsets):
                tasks = ((base.raw, row, train, validation) for row in offsets)
                results = []
                for index, (result, model) in enumerate(pool.map(evaluate_candidate, tasks)):
                    results.append(result)
                    if not result["finite"]:
                        continue
                    order = candidate_order(config, level, baseline, result)
                    selected = state["selected"]
                    if selected is None or order < tuple(selected["order"]):
                        state["selected"] = {
                            "generation": generation, "index": index, "order": list(order),
                            "coordinates": offsets[index].tolist(), "result": result, "model": model,
                        }
                state["batches"].append({
                    "generation": generation, "coordinates": offsets.tolist(), "results": results,
                })
                return results

            state["optimizer"] = advance_search(state, config, io_count, score)
            if state["selected"] is None:
                raise FloatingPointError("No finite candidate")
            state["seconds"] += time.monotonic() - started
            atomic(checkpoint, state, envelope=True)
            print(seed, method, level, generation, state["optimizer"]["evaluations"],
                  round(state["seconds"], 3), flush=True)
    if stop == config["generations"]:
        payload = deepcopy(state["selected"]["model"])
        payload["provenance"] = {
            "experiment": "endophalon-learning", "run": identity,
            "candidate": {key: state["selected"][key] for key in ("generation", "index")},
            "evaluations": state["optimizer"]["evaluations"],
            "train_streams": train, "validation_streams": validation,
        }
        model_path = directory / "model.json"
        if model_path.exists() and json.loads(model_path.read_text()) != payload:
            raise ValueError("Saved model differs from the completed checkpoint")
        if not model_path.exists():
            atomic(model_path, payload)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("all", "cem", "random", "staged_cem"), default="all")
    parser.add_argument("--level", choices=("both", "A", "B"), default="both")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stop-generation", type=int)
    args = parser.parse_args()
    config = read_config(args.config)
    seed = config["optimizer_seeds"][0] if args.seed is None else args.seed
    scores = baselines(config, args.output)
    methods = config["methods"] if args.method == "all" else [args.method]
    levels = config["baseline_models"] if args.level == "both" else [args.level]
    for method in methods:
        for level in levels:
            run_level(config, args.output, method, seed, level, scores[level], args.stop_generation)


if __name__ == "__main__":
    main()
