"""Search a newly initialized physical reservoir for the relative Bleem MLP."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import fcntl
from pathlib import Path
import time

import numpy as np

from compare_endophalon_learning import advance_search, build_model, run_identity, search_coordinates
from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon3_software.training import observe, subset
from tele_neuron.endophalon4.training import atomic, load
from tele_neuron.endophalon_bleem.experiment import ROOT, stream_ids
from tele_neuron.endophalon_bleem.training import epochs
from train_endophalon_bleem import features, file_hash, load_settings, score, selection_order

CONFIG = ROOT / "configs/endophalon_bleem/from_scratch.json"


def fresh_module(base, settings):
    raw = deepcopy(base.raw)
    raw["name"] = "endophalon_bleem_from_scratch"
    rng = np.random.default_rng(settings["seed"])
    size = np.asarray(base.config.space_size)
    stimulus_cells = np.indices((3, 2)).reshape(2, -1).T
    stimulus_xy = (stimulus_cells + rng.uniform(0.30, 0.70, stimulus_cells.shape)) / (3, 2)
    stimulus_z = rng.uniform(0.22, 0.78, (len(stimulus_cells), 1))
    zones = (np.indices((4, 2, 2)).reshape(3, -1).T + 0.5) / (4, 2, 2)
    zones += rng.uniform(-0.035, 0.035, zones.shape)
    raw["theta_init"] = {
        **settings["scalars"],
        "stimulus_points": (size * np.concatenate((stimulus_xy, stimulus_z), axis=1)).tolist(),
        "readout_centers": (size * zones).tolist(),
    }
    return Module(raw)


def search_candidate(job):
    raw, coordinates, config, train_ids, validation_ids = job
    settings = config["search"]["mlp"]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            candidate = build_model(Module(raw), coordinates)
            data = observe(candidate, [*train_ids, *validation_ids])
            train = features(candidate, subset(data, train_ids), relative=True)
            validation = features(candidate, subset(data, validation_ids), relative=True)
            _, head = next_epoch_end(train, settings)
            validation_score, _ = score(config, head, validation)
            x, y, ops = validation
            probability = head.scores(x).clip(1e-12, 1 - 1e-12)
            cross_entropy = -(y * np.log(probability) + (1 - y) * np.log1p(-probability)).ravel()
            memory_losses = [cross_entropy[ops == candidate.config.ops.index(op)].mean()
                             for op in config["memory_ops"]]
            objective = float(cross_entropy.mean() + 0.5 * np.mean(memory_losses))
            return {"j": objective, "finite": True, "validation": validation_score}
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        return {"j": 1e100, "finite": False, "failure": str(exc)}


def next_epoch_end(training, settings):
    for epoch, head in epochs(training[0], training[1], settings, settings["seed"]):
        if epoch == settings["epochs"]:
            return epoch, head
    raise ValueError("No MLP epochs configured for the search")


def search(config, base, output, stop):
    start = fresh_module(base, config["initialization"])
    settings = config["search"]
    train_ids = stream_ids(config, "train")[:settings["train_streams"]]
    validation_ids = stream_ids(config, "validation")[:settings["validation_streams"]]
    _, coordinates, _, io_count = search_coordinates(start)
    seed = settings["seed"]
    identity = run_identity(config, start, "staged_cem", seed)
    identity["published_base_fingerprint"] = base.fingerprint
    identity["search_source_sha256"] = file_hash(Path(__file__))
    identity["bleem_source_sha256"] = {
        str(path.relative_to(ROOT)): file_hash(path)
        for path in sorted((ROOT / "src/tele_neuron/endophalon_bleem").glob("*.py"))
    }
    checkpoint = output / "physical_search.json"
    if not 0 <= stop <= settings["generations"] or not 0 < settings["io_generations"] < settings["generations"]:
        raise ValueError("Invalid search stage or generation budget")
    if checkpoint.exists():
        state = load(checkpoint)
        generation = state["optimizer"]["generation"]
        if (state["identity"] != identity or generation > stop
                or [row["generation"] for row in state["batches"]] != list(range(generation + 1))
                or state["optimizer"]["evaluations"] != 1 + generation * settings["population"]):
            raise ValueError("Search checkpoint is incompatible with the requested run")
    else:
        baseline = score(config, base.head, features(base, observe(base, validation_ids)))[0]
        dimension = len(coordinates)
        state = {"identity": identity, "baseline": baseline, "initial_physical_config": start.raw,
                 "optimizer": {
                     "generation": -1, "evaluations": 0, "mean": [0.0] * dimension,
                     "sigma": [settings["initial_sigma"]] * dimension, "best_u": [0.0] * dimension,
                     "best": None, "rng": np.random.default_rng(seed).bit_generator.state, "history": [],
                 },
                 "batches": [], "selected": None, "seconds": 0.0}
    with ProcessPoolExecutor(max_workers=config["collection"]["workers"]) as pool:
        while state["optimizer"]["generation"] < stop:
            started = time.monotonic()
            generation = state["optimizer"]["generation"] + 1

            def assess(offsets):
                jobs = ((start.raw, row, config, train_ids, validation_ids) for row in offsets)
                results = list(pool.map(search_candidate, jobs))
                for index, result in enumerate(results):
                    if not result["finite"]:
                        continue
                    order = selection_order(result["validation"], state["baseline"], config["max_accuracy_drop"])
                    selected = state["selected"]
                    if selected is None or order < tuple(selected["order"]):
                        state["selected"] = {
                            "generation": generation, "index": index, "order": list(order),
                            "coordinates": offsets[index].tolist(), "score": result,
                        }
                state["batches"].append({
                    "generation": generation, "coordinates": offsets.tolist(), "results": results,
                })
                return results

            state["optimizer"] = advance_search(state, settings, io_count, assess)
            if state["selected"] is None:
                raise FloatingPointError("No finite physical candidate")
            state["seconds"] += time.monotonic() - started
            atomic(checkpoint, state, envelope=True)
            best = state["selected"]["score"]["validation"]
            print("Generation", generation, "evaluations", state["optimizer"]["evaluations"],
                  "seconds", round(state["seconds"], 2), "accuracy", round(best["accuracy"], 4),
                  "memory", round(best["memory"], 4), flush=True)
    if stop == settings["generations"]:
        selected = build_model(start, np.array(state["selected"]["coordinates"]))
        atomic(output / "selected_physical_config.json", selected.raw)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-generation", type=int)
    args = parser.parse_args()
    config, base = load_settings(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop = config["search"]["generations"] if args.stop_generation is None else args.stop_generation
        search(config, base, args.output, stop)


if __name__ == "__main__":
    main()
