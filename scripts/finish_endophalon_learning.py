"""Confirm, select, verify and test the completed Endophalon learner comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from compare_endophalon_learning import (
    DEFAULT_CONFIG, ROOT, advance_search, atomic, base_model, baselines, candidate_order,
    digest, load, memory, metrics, observe, read_config, run_directory, run_identity,
    run_level, search_coordinates, streams,
)
from tele_neuron.endophalon3_software.model import Module
from train_endophalon3_io import score_model

COMPLEXITY = {"random": 0, "cem": 1, "staged_cem": 2}


def completed(config, output, seed, method, level):
    directory = run_directory(output, seed, method, level)
    checkpoint = directory / "checkpoint.json"
    state = load(checkpoint)
    identity = run_identity(config, base_model(config, level), method, seed)
    if state["identity"] != identity or state["optimizer"]["generation"] != config["generations"]:
        raise ValueError(f"Incomplete or incompatible run {seed}/{method}/{level}")
    model = Module.load(directory / "model.json")
    selected = state["selected"]
    if (model.provenance["run"] != identity
            or model.raw != selected["model"]["config"]
            or model.head.to_payload() != selected["model"]["readout"]):
        raise ValueError(f"Model and checkpoint disagree in {directory}")
    return state, model


def scores_for_seed(config, output, baseline, seed, methods):
    scores = {}
    for method in methods:
        levels = {}
        for level in config["baseline_models"]:
            state, model = completed(config, output, seed, method, level)
            result = state["selected"]["result"]
            validation = result["validation"]
            path = run_directory(output, seed, method, level)
            levels[level] = {
                "validation": validation,
                "drop": baseline[level]["accuracy"] - validation["accuracy"],
                "memory": memory(config, level, validation),
                "seconds": state["seconds"],
                "evaluations": state["optimizer"]["evaluations"],
                "failed": sum(not r["finite"] for b in state["batches"] for r in b["results"]),
                "candidate": model.provenance["candidate"],
                "checkpoint_sha256": hashlib.sha256((path / "checkpoint.json").read_bytes()).hexdigest(),
                "model_fingerprint": model.fingerprint,
            }
        max_drop = max(r["drop"] for r in levels.values())
        scores[method] = {
            "levels": levels,
            "max_drop": max_drop,
            "gate": max_drop <= config["max_accuracy_drop"],
            "memory": sum(row["memory"] for row in levels.values()) / len(levels),
            "seconds": sum(row["seconds"] for row in levels.values()),
        }
    return scores


def ranked(scores):
    return sorted(scores, key=lambda method: (
        not scores[method]["gate"],
        0.0 if scores[method]["gate"] else scores[method]["max_drop"],
        -scores[method]["memory"], COMPLEXITY[method],
    ))


def decide(config, output):
    baseline = baselines(config, output)
    first, second = config["optimizer_seeds"]
    primary = scores_for_seed(config, output, baseline, first, config["methods"])
    ranking = ranked(primary)
    finalists = ranking[:2]
    confirmation = scores_for_seed(config, output, baseline, second, finalists)
    baseline_memory = sum(memory(config, level, values) for level, values in baseline.items()) / len(baseline)
    qualifying = [method for method in finalists if primary[method]["gate"] and confirmation[method]["gate"]]
    cem_qualifies = primary["cem"]["gate"] and (
        "cem" not in finalists or "cem" in qualifying
    )

    def mean_memory(method):
        return (primary[method]["memory"] + confirmation[method]["memory"]) / 2

    def cost_order(a, b):
        totals = {method: primary[method]["seconds"] + confirmation[method]["seconds"]
                  for method in (a, b)}
        fast, slow = sorted(totals, key=totals.get)
        if totals[fast] <= (1 - config["runtime_tie_fraction"]) * totals[slow]:
            return fast
        return min((a, b), key=COMPLEXITY.get)

    close_reversal = False
    if len(qualifying) == 2:
        a, b = qualifying
        gaps = [scores[a]["memory"] - scores[b]["memory"] for scores in (primary, confirmation)]
        close_reversal = gaps[0] * gaps[1] < 0 and max(map(abs, gaps)) <= config["close_memory_margin"]

    if close_reversal:
        chosen, reason = cost_order(*qualifying), "close_seed_reversal_cost"
    elif cem_qualifies and "cem" in qualifying:
        beats_cem = [method for method in qualifying if method != "cem" and all(
            scores[method]["memory"] > scores["cem"]["memory"] for scores in (primary, confirmation)
        )]
        chosen = max(beats_cem, key=mean_memory) if beats_cem else "cem"
        reason = "reproduced_improvement" if beats_cem else "existing_cem_fallback"
    elif qualifying:
        chosen, reason = max(qualifying, key=mean_memory), "best_confirmed_memory"
    elif cem_qualifies:
        chosen, reason = "cem", "existing_cem_fallback"
    else:
        chosen, reason = ranking[0], "no_validation_qualifier"

    return {
        "config_sha256": digest(config),
        "baseline_validation": baseline,
        "baseline_memory": baseline_memory,
        "primary_seed": first,
        "confirmation_seed": second,
        "primary": primary,
        "primary_ranking": ranking,
        "finalists": finalists,
        "confirmation": confirmation,
        "qualifying_finalists": qualifying,
        "method": chosen,
        "model_seed": first,
        "reason": reason,
    }


def confirm(config, output):
    first, second = config["optimizer_seeds"]
    baseline = baselines(config, output)
    primary = scores_for_seed(config, output, baseline, first, config["methods"])
    finalists = ranked(primary)[:2]
    print("Additional seed:", second, *finalists, flush=True)
    for method in finalists:
        for level in config["baseline_models"]:
            run_level(config, output, method, second, level, baseline[level])


def select(config, output):
    result = decide(config, output)
    path = output / "selection.json"
    # The selected model is frozen before any held-out observations.
    with path.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(result["method"], result["reason"], flush=True)


def selection(config, output):
    frozen = json.loads((output / "selection.json").read_text())
    if frozen != decide(config, output):
        raise ValueError("The frozen selection disagrees with the validation evidence")
    return frozen


def audit_history(config, output, frozen):
    checks = []
    initial_scores = {}
    for seed, methods in (
        (frozen["primary_seed"], config["methods"]),
        (frozen["confirmation_seed"], frozen["finalists"]),
    ):
        for method in methods:
            for level, baseline in frozen["baseline_validation"].items():
                final, _ = completed(config, output, seed, method, level)
                _, indices, _, io_count = search_coordinates(base_model(config, level))
                initial = final["batches"][0]
                initial_score = initial["results"][0]
                if any(initial["coordinates"][0]) or initial_score != initial_scores.setdefault(level, initial_score):
                    raise ValueError(f"Initial candidate differs for {seed}/{method}/{level}")
                state = {"identity": final["identity"], "optimizer": {
                    "generation": -1, "evaluations": 0, "mean": [0.0] * len(indices),
                    "sigma": [config["initial_sigma"]] * len(indices), "best_u": [0.0] * len(indices),
                    "best": None, "rng": np.random.default_rng(seed).bit_generator.state, "history": [],
                }}
                candidates = []
                for batch in final["batches"]:
                    def score(offsets):
                        np.testing.assert_array_equal(offsets, batch["coordinates"])
                        if method == "staged_cem":
                            locked = batch["generation"] <= config["io_generations"]
                            if bool(np.any(offsets[:, io_count:])) == locked:
                                raise ValueError("Staged search violated the physics schedule")
                        return batch["results"]

                    state["optimizer"] = advance_search(state, config, io_count, score)
                    candidates.extend((candidate_order(config, level, baseline, result),
                                       batch["generation"], index)
                                      for index, result in enumerate(batch["results"]) if result["finite"])
                if state["optimizer"] != final["optimizer"]:
                    raise ValueError(f"Optimizer history mismatch for {seed}/{method}/{level}")
                _, generation, index = min(candidates)
                winner = final["selected"]
                batch = final["batches"][generation]
                if (generation != winner["generation"] or index != winner["index"]
                        or batch["coordinates"][index] != winner["coordinates"]
                        or batch["results"][index] != winner["result"]):
                    raise ValueError(f"Validation selection mismatch for {seed}/{method}/{level}")
                checks.append({"seed": seed, "method": method, "level": level,
                               "evaluations": state["optimizer"]["evaluations"],
                               "generations_verified": len(final["batches"])})
    return checks


def verify(config, output):
    frozen = selection(config, output)
    method, seed = frozen["method"], frozen["model_seed"]
    replay = {**config, "generations": 2, "population": 4, "elite": 1, "io_generations": 1}
    replay_seed = config["replay_seed"]
    receipt = {"history": audit_history(config, output, frozen), "replay_config": replay, "levels": {}}
    for level, baseline in frozen["baseline_validation"].items():
        final, saved = completed(config, output, seed, method, level)
        train = streams(config, level, "train")
        validation = streams(config, level, "validation")
        fitted, result = score_model(Module(saved.raw), train, validation)
        if fitted.head.to_payload() != saved.head.to_payload() or result != final["selected"]["result"]:
            raise ValueError(f"Training-only Ridge or validation replay mismatch for {level}")
        restored_score = metrics(saved, observe(saved, validation))
        if restored_score != result["validation"]:
            raise ValueError(f"Fresh saved model validation differs for {level}")

        with tempfile.TemporaryDirectory(prefix="endophalon-replay-", dir=output) as scratch:
            scratch = Path(scratch).resolve()
            settings = scratch / "replay.json"
            atomic(settings, replay)
            common = [sys.executable, str(ROOT / "scripts/compare_endophalon_learning.py"),
                      "--config", str(settings), "--method", method, "--level", level,
                      "--seed", str(replay_seed)]
            full, restarted = scratch / "full", scratch / "restarted"
            subprocess.run([*common, "--output", str(full)], check=True)
            subprocess.run([*common, "--output", str(restarted), "--stop-generation", "1"], check=True)
            before = load(run_directory(restarted, replay_seed, method, level) / "checkpoint.json")
            subprocess.run([*common, "--output", str(restarted)], check=True)
            uninterrupted, model = completed(replay, full, replay_seed, method, level)
            resumed, restored = completed(replay, restarted, replay_seed, method, level)
            if uninterrupted["batches"][:2] != before["batches"]:
                raise ValueError(f"Pre-resume history differs for {level}")
            for key in ("identity", "optimizer", "batches", "selected"):
                if uninterrupted[key] != resumed[key]:
                    raise ValueError(f"Continuous and resumed {key} differ for {level}")
            if model.fingerprint != restored.fingerprint:
                raise ValueError(f"Continuous and resumed models differ for {level}")
            next_batch = resumed["batches"][2]
            receipt["levels"][level] = {
                "next_candidate_sha256": digest(next_batch["coordinates"][0]),
                "next_batch_sha256": digest(next_batch),
                "continuous_and_resumed_model_fingerprint": model.fingerprint,
                "continuous_and_resumed_result": resumed["selected"]["result"],
                "continuous_and_resumed_evaluations_each": resumed["optimizer"]["evaluations"],
                "saved_model_fingerprint": saved.fingerprint,
                "saved_model_validation_replay": restored_score,
                "saved_model_train_only_head_replay": True,
            }
    atomic(output / "verification.json", receipt, envelope=True)
    print("PASS optimizer histories, resumed candidates, final scores and saved heads", flush=True)


def test_level(config, output, frozen, level):
    base = base_model(config, level)
    _, chosen = completed(config, output, frozen["model_seed"], frozen["method"], level)
    ids = streams(config, level, "test")
    validation = frozen["primary"][frozen["method"]]["levels"][level]
    if chosen.fingerprint != validation["model_fingerprint"]:
        raise ValueError("Selected model changed")
    old, new = observe(base, ids), observe(chosen, ids)
    for key in ("streams", "ops", "targets"):
        np.testing.assert_array_equal(old[key], new[key])
    old_score, new_score = metrics(base, old), metrics(chosen, new)
    evidence = output / f"{level}_test_observations.npz"
    with evidence.open("xb") as handle:
        np.savez_compressed(handle, **old, selected_features=new["features"], selected_energy=new["energy"])
    drop = old_score["accuracy"] - new_score["accuracy"]
    return level, {
        "streams": ids,
        "observations_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
        "baseline": old_score,
        "selected": new_score,
        "drop": drop,
        "gate": drop <= config["max_accuracy_drop"],
        "baseline_memory": memory(config, level, old_score),
        "selected_memory": memory(config, level, new_score),
        "observations_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
        "saved_observation_score_replay": True,
    }


def audit_test(config, output):
    """Re-score the saved observations without running the held-out streams again."""
    frozen = selection(config, output)
    report = load(output / "test.json")
    marker = json.loads((output / "test.started.json").read_text())
    if marker != {"selection_sha256": digest(frozen), "method": frozen["method"],
                  "seed": frozen["model_seed"]} or any(report[k] != v for k, v in marker.items()):
        raise ValueError("Test result, selection and exclusive-use marker disagree")
    if report["levels"].keys() != config["baseline_models"].keys():
        raise ValueError("Held-out results are incomplete")
    for level, row in report["levels"].items():
        base = base_model(config, level)
        directory = run_directory(output, report["seed"], report["method"], level)
        model = Module.load(directory / "model.json")
        evidence = output / f"{level}_test_observations.npz"
        if hashlib.sha256(evidence.read_bytes()).hexdigest() != row["observations_sha256"]:
            raise ValueError(f"Saved test observation checksum differs for {level}")
        with np.load(evidence) as saved:
            old = {key: saved[key] for key in ("streams", "features", "energy", "ops", "targets")}
            new = {**old, "features": saved["selected_features"], "energy": saved["selected_energy"]}
        np.testing.assert_array_equal(old["streams"], streams(config, level, "test"))
        if metrics(base, old) != row["baseline"] or metrics(model, new) != row["selected"]:
            raise ValueError(f"Saved test observation scoring differs for {level}")
    print("PASS saved held-out observations and reloaded models", flush=True)


def held_out(config, output):
    frozen = selection(config, output)
    verification = load(output / "verification.json")
    if any(row["saved_model_fingerprint"] !=
           frozen["primary"][frozen["method"]]["levels"][level]["model_fingerprint"]
           for level, row in verification["levels"].items()):
        raise ValueError("Selected models have not been verified")
    started = time.monotonic()
    marker = output / "test.started.json"
    with marker.open("x") as handle:
        json.dump({"selection_sha256": digest(frozen), "method": frozen["method"],
                   "seed": frozen["model_seed"]}, handle)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        rows = dict(pool.map(partial(test_level, config, output, frozen), config["baseline_models"]))
    adopted = frozen["reason"] != "no_validation_qualifier" and all(r["gate"] for r in rows.values())
    atomic(output / "test.json", {
        "selection_sha256": digest(frozen), "method": frozen["method"], "seed": frozen["model_seed"],
        "adopted": adopted, "levels": rows, "seconds": time.monotonic() - started,
    }, envelope=True)
    audit_test(config, output)
    print("ADOPTED" if adopted else "MISSED", frozen["method"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("confirm", "select", "verify", "test", "audit-test"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    command = {"confirm": confirm, "select": select, "verify": verify, "test": held_out, "audit-test": audit_test}
    command[args.command](read_config(args.config), args.output.resolve())


if __name__ == "__main__":
    main()
