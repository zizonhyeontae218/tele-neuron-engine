"""Replay the 003c state-collision and diagnostic-readout controls."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from chaos import CYCLE, READ_EVERY, X, Completer, evaluate, words
from train_ca_cb import SENTENCES, objective


class ResidualCompleter(Completer):
    def window(self, laws, state, tick, tokens):
        state = np.clip(state + self.inputs[tokens], -2.0, 2.0)
        for _ in range(READ_EVERY):
            state = .75 * evaluate(laws[tick % CYCLE], state) + .25 * state
            tick += 1
        return state, tick, state @ self.readout.T


def probe(model, laws):
    batch = model.batches([words(s) for s in SENTENCES])
    state = np.zeros((len(batch), model.inputs.shape[1]), dtype=np.float32)
    groups = defaultdict(list)
    states, labels = [], []
    tick = 0
    for index, (before, wanted) in enumerate(zip(batch.T[:-1], batch.T[1:]), 1):
        state, tick, _ = model.window(laws, state, tick, np.maximum(before, 0))
        for row in np.flatnonzero(wanted >= 0):
            vector, label = state[row].copy(), int(wanted[row])
            states.append(vector)
            labels.append(label)
            groups[tick % CYCLE, vector.tobytes()].append((index, int(row), label))
    features = np.asarray(states, dtype=np.float64)
    fixed = objective(model, laws, batch)
    desired = np.eye(len(model.vocabulary))[labels]
    regularized = features.T @ features + .0001 * np.eye(features.shape[1])
    model.readout = np.linalg.solve(regularized, features.T @ desired).T.astype(np.float32) * 10
    return {
        "total": len(states),
        "distinct_vectors": len({s.tobytes() for s in states}),
        "rank": int(np.linalg.matrix_rank(features)),
        "max_state_phase_accuracy": sum(Counter(row[2] for row in group).most_common(1)[0][1]
                                        for group in groups.values()),
        "collisions": [group for group in groups.values() if len(group) > 1],
        "fixed": fixed,
        "ridge": objective(model, laws, batch),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Extracted evidence directory")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = {}
    for run, folder in (("original_200", "ca-cb"), ("original_1000", "research/budget-1000"),
                        ("guard_200", "research/guard-200")):
        for name in ("Ca", "Cb"):
            path = args.root / folder / name / "model.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            laws = saved["executable_formulas"]
            cases = {"saved": (Completer, laws)}
            if run == "original_200":
                cases.update(residual=(ResidualCompleter, laws), identity=(Completer, (X,) * CYCLE))
            for tag, (model_class, formulas) in cases.items():
                result[f"{run}_{name}_{tag}"] = probe(model_class(saved["vocabulary"], saved["seed"]), formulas)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
