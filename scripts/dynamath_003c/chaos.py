"""Discrete formula search for a six-tick Korean sentence completer."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np

X = ("x",)
EOS, UNK = "<EOS>", "<UNK>"
UNARY = {"sin": np.sin, "cos": np.cos, "tanh": np.tanh,
         "square": np.square, "neg": np.negative, "sigmoid": lambda x: 1 / (1 + np.exp(-x))}
BINARY = {"add": np.add, "mul": np.multiply, "sub": np.subtract}
FORMULAS, CYCLE, READ_EVERY = 60, 6, 3


def words(text):
    return re.findall(r"\w+|[^\w\s]", text.casefold())


def evaluate(tree, x):
    op, *args = tree
    if op == "x":
        return x
    if op == "compose":
        outer, inner = args
        return evaluate(outer, evaluate(inner, x))
    values = [evaluate(arg, x) for arg in args]
    value = UNARY[op](*values) if op in UNARY else BINARY[op](*values)
    return np.clip(value, -2.0, 2.0)


def inputs(tree, path=()):
    if tree[0] == "x":
        return [path]
    return [p for i, child in enumerate(tree[1:], 1) for p in inputs(child, (*path, i))]


def insert(tree, path, subtree):
    if not path:
        assert tree[0] == "x"
        return subtree
    i, *rest = path
    return (*tree[:i], insert(tree[i], rest, subtree), *tree[i+1:])


def size(tree):
    return 1 + sum(size(child) for child in tree[1:])


def pool(rng):
    def draw(depth):
        if depth == 0 or (depth < 3 and rng.random() < .32):
            return X
        op = rng.choice([*UNARY, *BINARY])
        return (op, *(draw(depth-1) for _ in range(1 if op in UNARY else 2)))

    found = set()
    ordered = []
    while len(ordered) < FORMULAS:
        tree = draw(3)
        if tree != X and tree not in found:
            found.add(tree)
            ordered.append(tree)
    return ordered


@dataclass
class Completer:
    vocabulary: list[str]
    seed: int = 43

    def __post_init__(self):
        self.ids = {w: i for i, w in enumerate(self.vocabulary)}
        rng = np.random.default_rng(self.seed)
        shape = (len(self.vocabulary), 48)
        self.readout = rng.normal(size=shape).astype(np.float32) / np.sqrt(np.float32(shape[1]))
        self.inputs = rng.normal(0, .4, size=shape).astype(np.float32)

    def window(self, laws, state, tick, tokens):
        state = np.clip(state + self.inputs[tokens], -2.0, 2.0)
        for _ in range(READ_EVERY):
            state = evaluate(laws[tick % CYCLE], state)
            tick += 1
        return state, tick, state @ self.readout.T

    def batches(self, sentences):
        ids = [[self.ids.get(w, 1) for w in row] + [0] for row in sentences]
        length = max(map(len, ids))
        padded = np.full((len(ids), length), -1, dtype=np.int32)
        for j, row in enumerate(ids):
            padded[j, :len(row)] = row
        return padded

    def score(self, laws, batch):
        state = np.zeros((len(batch), self.inputs.shape[1]), dtype=np.float32)
        tick = total = hit = 0
        loss = 0.0
        for before, target in zip(batch.T[:-1], batch.T[1:]):
            state, tick, logits = self.window(laws, state, tick, np.maximum(before, 0))
            mask = target >= 0
            pred, wanted = logits[mask], target[mask]
            loss += float((np.logaddexp.reduce(pred, axis=1) - pred[np.arange(len(wanted)), wanted]).sum())
            hit += int((pred.argmax(axis=1) == wanted).sum())
            total += len(wanted)
        return {"ce": loss/total, "accuracy": hit/total, "tokens": total}

    def complete(self, laws, first_word, limit):
        state = np.zeros((1, self.inputs.shape[1]), dtype=np.float32)
        tick = 0
        token = self.ids.get(first_word, 1)
        generated = []
        for _ in range(limit):
            state, tick, logits = self.window(laws, state, tick, [token])
            token = int(logits[0].argmax())
            if token == 0:
                return {"tokens": [first_word, *generated], "eos": True, "ticks": tick}
            generated.append(self.vocabulary[token])
        return {"tokens": [first_word, *generated], "eos": False, "ticks": tick}


def search(model, training, validation, steps, trials, seed):
    rng = random.Random(seed)
    laws = best_laws = (X,) * CYCLE
    holdout = model.batches(validation)
    batch = model.batches(training)
    unchanged = model.score(laws, holdout)
    best = float("inf")
    flat_best = None
    trace = []
    for step in range(1, steps + 1):
        fresh = pool(rng)
        rng.shuffle(fresh)
        # The first ten layouts use every candidate; additional layouts resample the order.
        layouts = [fresh[i:i+CYCLE] for i in range(0, FORMULAS, CYCLE)]
        layouts += [rng.sample(fresh, CYCLE) for _ in range(trials - len(layouts))]
        best_trial = None
        for order in layouts:
            sites = [] if step == 1 else [rng.choice(inputs(tree)) for tree in laws]
            proposed = tuple(order) if step == 1 else tuple(
                insert(prev, path, new) for prev, path, new in zip(laws, sites, order, strict=True))
            score = model.score(proposed, batch)
            flat_score = score if step == 1 else model.score(order, batch)
            if flat_best is None or flat_score["ce"] < flat_best[0]["ce"]:
                flat_best = flat_score, tuple(order)
            if best_trial is None or score["ce"] < best_trial[0]["ce"]:
                best_trial = score, proposed, sites, order
        train_score, laws, sites, order = best_trial
        if train_score["ce"] < best:
            best, best_laws = train_score["ce"], laws
        record = dict(step=step, generated=FORMULAS, evaluated=len(layouts), train=train_score,
                      validation=model.score(laws, holdout), nodes=sum(map(size, laws)),
                      insertion_paths=sites, inserted=order, formula_pool=fresh, laws=laws)
        trace.append(record)
        print(f"{step:02}: train CE {train_score['ce']:.4f}  validation CE "
              f"{record['validation']['ce']:.4f}  nodes {record['nodes']}", flush=True)
    flat_score, flat_laws = flat_best
    flat = {"train": flat_score, "validation": model.score(flat_laws, holdout),
            "nodes": sum(map(size, flat_laws)), "laws": flat_laws}
    return laws, best_laws, trace, unchanged, flat


def corpus(path):
    unique = dict.fromkeys(tuple(words(line)) for line in path.read_text(encoding="utf-8-sig").splitlines())
    return [row for row in unique if len(row) >= 2]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--train", type=Path, required=True)
    fit.add_argument("--validation", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.add_argument("--steps", type=int, default=10)
    fit.add_argument("--trials", type=int, default=20)
    fit.add_argument("--seed", type=int, default=43)
    complete = sub.add_parser("complete")
    complete.add_argument("model", type=Path)
    complete.add_argument("first_word")
    complete.add_argument("--limit", type=int, default=12)
    args = cli.parse_args()
    if args.command == "complete":
        first = words(args.first_word)
        if len(first) != 1 or args.limit < 1:
            cli.error("provide exactly one word and a positive limit")
        saved = json.loads(args.model.read_text(encoding="utf-8"))
        model = Completer(saved["vocabulary"], saved["seed"])
        laws = saved["executable_formulas"] if "executable_formulas" in saved else saved["best_laws"]
        print(json.dumps(model.complete(laws, first[0], args.limit), ensure_ascii=False))
        return
    training, validation = corpus(args.train), corpus(args.validation)
    if not training or not validation or set(training) & set(validation):
        cli.error("training and validation need nonempty, disjoint sentence sets")
    if args.steps < 1 or args.trials < FORMULAS // CYCLE:
        cli.error("steps must be positive and at least 10 trials are required to cover all 60 candidates")
    vocabulary = [EOS, UNK, *(word for word, _ in Counter(w for row in training for w in row).most_common(254))]
    model = Completer(vocabulary, args.seed)
    laws, best_laws, trace, unchanged, flat = search(model, training, validation, args.steps, args.trials, args.seed)
    examples = [{"reference": row, "generated": model.complete(best_laws, row[0], 12)}
                for row in validation[:16]]
    # Count target tokens directly, excluding padding; Laplace-smoothed word-frequency control.
    train_ids = model.batches(training)[:, 1:]
    counts = np.bincount(train_ids[train_ids >= 0], minlength=len(vocabulary)) + 1
    test_ids = model.batches(validation)[:, 1:]
    targets = test_ids[test_ids >= 0]
    baseline_ce = float(-np.log(counts[targets]/counts.sum()).mean())
    result = dict(seed=args.seed, vocabulary=vocabulary, final_laws=laws, best_laws=best_laws,
                  train_sentences=len(training), validation_sentences=len(validation),
                  validation_unknown_rate=float((targets==1).mean()),
                  corpus_hashes={k: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for k,p in (("train",args.train),("validation",args.validation))},
                  baseline_validation=unchanged, flat_control=flat, unigram_validation_ce=baseline_ce,
                  trace=trace, examples=examples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
