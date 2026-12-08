"""Train or replay the bounded DynaMath 004 key/value recall pilot."""
import argparse
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
import random
import time

import torch
from torch.nn.functional import cross_entropy, one_hot

from dynamath.v002 import Config, Model, Session

SILENCE = 3
VALUES = tuple(range(9, 15))
VOCABULARY = ["USER", "BOT", "EOS", "SILENCE", "UNK", "key A", "key B",
              "query A", "query B", "red", "blue", "green", "white", "black",
              "yellow", "noise 0", "noise 1"]
VALIDATION_PAIRS = ((9, 10), (11, 12), (13, 14))
TEST_PAIRS = ((9, 11), (10, 13), (12, 14))
TRAIN_PAIRS = tuple(pair for pair in combinations(VALUES, 2)
                    if pair not in VALIDATION_PAIRS + TEST_PAIRS)
SPLITS = {
    "train": (TRAIN_PAIRS, range(6)),
    "validation": (VALIDATION_PAIRS, (2, 6, 11)),
    "test": (TEST_PAIRS, (3, 7, 12, 17)),
}


@dataclass(frozen=True)
class Case:
    values: tuple[int, int]
    reverse: int
    delay: int
    noise: int
    query: int

    @property
    def slots(self):
        first, second = self.reverse, 1 - self.reverse
        distractors = [None if i % 2 == 0 else 15 + (i // 2 + self.noise) % 2
                       for i in range(self.delay)]
        return [5 + first, self.values[first], 5 + second, self.values[second],
                *distractors, 7 + self.query]

    @property
    def answer(self):
        return self.values[self.query]


def cases(split):
    pairs, delays = SPLITS[split]
    return [Case(pair[::direction], reverse, delay, noise, query)
            for pair, direction, reverse, delay, noise, query in
            product(pairs, (1, -1), (0, 1), delays, (0, 1), (0, 1))]


def clean_forward(model, batch):
    """Teacher-forced inputs for training and a separate state diagnostic."""
    state, memory = model.zero(len(batch))
    before_query = []
    slots = [case.slots for case in batch]
    for i, tokens in enumerate(zip(*slots, strict=True)):
        if tokens[0] is not None:
            state = model.inject(state, tokens)
        tick = 3 * i
        state, memory, _ = model.step(state, memory, tick)
        state, memory, _ = model.step(state, memory, tick + 1)
        first = model.logits(state)
        features = torch.cat((state, memory), dim=1)
        state, memory, _ = model.step(state, memory, tick + 2)
        second = model.logits(state)
        if i == len(slots[0]) - 1:
            return torch.stack(before_query + [second]), first, features
        before_query.extend((first, second))
    raise RuntimeError("No query slot")


def train(seed, updates, seconds):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dataset = cases("train")
    by_delay = [[case for case in dataset if case.delay == delay] for delay in range(6)]
    model = Model(Config(vocabulary=VOCABULARY, memories=1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    start = time.monotonic()
    history = []
    completed = 0
    for step in range(1, updates + 1):
        if time.monotonic() - start >= seconds:
            break
        batch = rng.choices(rng.choice(by_delay), k=32)
        quiet, answer, _ = clean_forward(model, batch)
        silence_targets = torch.full((quiet.shape[0] * len(batch),), SILENCE)
        response_targets = torch.tensor([case.answer for case in batch])
        loss = 0.5 * (cross_entropy(quiet.flatten(0, 1), silence_targets)
                      + cross_entropy(answer, response_targets))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        completed = step
        if step == 1 or step % 50 == 0 or step == updates:
            history.append({"step": step, "loss": loss.item()})
    metadata = {"seed": seed, "completed_updates": completed,
                "requested_updates": updates, "seconds": time.monotonic() - start,
                "history": history}
    return model.eval(), metadata


def fifo_recall(model, case, reset="preserve"):
    session = Session(model)
    slots = case.slots
    for index, token in enumerate(slots):
        is_query = index == len(slots) - 1
        if is_query:
            query_tick = session.t
            initial_state, initial_memory = model.zero()
            if reset in ("S", "both"):
                session.s = initial_state
            if reset in ("m", "both"):
                session.m = initial_memory
        if token is not None:
            session.enqueue([token])
        for _ in range(3):
            session.tick()
    query_admitted = session.log[query_tick]["admitted"] == (slots[-1], "external")
    early = any(tick < query_tick for tick, _ in session.events)
    output = [token for tick, token in session.events if tick > query_tick]
    return {"correct": query_admitted and not early and output == [case.answer],
            "early": early, "omitted": not output, "query_admitted": query_admitted,
            "output": output}


def summarize(rows):
    groups = {"question": {}, "binding": {}}
    for case, row in rows:
        common = (case.reverse, case.delay, case.noise)
        groups["question"].setdefault((case.values, *common), []).append(row["correct"])
        key = (tuple(sorted(case.values)), case.query, *common)
        groups["binding"].setdefault(key, []).append(row["correct"])
    summary = {"total": len(rows)}
    for key in ("correct", "early", "omitted", "query_admitted"):
        summary[key] = sum(row[key] for _, row in rows)
    for name, pairs in groups.items():
        assert all(len(pair) == 2 for pair in pairs.values())
        summary[f"{name}_pairs"] = {"correct": sum(all(pair) for pair in pairs.values()),
                                    "total": len(pairs)}
    return summary


def clean_states(model, items):
    labels, logits, states = [], [], []
    for delay in sorted({case.delay for case in items}):
        batch = [case for case in items if case.delay == delay]
        _, output, features = clean_forward(model, batch)
        labels.extend(case.answer for case in batch)
        logits.append(output)
        states.append(features)
    return torch.tensor(labels), torch.cat(logits), torch.cat(states).double()


@torch.no_grad()
def evaluate(model, split):
    items = cases(split)
    result = {}
    for reset in ("preserve", "S", "m", "both"):
        rows = [(case, fifo_recall(model, case, reset)) for case in items]
        result[reset] = summarize(rows)
        if reset == "preserve":
            result["by_delay"] = {delay: summarize([(case, row) for case, row in rows
                                                    if case.delay == delay])
                                  for delay in SPLITS[split][1]}
            result["preserve_cases"] = [{"case": vars(case), "answer": case.answer, **row}
                                        for case, row in rows]
    labels, logits, features = clean_states(model, items)
    train_labels, _, train_features = clean_states(model, cases("train"))
    targets = one_hot(train_labels, len(VOCABULARY)).double()
    regularizer = 0.001 * torch.eye(train_features.shape[1], dtype=torch.double)
    weights = torch.linalg.solve(train_features.T @ train_features + regularizer,
                                 train_features.T @ targets)
    result["teacher_forced_diagnostic"] = {
        "total": len(labels), "native_argmax": int((logits.argmax(1) == labels).sum()),
        "ridge_argmax": int(((features @ weights).argmax(1) == labels).sum()),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train-seed", type=int)
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--updates", type=int, default=600, choices=range(1, 601), metavar="1..600")
    parser.add_argument("--seconds", type=int, default=300, choices=range(1, 301), metavar="1..300")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    if args.train_seed is not None and args.split != "validation":
        parser.error("select checkpoints by validation before replaying the test split")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.checkpoint:
        model, metadata = Model.load(args.checkpoint)
        metadata = metadata["pilot"]
    else:
        model, metadata = train(args.train_seed, args.updates, args.seconds)
        model.save(args.out / "checkpoint.pt", pilot=metadata)
    evaluation = evaluate(model, args.split)
    result = {"torch": torch.__version__, "split": args.split,
              "training": metadata, "evaluation": evaluation}
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"training": metadata, "preserve": evaluation["preserve"],
                      "diagnostic": evaluation["teacher_forced_diagnostic"]}))


if __name__ == "__main__":
    main()
