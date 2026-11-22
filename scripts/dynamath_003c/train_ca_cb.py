"""Train Ca, Cb or Cc on three first-word sentence-completion targets."""
import argparse
from functools import reduce
import json
from pathlib import Path
import random

import numpy as np

from chaos import CYCLE, EOS, FORMULAS, UNK, X, Completer, pool, words, evaluate

SENTENCES = (
    "우산을 챙겨서 비 오는 길을 걸어요.",
    "라면이 끓으면 불을 끄고 그릇에 담아요.",
    "고양이는 따뜻한 창가에서 조용히 잠들어요.",
)
DEPTH = 5
TRIALS = 20
SEED = 43


def compile_layers(layers, bottom_up):
    """Ca appends each formula inside x; Cb wraps the whole previous formula."""
    ordered = layers if bottom_up else reversed(layers)
    return reduce(lambda inner, outer: inner if outer == X else (
        outer if inner == X else ("compose", outer, inner)), reversed(list(ordered)), X)


def executable(stages, bottom_up):
    return tuple(compile_layers(layers, bottom_up) for layers in zip(*stages, strict=True))


def objective(model, laws, batch):
    state = np.zeros((len(batch), model.inputs.shape[1]), dtype=np.float32)
    tokens = batch[:, 0]
    tick = 0
    correct_so_far = np.ones(len(batch), dtype=bool)
    prefix = 0
    for target in batch.T[1:]:
        state, tick, logits = model.window(laws, state, tick, tokens)
        tokens = logits.argmax(axis=1)
        active = target >= 0
        correct = tokens == target
        prefix += int((correct_so_far & active & correct).sum())
        correct_so_far &= ~active | correct
        if not correct_so_far.any():
            break
    score = model.score(laws, batch)
    return dict(exact=int(correct_so_far.sum()), prefix_tokens=prefix, **score)


def rank(metrics):
    return metrics["exact"], metrics["prefix_tokens"], -metrics["ce"]


def snapshot(name, model, stages, laws, metrics):
    return {
        "model": name,
        "direction": "insert_into_all_x" if name != "Cb" else "wrap_all_x",
        "seed": model.seed,
        "vocabulary": model.vocabulary,
        "training_sentences": list(SENTENCES),
        "layer_formulas": stages,
        "executable_formulas": laws,
        "metrics": metrics,
        "outputs": [{"reference": sentence, "output": model.complete(laws, row[0], len(row)+3)}
                    for sentence, row in zip(SENTENCES, map(words, SENTENCES), strict=True)],
    }


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    temporary.replace(path)


def train(name, model, batch, steps, directory, reject_constant=False):
    directory.mkdir(parents=True)
    bottom_up = name != "Cb"
    one_slot = name == "Cc"
    rng = random.Random(SEED)
    stages = []
    laws = (X,)*CYCLE
    metrics = baseline = objective(model, laws, batch)
    accepted_steps = 0
    probes = np.linspace(-2, 2, 33, dtype=np.float32)
    with (directory/"trace.jsonl").open("w", encoding="utf-8") as trace:
        for step in range(1, steps+1):
            phase = (step-1)*DEPTH//steps
            if phase == len(stages):
                stages.append((X,)*CYCLE)
            fresh = pool(rng)
            rng.shuffle(fresh)
            layouts = [fresh[i:i+CYCLE] for i in range(0, FORMULAS, CYCLE)]
            layouts += [rng.sample(fresh, CYCLE) for _ in range(TRIALS-len(layouts))]
            before = stages[-1]
            if one_slot:
                # Keep the random draw schedule shared with Ca, then use twenty distinct laws.
                layouts = []
                for i, law in enumerate(fresh[:TRIALS]):
                    slot = ((step-1)*TRIALS+i) % CYCLE
                    layouts.append((*before[:slot], law, *before[slot+1:]))
            accepted = False
            for layout in layouts:
                candidate = [*stages[:-1], tuple(layout)]
                compiled = executable(candidate, bottom_up)
                score = objective(model, compiled, batch)
                if reject_constant and any(np.ptp(evaluate(law, probes)) < .001 for law in compiled):
                    continue
                if rank(score) > rank(metrics):
                    stages, laws, metrics = candidate, compiled, score
                    accepted = True
            accepted_steps += accepted
            row = dict(step=step, layer=phase+1, candidates=FORMULAS, layouts=TRIALS,
                       changed=accepted, metrics=metrics, active_layer_formulas=stages[-1],
                       changed_slots=[i for i,(old,new) in enumerate(zip(before, stages[-1], strict=True), 1)
                                      if old != new])
            trace.write(json.dumps(row, ensure_ascii=False)+"\n")
            trace.flush()
            if step == steps or step*DEPTH//steps > phase:
                save(directory/f"stage-{phase+1}.json", snapshot(name, model, stages, laws, metrics))
                print(name, step, "layer", phase+1, metrics, flush=True)
    result = snapshot(name, model, stages, laws, metrics)
    result.update(steps=steps, baseline=baseline, accepted_steps=accepted_steps,
                  layouts_per_step=TRIALS, replacement="one_slot" if one_slot else "whole_layer")
    save(directory/"model.json", result)
    return result


def report(results, directory):
    names = "·".join(r["model"] for r in results)
    lines = [f"# {names} 자동 실험 보고서", "",
             "서로 다른 첫 단어를 가진 한국어 문장 3개에서 얻은 훈련 결과입니다.",
             "완전 일치는 첫 단어 뒤의 토큰과 EOS가 모두 일치해야 합니다.", "",
             "| 모델 | 완전 일치 | 맞게 이어진 접두 토큰 | 정답 문맥 CE | 바뀐 스텝 |",
             "|---|---:|---:|---:|---:|"]
    for r in results:
        m = r["metrics"]
        lines.append(f"| {r['model']} | {m['exact']}/3 | {m['prefix_tokens']}/{m['tokens']} "
                     f"| {m['ce']:.5f} | {r['accepted_steps']}/{r['steps']} |")
    lines += ["", "입력·출력 벡터는 고정했고, 순위는 문장 완전 일치 → 접두 토큰 → "
               "정답 문맥 CE 순으로 정했습니다. 미학습 문장 일반화는 이 실험으로 판단할 수 없습니다."]
    lines.extend(["", "## 평가", ""])
    for r in results:
        depth = sum(any(tuple(law) != X for law in layer) for layer in r["layer_formulas"])
        m, b = r["metrics"], r["baseline"]
        outcomes = sum(row["output"]["eos"] for row in r["outputs"])
        lines.append(f"- {r['model']}: 실제 채택된 층 {depth}/{DEPTH}, "
                     f"초기 CE {b['ce']:.5f} → {m['ce']:.5f}, EOS {outcomes}/3.")
    if all(r["metrics"]["exact"] == 0 for r in results):
        lines.append("- 두 모델 모두 목표 문장을 한 개도 완성하지 못했습니다.")
    lines.append("- 이 비교는 고정 난수 입출력에서의 한 시드 결과입니다.")
    for r in results:
        lines += ["", f"## {r['model']} 실제 출력", ""]
        for row in r["outputs"]:
            generated = " ".join(row["output"]["tokens"])
            lines.append(f"- 정답 「{row['reference']}」 · 생성 「{generated}」 · EOS {row['output']['eos']}")
    text = "\n".join(lines)+"\n"
    (directory/"report.ko.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("work/ca-cb"))
    parser.add_argument("--models", nargs="+", choices=("Ca", "Cb", "Cc"), default=("Ca", "Cb"))
    parser.add_argument("--reject-constant", action="store_true")
    args = parser.parse_args()
    if args.steps < DEPTH:
        parser.error("each of the five layers needs at least one step")
    args.out.mkdir(parents=True)
    rows = list(map(words, SENTENCES))
    assert len({row[0] for row in rows}) == 3
    vocab = [EOS, UNK, *dict.fromkeys(word for row in rows for word in row)]
    model = Completer(vocab, SEED)
    batch = model.batches(rows)
    report([train(name, model, batch, args.steps, args.out/name, args.reject_constant) for name in args.models], args.out)


if __name__ == "__main__":
    main()
