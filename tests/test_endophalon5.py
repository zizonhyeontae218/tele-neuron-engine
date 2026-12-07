import json

import numpy as np

from tele_neuron.endophalon_bleep2_redesign.runtime import RedesignModel
from tele_neuron.endophalon5.experiment import PROBES, program, score, split_pairs
from tele_neuron.endophalon5.head import gradients, initialize
from tele_neuron.endophalon5.isa import ADD, START, SUB, Command, word_steps, word_targets
from tele_neuron.endophalon5.physical import PhysicalSession, Reservoir
from tele_neuron.endophalon5.runtime import Interpreter, Model
from tele_neuron.endophalon5.transitions import TransitionHead, TransitionModel, rollout


def source():
    return RedesignModel.load("models/endophalon_bleep2_redesign/model.json").reservoir.to_payload()


def test_four_bit_words_and_operand_pair_separation():
    for op in ("add", "sub"):
        for a in range(16):
            for b in range(16):
                result = word_targets(word_steps(op, a, b, 4))
                low = sum(int(bit) << i for i, bit in enumerate(result[:, 0]))
                expected = a + b if op == "add" else a - b
                flag = expected >= 16 if op == "add" else expected < 0
                assert (low, result[-1, 1]) == (expected & 15, int(flag))
    for op, pairs in PROBES.items():
        for off in (0, 2):
            a, b = [word_steps(op, *pair, 4) for pair in pairs[off:off+2]]
            assert a[2:] == b[2:]
            assert np.any(word_targets(a)[-1, :2] != word_targets(b)[-1, :2])
        partitions = [set(group[op]) for group in split_pairs(98500).values()]
        assert tuple(map(len, partitions)) == (160, 48, 48)
        assert len(set.union(*partitions)) == 256
        assert set(pairs) <= partitions[-1]


def test_observation_expansion_leaves_the_physical_trajectory_exact():
    raw = source()
    regular = PhysicalSession(Reservoir(raw, "woven_bridge", 32), (91,))
    expanded = PhysicalSession(Reservoir(raw, "woven_bridge", 48), (91,))
    modular = Reservoir(raw, "modular", 48)
    assert modular.network.nodes == 432 and modular.config.slow.sum() == 144
    steps = word_steps("add", 15, 1, 4)
    for step in steps:
        x = regular.step([step])[0]
        y = expanded.step([step])[0]
        np.testing.assert_array_equal(x.features, y.features[:32])
    np.testing.assert_array_equal(regular.positions, expanded.positions)
    np.testing.assert_array_equal(regular.velocities, expanded.velocities)


def test_mixed_program_whole_word_gate_scores_last_flag():
    raw = program("mixed", 1, 102000, 64, split_pairs(98500)["test"])
    data = {name: value[None] for name, value in raw.items()}
    perfect = data["targets"][:, 4:].copy()
    out = score(data, perfect, 4)
    assert all(row["exact_word"]["accuracy"] == 1 for row in out["arithmetic"].values())
    last = np.flatnonzero((raw["ops"] == 17) & (raw["digit"] == 3))[0] - 4
    perfect[0, last, 1] ^= 1
    scored = score(data, perfect, 4)
    assert scored["arithmetic"]["add"]["exact_word"]["accuracy"] < 1
    assert scored["arithmetic"]["add"]["result_bits"]["accuracy"] == 1


def test_masked_gradient_and_shared_clock_restore(tmp_path):
    rng = np.random.default_rng(13)
    delta, current = rng.normal(size=(2, 7, 48))
    labels = rng.integers(0, 2, (7, 2))
    weights = np.ones((7, 2))
    weights[1::2, 1] = 0
    head = initialize(delta, current, rng)
    deriv = gradients(head, delta, current, labels, weights)

    def loss():
        probabilities = head.layers(delta, current)[-1]
        return -(weights * (labels*np.log(probabilities) + (1-labels)*np.log1p(-probabilities))).sum()/len(labels)

    for name, param in head.parameters.items():
        index = np.unravel_index(np.abs(deriv[name]).argmax(), param.shape)
        original = param[index]
        param[index] = original + 1e-5
        plus = loss()
        param[index] = original - 1e-5
        minus = loss()
        param[index] = original
        np.testing.assert_allclose((plus-minus)/2e-5, deriv[name][index], atol=1e-8)
    model = Model(Reservoir(source(), "modular", 48), head, {})
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model.to_payload()))
    live = Model.load(path).session()
    assert live.execute("A xor 1 0").event == 0
    for step in word_steps("sub", 0, 1, 4)[:3]:
        live.step([step])
    restored = Interpreter.restore(live.model, json.loads(json.dumps(live.snapshot())))
    a, b = live.step([Command("B", "sub_bit", 0, 0)])[0], restored.step([Command("B", "sub_bit", 0, 0)])[0]
    assert (a.score, a.flag_score) == (b.score, b.flag_score)
    assert live.snapshot() == restored.snapshot()


def test_transition_rollout_uses_only_preceding_predicted_flag_and_resets_per_stream():
    ops = np.array([[START, ADD, ADD, START, ADD], [START, SUB, 0, SUB, SUB]])
    tables = np.broadcast_to([0.1, 0.9, 0.9, 0.9], (*ops.shape, 4))
    scores = rollout(ops, np.full(ops.shape, .7), tables)
    np.testing.assert_array_equal(scores[..., 0] >= .5,
                                  [[0, 0, 1, 0, 0], [0, 0, 1, 0, 1]])
    np.testing.assert_array_equal(scores[..., 1] >= .5,
                                  [[0, 1, 1, 0, 1], [0, 1, 0, 1, 1]])


def test_transition_model_load_and_resume_with_nonzero_state(tmp_path):
    source_model = RedesignModel.load("models/endophalon_bleep2_redesign/model.json")
    previous = Model.load("models/endophalon5/serial/base48.json")
    head = TransitionHead.warm_start(previous.head)
    for key in ("output", "skip", "bias"):
        head.parameters[key][:] = 0.
    head.parameters["bias"][:] = [-1., 1., 1., 1.]
    model = TransitionModel(previous.reservoir, head, {}, source_model.head, source_model.mode)
    path = tmp_path / "transition.json"
    path.write_text(json.dumps(model.to_payload()))
    loaded = Model.load(path)
    assert isinstance(loaded, TransitionModel) and loaded.fingerprint == model.fingerprint
    live = loaded.session()
    steps = word_steps("add", 7, 1, 4)
    live.step(steps[:1])
    assert live.step(steps[1:2])[0].flag == 1
    snap = json.loads(json.dumps(live.snapshot()))
    restored = type(live).restore(loaded, snap)
    assert snap["incoming"] == [True]
    for step in steps[2:]:
        actual, resumed = live.step([step])[0], restored.step([step])[0]
        assert actual.score == resumed.score and actual.bit == 1
    assert live.snapshot() == restored.snapshot()
