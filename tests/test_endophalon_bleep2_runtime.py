import json

import numpy as np
import pytest

from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon_bleep2.experiment import causal_metrics, paired_observations
from tele_neuron.endophalon_bleep2.head import fit_epochs
from tele_neuron.endophalon_bleep2.physical import Bleep2Reservoir
from tele_neuron.endophalon_bleep2.runtime import Bleep2Model, Bleep2Session


def test_shared_session_reloads_and_retains_one_observation(tmp_path):
    base = Module.load("models/endophalon3_software/B.json")
    reservoir = Bleep2Reservoir(base.raw, {"profile": "layered_memory"})
    inputs = np.random.default_rng(25).normal(size=(8, 32))
    settings = {"epochs": 1, "hidden": [4, 4], "batch_size": 4, "learning_rate": .001}
    _, head = next(fit_epochs(inputs, inputs, inputs[:, :1] > 0, None, settings, seed=4))
    model = Bleep2Model(reservoir, head, {})
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model.to_payload()))
    loaded = Bleep2Model.load(path)
    session = loaded.session()
    first = session.execute("A xor 1 0")
    second = session.execute("B recall_b2 0 1")
    assert session.physical.clock == 32 + 2 * 16
    assert (first.event, second.event) == (0, 1)
    snapshot = json.loads(json.dumps(session.snapshot()))
    restored = Bleep2Session.restore(loaded, snapshot)
    assert restored.execute("xor_cross 1 0").score == session.execute("xor_cross 1 0").score
    assert restored.snapshot() == session.snapshot()
    with pytest.raises(ValueError):
        session.execute("A recall_b2 0 1")


def test_counterfactual_labels_only_follow_the_target_bit():
    base = Module.load("models/endophalon3_software/B.json")
    reservoir = Bleep2Reservoir(base.raw, {"profile": "operand_memory"})
    data = paired_observations(reservoir, {
        "interventions": {"test": [95000, 2], "event": 5},
        "workers": 1, "streams_per_job": 2,
    }, "test")
    assert data["delta"].shape == data["current"].shape == (8, 2, 32)
    assert len(set(data["ops"])) == 2
    np.testing.assert_array_equal(data["targets"][:, 0], [0, 0, 0, 0, 1, 1, 1, 1])
    metrics = causal_metrics(lambda delta, current: data["targets"].reshape(-1, 1), data)
    for stats in metrics.values():
        assert stats["both_correct"] == stats["target_flip_rate"] == 1.0
        assert stats["previous_distractor_flip_rate"] == stats["current_distractor_flip_rate"] == 0.0
