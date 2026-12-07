import json

import numpy as np
import pytest

from tele_neuron.endophalon3_software.isa import Instruction
from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon_bleem.runtime import BleemModel, BleemSession, stream_deltas
from tele_neuron.endophalon_bleem.training import epochs


def test_relative_input_starts_at_zero_for_each_stream():
    observations = np.array([[[10.0, 20.0], [12.0, 15.0]], [[30.0, 4.0], [29.0, 8.0]]])
    expected = [[[0.0, 0.0], [2.0, -5.0]], [[0.0, 0.0], [-1.0, 4.0]]]
    np.testing.assert_array_equal(stream_deltas(observations), expected)


def test_bleem_reload_preserves_each_streams_previous_readout(tmp_path):
    module = Module.load("models/endophalon3_software/B.json")
    rng = np.random.default_rng(7)
    training = rng.normal(size=(12, module.config.zones))
    labels = (training[:, :1] > 0).astype(float)
    settings = {"hidden": [4, 4], "epochs": 2, "batch_size": 4, "learning_rate": 0.001}
    _, head = list(epochs(training, labels, settings, seed=5))[-1]
    model = BleemModel(module.raw, head, {})
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model.to_payload()))
    loaded = BleemModel.load(path)
    session = BleemSession(loaded, (7, 8))
    first = session.step([Instruction("B", "xor", 1, 0), Instruction("B", "or", 0, 0)])
    np.testing.assert_array_equal([row.score for row in first], head.scores(np.zeros((2, 16)))[:, 0])

    snapshot = json.loads(json.dumps(session.snapshot()))
    restored = BleemSession.restore(loaded, snapshot)
    inputs = [Instruction("B", "and", 1, 1), Instruction("B", "recall2", 0, 1)]
    second = session.step(inputs)
    resumed = restored.step(inputs)
    expected = head.scores(np.array([row.features for row in second])
                           - np.array([row.features for row in first]))[:, 0]
    np.testing.assert_array_equal([row.score for row in second], expected)
    np.testing.assert_array_equal([row.score for row in resumed], expected)
    assert session.snapshot() == restored.snapshot()

    snapshot["previous"] = [[0.0] * 16]
    with pytest.raises(ValueError, match="prior Bleem observation"):
        BleemSession.restore(loaded, snapshot)
