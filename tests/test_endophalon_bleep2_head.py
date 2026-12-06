import json

import numpy as np
import pytest

from tele_neuron.endophalon_bleep2.head import Bleep2Head, _gradients, _initialize, fit_epochs


def test_relative_head_gradient_includes_context_modulation():
    rng = np.random.default_rng(123)
    delta = rng.normal(size=(5, 32))
    current = rng.normal(size=(5, 32))
    target = rng.integers(0, 2, size=(5, 1))
    weights = rng.uniform(0.5, 1.5, size=(5, 1))
    head = _initialize(delta, current, (4, 5), rng)
    delta = (delta - head.delta_mean) / head.delta_scale
    current = (current - head.current_mean) / head.current_scale
    gradients = _gradients(head, delta, current, target, weights)

    def loss():
        logits = head._forward(delta, current).logits
        return np.mean(weights * (np.logaddexp(0, logits) - target * logits))

    for name, value in head.parameters.items():
        index = np.unravel_index(np.argmax(np.abs(gradients[name])), value.shape)
        base = value[index]
        value[index] = base + 1e-6
        high = loss()
        value[index] = base - 1e-6
        low = loss()
        value[index] = base
        assert (high - low) / 2e-6 == pytest.approx(gradients[name][index], abs=1e-7)


def test_fit_and_reload_is_deterministic_and_supports_context_ablation():
    rng = np.random.default_rng(7)
    delta = rng.normal(size=(256, 32))
    current = rng.normal(size=(256, 32))
    labels = (delta[:, 0] + current[:, 0] > 0).astype(float)
    weights = np.where(labels > 0, 1.1, 0.9)
    settings = {"hidden": [14, 12], "epochs": 10, "batch_size": 32, "learning_rate": 0.01}
    saved = []
    for _ in range(2):
        training = list(fit_epochs(delta, current, labels, weights, settings, seed=5))
        assert [epoch for epoch, _ in training] == list(range(1, 11))
        _, model = training[-1]
        saved.append(json.loads(json.dumps(model.to_payload())))

    assert saved[0] == saved[1]
    restored = Bleep2Head.from_payload(saved[0])
    np.testing.assert_array_equal(model.scores(delta, current), restored.scores(delta, current))
    mean_context = np.broadcast_to(restored.current_mean, current.shape)
    np.testing.assert_array_equal(restored.scores(delta), restored.scores(delta, mean_context))
    assert np.mean((restored.scores(delta, current)[:, 0] >= 0.5) == labels) > 0.85

    broken = json.loads(json.dumps(saved[0]))
    broken["delta_scale"][0] = 0
    with pytest.raises(ValueError, match="scales"):
        Bleep2Head.from_payload(broken)
