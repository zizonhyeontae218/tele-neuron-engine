"""Validate physical connectivity, bilinear training, and saved inference."""

import json

import numpy as np

from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon_bleep2.runtime import Bleep2Session
from tele_neuron.endophalon_bleep2_redesign.head import SHAPES, _initialize, fit_epochs, gradients
from tele_neuron.endophalon_bleep2_redesign.physical import PROFILES, RedesignReservoir
from tele_neuron.endophalon_bleep2_redesign.runtime import RedesignModel


def test_redesign_physics_is_one_connected_32_zone_reservoir():
    base = Module.load("models/endophalon3_software/B.json")
    for profile in PROFILES:
        reservoir = RedesignReservoir(base.raw, profile)
        graph = reservoir.network
        assert graph.nodes == 432 and reservoir.config.zones == 32
        adjacency = [[] for _ in range(graph.nodes)]
        for a, b in zip(graph.left, graph.right):
            adjacency[a].append(b)
            adjacency[b].append(a)
        seen, queue = {0}, [0]
        for parent in queue:
            for child in adjacency[parent]:
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
        assert len(seen) == graph.nodes
        assert len(set(reservoir.config.theta_init.readout_centers)) == 32
        assert 0 < reservoir.config.slow.sum() < graph.nodes
        assert RedesignReservoir(**reservoir.to_payload()).fingerprint == reservoir.fingerprint


def test_bilinear_gradient_and_budget_matched_parameter_count():
    rng = np.random.default_rng(98301)
    x, z = rng.normal(size=(5, 32)), rng.normal(size=(5, 32))
    y = (x[:, :1] > 0).astype(float)
    w = np.linspace(.6, 1.4, len(y))[:, None]
    head = _initialize(x, z, rng)
    derivative = gradients(head, x, z, y, w)
    assert sum(np.prod(shape) for shape in SHAPES.values()) == 16641
    h = 1e-5

    def loss():
        p = head.layers(x, z)[-1]
        return (-w * (y * np.log(p) + (1 - y) * np.log1p(-p))).mean()

    for name, param in head.parameters.items():
        index = np.unravel_index(np.argmax(np.abs(derivative[name])), param.shape)
        old = param[index]
        param[index] = old + h
        plus = loss()
        param[index] = old - h
        minus = loss()
        param[index] = old
        np.testing.assert_allclose((plus - minus) / (2*h), derivative[name][index], atol=1e-8)


def test_redesign_checkpoint_restores_single_ab_stream(tmp_path):
    base = Module.load("models/endophalon3_software/B.json")
    reservoir = RedesignReservoir(base.raw, "isolated_banks")
    rng = np.random.default_rng(27)
    x, z = rng.normal(size=(8, 32)), rng.normal(size=(8, 32))
    settings = {"epochs": 2, "batch_size": 4, "current_drop": .1, "learning_rate": .001, "l2": 1e-5}
    _, head = list(fit_epochs(x, z, x[:, :1] > 0, np.ones(len(x)), np.zeros(len(x), dtype=bool), settings, 3))[-1]
    model = RedesignModel(reservoir, head, {}, "fused")
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model.to_payload()))
    loaded = RedesignModel.load(path)
    assert model.fingerprint == loaded.fingerprint
    session = loaded.session()
    assert session.execute("A xor 1 0").event == 0
    assert session.execute("B recall_b2 0 1").event == 1
    other = Bleep2Session.restore(loaded, json.loads(json.dumps(session.snapshot())))
    assert other.execute("recall2 0 1").score == session.execute("recall2 0 1").score
    assert other.snapshot() == session.snapshot()
