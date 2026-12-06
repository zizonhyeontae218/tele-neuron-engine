import json
from pathlib import Path

import numpy as np
import pytest

from tele_neuron.endophalon3_software.session import Session
from tele_neuron.endophalon_bleem_followup.runtime import FollowupReservoir, shared_instruction
from tele_neuron.endophalon_bleep2.physical import Bleep2Reservoir


@pytest.fixture(scope="module")
def base_config():
    path = Path(__file__).resolve().parents[1] / "models/endophalon3_software/B.json"
    return json.loads(path.read_text())["config"]


def test_control_adds_zones_and_preserves_the_previous_physics(base_config):
    previous = FollowupReservoir(base_config, (9, 8, 6), (0.68, 0.62, 0.50))
    control = Bleep2Reservoir(base_config, {"profile": "coverage_control"})
    old, new = Session(previous, (9,)), Session(control, (9,))
    for operation in ("xor", "recall_b1", "recall_b2"):
        instruction = [shared_instruction(operation, 0, 1, extended=True)]
        before, after = old.step(instruction)[0], new.step(instruction)[0]
        assert after.features.shape == (32,)
        np.testing.assert_array_equal(before.features, after.features[:16])
        np.testing.assert_array_equal(old.positions, new.positions)
        np.testing.assert_array_equal(old.velocities, new.velocities)


@pytest.mark.parametrize("profile", ["layered_memory", "operand_memory"])
def test_redesign_stays_shared_and_replays_after_save(base_config, profile):
    reservoir = Bleep2Reservoir(base_config, {"profile": profile})
    assert len(reservoir.config.ops) == 16
    assert len(reservoir.config.channels) == 7
    assert reservoir.network.nodes == 432
    assert 0 < reservoir.config.slow.sum() < reservoir.network.nodes
    assert reservoir.config.theta_init.damping_slow > reservoir.config.theta_init.damping
    a = Session(reservoir, (15,))
    step = [shared_instruction("nand", 1, 0, extended=True)]
    assert a.step(step)[0].output is None
    wire = json.loads(json.dumps(reservoir.to_payload()))
    reconstructed = Bleep2Reservoir(**wire)
    b = Session.restore(reconstructed, json.loads(json.dumps(a.snapshot())))
    for operation in ("implies", "recall2", "recall_b2"):
        next_step = [shared_instruction(operation, 0, 1, extended=True)]
        actual = a.step(next_step)[0]
        restored = b.step(next_step)[0]
        assert actual.features.shape == (32,)
        np.testing.assert_array_equal(actual.features, restored.features)
    assert a.clock == b.clock == 32 + 4 * 16


def test_geometry_override_has_fixed_shape(base_config):
    original = Bleep2Reservoir(base_config, {"profile": "coverage_control"})
    centers = np.asarray(original.config.theta_init.readout_centers) / original.config.space_size
    centers[0, 0] = 0.45
    custom = Bleep2Reservoir(base_config, {"profile": "coverage_control", "readout_centers": centers.tolist()})
    assert custom.config.theta_init.readout_centers[0][0] == pytest.approx(0.45 * custom.config.space_size[0])
    with pytest.raises(ValueError, match="32 normalized XYZ"):
        Bleep2Reservoir(base_config, {"profile": "coverage_control", "readout_centers": centers[:-1].tolist()})
