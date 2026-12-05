import numpy as np

from tele_neuron.endophalon3_software.isa import Instruction, OPS
from tele_neuron.endophalon_bleem.runtime import BleemModel
from tele_neuron.endophalon_bleem_followup.runtime import (
    EXTENDED_OPS, FollowupModel, FollowupReservoir, extended_targets, shared_instruction,
)


def test_extended_isa_keeps_the_legacy_channels_and_labels():
    for op in OPS:
        legacy = Instruction("B", op, 1, 0).encode()
        signal = shared_instruction(op, 1, 0, extended=True).encode()
        np.testing.assert_array_equal(signal[:-1], legacy)
        assert signal[-1] == 0
    assert shared_instruction("recall_b2", 0, 0, extended=True).encode()[-1] == 1
    ids = np.array([0, 0, EXTENDED_OPS.index("recall_b2"), EXTENDED_OPS.index("xor_cross")])
    np.testing.assert_array_equal(extended_targets(ids, np.array([0, 0, 1, 1]),
                                                   np.array([1, 0, 1, 0])), [1, 0, 1, 0])


def test_legacy_profiles_share_a_single_bleem_clock():
    source = BleemModel.load("models/endophalon_bleem/model.json")
    model = FollowupModel(FollowupReservoir(source.reservoir.raw, (6, 6, 4), None), source.head, {})
    session = model.session()
    outputs = [session.execute(line) for line in ("A xor 1 0", "B parity3w 0 0", "A recall2 1 0")]
    assert [row.event for row in outputs] == [0, 1, 2]
    assert session.physical.clock == 32 + 3 * 16
    restored = type(session).restore(model, session.snapshot())
    resumed = restored.execute("B and 1 1")
    assert resumed.score == session.execute("B and 1 1").score


def test_expanded_reservoir_preserves_timing_and_accepts_four_bit_opcodes():
    source = BleemModel.load("models/endophalon_bleem/model.json")
    reservoir = FollowupReservoir(source.reservoir.raw, (9, 8, 6), (0.68, 0.62, 0.5))
    model = FollowupModel(reservoir, source.head, {})
    assert reservoir.network.nodes == 432
    assert reservoir.config.zones == 16
    assert len(reservoir.config.theta_init.stimulus_points) == 7
    session = model.session()
    for line in ("A xor 1 0", "recall_b2 0 0", "nand 1 0"):
        assert session.execute(line).output in (0, 1)
    assert session.physical.clock == 32 + 3 * 16
