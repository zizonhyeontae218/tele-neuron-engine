"""Use the shared physical session with the redesigned graph and interpreter."""

import json
from pathlib import Path

from tele_neuron.endophalon_bleem_followup.runtime import fingerprint
from tele_neuron.endophalon_bleep2.runtime import Bleep2Model

from .head import BilinearHead
from .physical import RedesignReservoir


class RedesignModel(Bleep2Model):
    def to_payload(self):
        return {**super().to_payload(), "schema": "endophalon-bleep2-redesign/v1",
                "realized_physics": self.reservoir.fingerprint}

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text())
        if state["schema"] != "endophalon-bleep2-redesign/v1":
            raise ValueError("Incompatible redesigned Bleep2 checkpoint")
        reservoir = RedesignReservoir(**state["reservoir"])
        if reservoir.fingerprint != state["realized_physics"]:
            raise ValueError("Realized redesigned reservoir differs")
        return cls(reservoir, BilinearHead.from_payload(state["head"]), state["provenance"], state["mode"])
