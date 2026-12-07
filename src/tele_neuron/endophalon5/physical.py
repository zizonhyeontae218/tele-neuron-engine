"""Thirty-two or forty-eight passive zones on one connected spring reservoir."""

from dataclasses import replace
from functools import cached_property

import numpy as np

from tele_neuron.endophalon3_software.session import Session
from tele_neuron.endophalon_bleem_followup.runtime import fingerprint
from tele_neuron.endophalon_bleep2_redesign.physical import RedesignConfig, RedesignReservoir, cover, tuples

class ModularConfig(RedesignConfig):
    @cached_property
    def slow(self):
        # Sort by depth so the memory module has exactly 144 sites.
        order = np.argsort(self.network.home[:, 1], kind="stable")
        mask = np.zeros(self.network.nodes, dtype=bool)
        mask[order[-144:]] = True
        return mask


def extra_centers(config, center, original):
    home = config.network.home
    size = np.array(config.space_size)
    operand_points = np.array(config.theta_init.stimulus_points[4:6])
    extra = [point + np.asarray(offset) * size for point in (center, *operand_points)
             for offset in ((-.055, 0, 0), (.055, 0, 0))]
    existing = [*original, *extra]
    cover(existing, home[config.slow], 5)
    near_boundary = np.abs(home[:, 1] - home[config.slow, 1].min()) < size[1] * .18
    cover(existing, home[near_boundary], 5)
    return existing


class Reservoir:
    head = None
    level = "B"

    def __init__(self, source, profile, zones):
        if profile not in ("woven_bridge", "modular") or zones not in (32, 48):
            raise ValueError("Unsupported Endophalon 5 reservoir")
        if profile == "modular" and zones != 48:
            raise ValueError("Modular comparison uses 48 observations")
        base = RedesignReservoir(**source)
        if base.profile != "woven_bridge":
            raise ValueError("Expected the published woven_bridge design")
        cfg = base.config
        marker = np.array([.47, .47, .84]) * cfg.space_size
        original = list(cfg.theta_init.readout_centers)
        theta = replace(cfg.theta_init, stimulus_points=(*cfg.theta_init.stimulus_points, tuple(marker)))
        if profile == "modular":
            fields = {key: getattr(cfg, key) for key in cfg.__dataclass_fields__}
            cfg = ModularConfig(**fields)
            theta = replace(theta, damping=.85, damping_slow=.965, stiffness_slow=.37)
        centers = extra_centers(cfg, marker, original) if zones == 48 else original
        self.config = replace(cfg, theta_init=replace(theta, readout_centers=tuples(centers)))
        self.network = base.network
        self.source, self.profile, self.zones = source, profile, zones
        self.bridge_scale = .38 if profile == "modular" else 1.
        self._fingerprint = fingerprint({"spec": self.to_payload(), "source": base.fingerprint,
                                         "theta": self.config.theta_init.to_payload(),
                                         "slow": self.config.slow.tolist(), "bridge_scale": self.bridge_scale})

    def to_payload(self):
        return {"source": self.source, "profile": self.profile, "zones": self.zones}

    @property
    def fingerprint(self):
        return self._fingerprint


class PhysicalSession(Session):
    def __init__(self, module, streams=(0,)):
        super().__init__(module, streams)
        slow = module.config.slow
        bridge = slow[self.network.left] != slow[self.network.right]
        self.p["k1"][:, bridge] *= module.bridge_scale
        self.p["k3"][:, bridge] *= module.bridge_scale
