"""A connected physical lattice with explicit fast, memory, and bridge springs."""

from dataclasses import replace
from functools import cached_property

import numpy as np

from tele_neuron.endophalon2_pro.network import Network
from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon_bleem_followup.runtime import fingerprint
from tele_neuron.endophalon_bleep2.physical import Bleep2PhysicalConfig

LATTICE = (9, 8, 6)
# Two logic layers, four opcode drives, and two separated operand drives.
POINTS = (
    (.14, .18, .48), (.20, .24, .24), (.48, .22, .74), (.75, .24, .24),
    (.26, .63, .43), (.74, .68, .58), (.83, .28, .72),
)
PROFILES = {
    "woven_bridge": {
        "world": (7.5, 6.8, 4.5), "cut": 4, "bridges": 2, "memory_links": 2,
        "theta": {"damping": .858, "damping_slow": .942, "stiffness_slow": .52,
                  "k_linear": .060, "k_cubic": .018, "anchor": .011, "mass_spread": .11,
                  "pulse_strength": .100, "stimulus_width": 1.38, "readout_width": .49},
    },
    "isolated_banks": {
        "world": (7.6, 6.8, 4.4), "cut": 4, "bridges": 3, "memory_links": 3,
        "theta": {"damping": .846, "damping_slow": .949, "stiffness_slow": .44,
                  "k_linear": .056, "k_cubic": .020, "anchor": .010, "mass_spread": .12,
                  "pulse_strength": .104, "stimulus_width": 1.31, "readout_width": .50},
    },
    "wide_interface": {
        "world": (7.6, 6.9, 4.6), "cut": 3, "bridges": 2, "memory_links": 3,
        "theta": {"damping": .856, "damping_slow": .931, "stiffness_slow": .60,
                  "k_linear": .058, "k_cubic": .024, "anchor": .011, "mass_spread": .10,
                  "pulse_strength": .102, "stimulus_width": 1.52, "readout_width": .51},
    },
}


def tuples(points):
    return tuple(tuple(map(float, point)) for point in points)


def partition(cfg):
    cells = np.indices(LATTICE).reshape(3, -1).T
    return cells, cells[:, 1] >= cfg["cut"]


def design_network(cfg, seed):
    cells, slow = partition(cfg)
    grid = np.arange(len(cells)).reshape(LATTICE)
    rng = np.random.default_rng([seed, 0x425232])
    size = np.asarray(cfg["world"])
    spacing = size / LATTICE
    home = (cells + .5 + rng.uniform(-.16, .16, cells.shape)) * spacing
    # Stagger alternate columns while keeping their sites within the lattice cells.
    home[:, 2] += .08 * spacing[2] * np.where((cells[:, 0] + cells[:, 1]) % 2, 1, -1)
    edges = set()
    axial = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    diagonals = ((1, 0, 1), (0, 1, 1), (1, 1, 0))
    for index, cell in enumerate(cells):
        x, y, z = cell
        for direction in (*axial, *diagonals):
            end = cell + direction
            if np.any(end >= LATTICE):
                continue
            other = grid[tuple(end)]
            # Thin cross-layer and cross-bank springs; keep every layer connected.
            if slow[index] != slow[other]:
                if direction != axial[1] or (x + z) % cfg["bridges"]:
                    continue
            elif slow[index] and x == LATTICE[0] // 2 - 1 and direction[0]:
                if direction != axial[0] or (y + z) % cfg["memory_links"]:
                    continue
            elif direction in diagonals and (x + y + z) % (3 if slow[index] else 2):
                continue
            edges.add((index, int(other)))
    left, right = np.array(sorted(edges), dtype=np.int64).T
    return Network(home, left, right, np.linalg.norm(home[left] - home[right], axis=1))


def cover(centers, candidates, n):
    power = np.min(np.sum((candidates[:, None, :] - np.array(centers)[None, :, :])**2, axis=2), axis=1)
    for _ in range(n):
        index = int(np.argmax(power))
        centers.append(candidates[index])
        np.minimum(power, np.sum((candidates - candidates[index])**2, axis=1), out=power)
        power[index] = -1


def observations(cfg, network, slow, stimulus):
    # Offset sensors from the drive center where a radial push has a stronger signature.
    offsets = (.0, .0, .10)
    near = [np.clip(point + sign * np.array(offsets), .035, .965)
            for point in stimulus for sign in (-1, 1)]
    for point in stimulus[4:6]:
        near.append(point + np.array((.0, .095, .0)))
        near.append(point - np.array((.0, .095, .0)))
    size = np.array(cfg["world"])
    centers = list(np.array(near) * size)
    cover(centers, network.home[~slow], 7)
    cover(centers, network.home[slow], 7)
    return centers


class RedesignConfig(Bleep2PhysicalConfig):
    @cached_property
    def graph_settings(self):
        return PROFILES[self.name]

    @cached_property
    def network(self):
        return design_network(self.graph_settings, self.physics.seed)

    @cached_property
    def slow(self):
        return partition(self.graph_settings)[1]


class RedesignReservoir:
    head = None
    level = "B"

    def __init__(self, physical_config, profile):
        if profile not in PROFILES:
            raise ValueError("Unknown Bleep2 physical redesign")
        base = Module(physical_config).config
        structure = PROFILES[profile]
        stimulus = np.array(POINTS)
        if profile == "isolated_banks":
            stimulus[[4, 5], 0] = [.20, .80]
            stimulus[[4, 5], 1] = [.70, .72]
        elif profile == "wide_interface":
            stimulus[[4, 5], 1] = [.57, .58]
        fields = {name: getattr(base, name) for name in base.__dataclass_fields__}
        fields.update(name=profile, lattice=LATTICE, space_size=structure["world"], regions=None)
        config = RedesignConfig(**fields)
        centers = observations(structure, config.network, config.slow, stimulus)
        theta = replace(base.theta_init, stimulus_points=tuples(stimulus * structure["world"]),
                        readout_centers=tuples(centers), **structure["theta"])
        self.config = replace(config, theta_init=theta)
        self.network = config.network
        self.physical_config, self.profile = physical_config, profile
        self._fingerprint = fingerprint({
            "design": self.to_payload(), "world": config.space_size,
            "theta": theta.to_payload(),
            "graph": {"home": self.network.home.tolist(), "left": self.network.left.tolist(),
                      "right": self.network.right.tolist(), "slow": self.config.slow.tolist()},
        })

    def to_payload(self):
        return {"physical_config": self.physical_config, "profile": self.profile}

    @property
    def fingerprint(self):
        return self._fingerprint
