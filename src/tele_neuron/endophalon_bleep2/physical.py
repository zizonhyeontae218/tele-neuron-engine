"""Deterministic 32-zone Bleep2 reservoirs for the shared sixteen-op session."""

from copy import deepcopy
from dataclasses import fields, replace
from numbers import Real

import numpy as np

from tele_neuron.endophalon3_software.config import E3Config
from tele_neuron.endophalon3_software.theta import SCALARS
from tele_neuron.endophalon_bleem_followup.runtime import EXTENDED_OPS, FollowupReservoir, fingerprint

LATTICE = (9, 8, 6)
ZONE_COUNT = 32

# Positions are normalized to the world. Channel order is the existing binary ISA:
# bias, opcode bits 2/1/0, operand a, operand b, opcode bit 3.
_DESIGNS = {
    "layered_memory": {
        "world": (6.40, 5.75, 3.90),
        "neighbors": 8,
        "jitter": 0.24,
        "slow_threshold": 0.52,
        "points": (
            (0.21, 0.27, 0.70), (0.23, 0.27, 0.27), (0.54, 0.24, 0.27),
            (0.82, 0.36, 0.31), (0.28, 0.62, 0.56), (0.76, 0.64, 0.49),
            (0.70, 0.25, 0.74),
        ),
        "theta": {
            "damping": 0.861, "damping_slow": 0.960, "stiffness_slow": 0.32,
            "k_linear": 0.049, "k_cubic": 0.020, "mass_spread": 0.10,
            "anchor": 0.012, "pulse_strength": 0.087, "stimulus_width": 1.32,
            "readout_width": 0.53,
        },
        "coverage": (8, 10),
    },
    "operand_memory": {
        "world": (6.25, 5.75, 3.95),
        "neighbors": 7,
        "jitter": 0.20,
        "slow_threshold": 0.49,
        "points": (
            (0.19, 0.29, 0.71), (0.22, 0.26, 0.26), (0.57, 0.24, 0.26),
            (0.81, 0.38, 0.32), (0.27, 0.72, 0.44), (0.74, 0.74, 0.53),
            (0.70, 0.26, 0.75),
        ),
        "theta": {
            "damping": 0.830, "damping_slow": 0.972, "stiffness_slow": 0.23,
            "k_linear": 0.041, "k_cubic": 0.018, "mass_spread": 0.08,
            "anchor": 0.0095, "pulse_strength": 0.092, "stimulus_width": 1.13,
            "readout_width": 0.48,
        },
        "coverage": (5, 9),
    },
}
_ALLOWED_KEYS = {"profile", "theta", "slow_threshold", "stimulus_points", "readout_centers"}
_SCALAR_BOUNDS = {name: (low, high) for name, low, high, _ in SCALARS}


class Bleep2PhysicalConfig(E3Config):
    @property
    def channels(self):
        return (*super().channels, "opcode_bit3")

    @property
    def ops(self):
        return EXTENDED_OPS


def _number(value, minimum, maximum, name):
    if (not isinstance(value, Real) or isinstance(value, bool)
            or not np.isfinite(value) or not minimum <= value <= maximum):
        raise ValueError(f"{name} must be finite and in [{minimum}, {maximum}]")
    return float(value)


def _normalized_points(points, count, name):
    try:
        array = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain {count} normalized XYZ points") from error
    if array.shape != (count, 3) or not np.all((array > 0) & (array < 1)):
        raise ValueError(f"{name} must contain {count} normalized XYZ points strictly inside the world")
    if len(np.unique(array, axis=0)) != count:
        raise ValueError(f"{name} must contain distinct points")
    return array


def _tuples(points):
    return tuple(tuple(map(float, point)) for point in points)


def _cover(existing, candidates, count):
    """Greedily add the lattice sites least covered by the current centers."""
    nearest = np.min(np.sum((candidates[:, None] - np.asarray(existing)[None]) ** 2, axis=-1), axis=1)
    for _ in range(count):
        index = int(np.argmax(nearest))
        point = candidates[index]
        existing.append(point)
        np.minimum(nearest, np.sum((candidates - point) ** 2, axis=1), out=nearest)
        nearest[index] = -1.0


def _targeted_centers(profile, stimuli):
    """Sample each drive off-axis, with extra left/right sensors on operand sites."""
    centers = []
    for index, point in enumerate(stimuli):
        for dz in (-0.10, 0.10):
            centers.append(point + np.array((0.0, 0.0, dz)))
        if profile == "operand_memory" and index in (4, 5):
            for dx in (-0.10, 0.10):
                centers.append(point + np.array((dx, 0.0, 0.0)))
    return np.clip(centers, 0.04, 0.96)


class Bleep2Reservoir:
    """A reconstructible physical model with no learned or symbolic readout state.

    The coverage control uses the earlier 432-node dynamics and first sixteen
    zones. The other profiles directly drive two regions of one connected spring
    network, with longer retention and separate sensing around the operand sites.
    Optional coordinates are normalized so they stay portable across profiles.
    """

    level = "B"
    head = None

    def __init__(self, physical_config, design):
        if not isinstance(design, dict) or set(design).difference(_ALLOWED_KEYS):
            raise ValueError("Invalid Bleep2 physical design fields")
        profile = design.get("profile")
        if profile not in ("coverage_control", *_DESIGNS):
            raise ValueError("Unknown Bleep2 physical profile")
        legacy = FollowupReservoir(physical_config, LATTICE, (0.68, 0.62, 0.50)).config
        if (legacy.level != self.level or legacy.encoding != "binary" or
                (legacy.physics.substeps, legacy.stream.gap_min, legacy.stream.gap_max,
                 legacy.readout_delay, legacy.stream.pulse_steps, legacy.stream.warmup) != (2, 16, 16, 12, 4, 32)):
            raise ValueError("Bleep2 requires the native B timing with shared binary instructions")
        config = Bleep2PhysicalConfig(**{field.name: getattr(legacy, field.name) for field in fields(E3Config)})
        proposal = _DESIGNS.get(profile)
        if proposal is not None:
            config = replace(config, space_size=proposal["world"], neighbors=proposal["neighbors"],
                             lattice_jitter=proposal["jitter"])
        size = np.asarray(config.space_size)
        if proposal is not None or "slow_threshold" in design:
            default_threshold = proposal["slow_threshold"] if proposal else 0.60
            threshold = _number(design.get("slow_threshold", default_threshold), 0.25, 0.75, "slow_threshold")
            config = replace(config, regions={"axis": 1, "threshold": threshold * float(size[1])})
        stim = np.asarray(legacy.theta_init.stimulus_points)
        if proposal is not None or "stimulus_points" in design:
            default_points = proposal["points"] if proposal else stim / size
            stim = _normalized_points(design.get("stimulus_points", default_points), 7, "stimulus_points") * size
        if "readout_centers" in design:
            centers = _normalized_points(design["readout_centers"], ZONE_COUNT, "readout_centers") * size
        else:
            sites = config.network.home
            if proposal is None:
                centers = list(legacy.theta_init.readout_centers)
                _cover(centers, sites, 16)
            else:
                targeted = _targeted_centers(profile, stim / size) * size
                centers = list(dict.fromkeys(_tuples(targeted)))
                fast_count, slow_count = proposal["coverage"]
                slow_count += len(targeted) - len(centers)
                _cover(centers, sites[~config.slow], fast_count)
                _cover(centers, sites[config.slow], slow_count)
        theta = dict(proposal["theta"]) if proposal else {}
        overrides = design.get("theta", {})
        if not isinstance(overrides, dict) or set(overrides).difference(_SCALAR_BOUNDS):
            raise ValueError("Unknown Bleep2 theta scalar")
        theta.update({name: _number(value, *_SCALAR_BOUNDS[name], name) for name, value in overrides.items()})
        config = replace(config, theta_init=replace(config.theta_init, stimulus_points=_tuples(stim),
                                                   readout_centers=_tuples(centers), **theta))
        self.config = config
        self.network = config.network
        self.physical_config = deepcopy(physical_config)
        self.design = deepcopy(design)
        if self.network.nodes != 432 or config.zones != ZONE_COUNT:
            raise ValueError("Bleep2 requires one 432-node, 32-zone reservoir")

    def to_payload(self):
        return {"physical_config": deepcopy(self.physical_config), "design": deepcopy(self.design)}

    @property
    def fingerprint(self):
        config = self.config
        return fingerprint({
            "setup": self.to_payload(),
            "resolved": {
                "space_size": config.space_size,
                "lattice": config.lattice,
                "neighbors": config.neighbors,
                "jitter": config.lattice_jitter,
                "regions": config.regions,
                "theta": config.theta_init.to_payload(),
            },
        })
