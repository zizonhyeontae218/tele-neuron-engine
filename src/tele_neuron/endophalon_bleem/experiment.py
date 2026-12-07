"""Collect the original Endophalon 3B observations for paired readout comparisons."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tele_neuron.endophalon3_software.model import Module
from tele_neuron.endophalon3_software.training import observe

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/endophalon_bleem/experiment.json"


def stream_ids(config, split):
    start, count = config["streams"][split]
    return list(range(start, start + count))


def _observe_job(job):
    raw, ids = job
    return observe(Module(raw), ids)


def collect(base, ids, settings):
    size = settings["streams_per_job"]
    jobs = ((base.raw, ids[start:start + size]) for start in range(0, len(ids), size))
    with ProcessPoolExecutor(max_workers=settings["workers"]) as pool:
        chunks = list(pool.map(_observe_job, jobs))
    data = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
    np.testing.assert_array_equal(data["streams"], ids)
    if not np.isfinite(data["features"]).all():
        raise ValueError("Non-finite Endophalon observations")
    return data
