# Reproduce the Endophalon models

Run the commands from the repository root. Install the runtime with
`python -m pip install -e . -r requirements.txt`. Each version has one guide.
The shared implementation is under `src/tele_neuron/`, with the original
configs and seeds in `configs/`.

| Version | Saved models | Reproduction |
| --- | --- | --- |
| Endophalon | [Model cards](../models/examples/endophalon) | [Guide](endophalon/README.md) |
| Endophalon Plus | [Model cards](../models/examples/endophalon_plus) | [Guide](endophalon_plus/README.md) |
| Endophalon Pro | [Model cards](../models/examples/endophalon_pro) | [Guide](endophalon_pro/README.md) |
| Endophalon 2 | [Model cards](../models/examples/endophalon2) | [Guide](endophalon2/README.md) |
| Endophalon 2 Pro | [Model cards](../models/examples/endophalon2_pro) | [Guide](endophalon2_pro/README.md) |
| Endophalon 2 ProMax8 and ProMax16 | [Model cards](../models/examples/endophalon2_promax) | [Guide for both sizes](endophalon2_promax/README.md) |
| Endophalon 3 independent A/B | [A, B and combined model cards](../models/examples/endophalon3_software) | [Guide](endophalon3_software/README.md) |

Run `python scripts/smoke_models.py` for short CLI checks that write to a
temporary directory. Run `python scripts/replay_promax.py` to replay the four
saved ProMax cards. Full training commands in each guide can be much slower.

## Archived snapshots

The [v1](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/4e013dae07ccb05875ed513f4a6e12a3162e6fa3)
and [v2](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/fd0276f43495c80e5b6a35acbdcf813c6ef35ff7)
archive tips are reachable from `master`. The [earlier preservation audit](../docs/integration/2026-11-01.md)
records the original six model branches, their tags, and the historical document archive.
Endophalon 4 is on the [separate experiment branch](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/endophalon3).
