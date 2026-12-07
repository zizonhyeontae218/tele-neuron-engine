# Reproduce the Endophalon models

Run the commands from the repository root. Install the runtime with
`python -m pip install -e . -r requirements.txt`. Each version has one guide.
The shared implementation is under `src/tele_neuron/`, with the original
configs and seeds in `configs/`. The [project closeout](../docs/endophalon_closeout.md)
records the model timeline and the path to the final Endophalon 5 system.

| Version | Saved models | Reproduction |
| --- | --- | --- |
| Endophalon | [Model cards](../models/examples/endophalon) | [Guide](endophalon/README.md) |
| Endophalon Plus | [Model cards](../models/examples/endophalon_plus) | [Guide](endophalon_plus/README.md) |
| Endophalon Pro | [Model cards](../models/examples/endophalon_pro) | [Guide](endophalon_pro/README.md) |
| Endophalon 2 | [Model cards](../models/examples/endophalon2) | [Guide](endophalon2/README.md) |
| Endophalon 2 Pro | [Model cards](../models/examples/endophalon2_pro) | [Guide](endophalon2_pro/README.md) |
| Endophalon 2 ProMax8 and ProMax16 | [Model cards](../models/examples/endophalon2_promax) | [Guide for both sizes](endophalon2_promax/README.md) |
| Endophalon 3 independent A/B | [A, B and combined model cards](../models/examples/endophalon3_software) | [Guide](endophalon3_software/README.md) |
| Endophalon 3 learning comparison | [Candidate and handoff models](../models/endophalon_learning) | [Comparison and commands](../docs/endophalon_learning/README.md) |
| Endophalon 4 | [Coupling models and checkpoint archives](../models/endophalon4) | [Historical audit and commands](../docs/endophalon4/reproduce.md) |
| Endophalon Bleem | [Readout and reservoir checkpoints](../models/endophalon_bleem) | [Experiment records](../docs/endophalon_bleem/README.md) |
| Endophalon Bleem2 | [32-zone model](../models/endophalon_bleep2), [full redesign](../models/endophalon_bleep2_redesign) | [32-zone comparison](../docs/endophalon_bleep2/report.md), [matched-budget redesign](../docs/endophalon_bleep2_redesign/report.md) |
| Endophalon 5 serial prototype | [Three comparison checkpoints](../models/endophalon5/serial) | [Prototype experiment](../docs/endophalon5/serial_report.md) |
| **Endophalon 5 final** | [Accepted checkpoint](../models/endophalon5/transitions/model.json) | [Evaluation and commands](../docs/endophalon5/transitions_report.md) |

Run the final checkpoint on a short program with logic, chained carry and
borrow, overflow, and underflow:

```bash
python -m tele_neuron.endophalon5 --model models/endophalon5/transitions/model.json --program configs/endophalon5/example_program.txt
```

Run `python scripts/smoke_models.py` for short CLI checks that write to a
temporary directory. Run `python scripts/replay_promax.py` to replay the four
saved ProMax cards. Full training commands in each guide can be much slower.

## Archived snapshots

The [v1](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/4e013dae07ccb05875ed513f4a6e12a3162e6fa3)
and [v2](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/fd0276f43495c80e5b6a35acbdcf813c6ef35ff7)
archive tips are reachable from `master`. The [earlier preservation audit](../docs/integration/2026-11-01.md)
records the original six model branches, their tags, and the historical document archive.
The original [Endophalon 4 closeout](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/6e8f78e32f811917d297b3e3628b27ab8e2f5a06)
has the file layout and protected hashes expected by its strict historical audit.
Use a separate worktree at that revision for the archived optimizer audit.
The later learner comparison also keys resumes to source hashes. Use its
[recorded publication snapshot](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/9839de9)
for the original checkpoints. The `models/endophalon3_software/` copies on
`master` support the old config paths and match the A/B cards in `models/examples/`.
