# Endophalon 3 — current independent A/B

One self-contained runtime package, two independent 144-node/2-substep/16-zone models.
Software selects A/B, pauses the inactive session, and passes actual output bits through
explicit registers: `A xor 1 0 -> r0`, then `B and @r0 1`. Recall uses the selected
model's local history. No state transfer, hidden oracle or automatic correctness repair.

Models: models/examples/endophalon3_software/A.json and B.json; combined current.json.
Each completed 120 generations / 2881 candidates, fixed A optimizer seed2/B seed1,
physical/data seed1. Training-only Ridge heads; validation-only theta selection.
Fresh confirmation and per-op outcomes are in the [development history](../../docs/endophalon3_development.md)
and current independent120 evidence. Earlier versions/model artifacts were removed.

Current configs retain the initialization theta
needed to reproduce this training; they are not runnable old model/head archives.
Single-run scores do not establish chained-program accuracy or infinite-horizon stability.

Actual confirmation: A 87.01% baseline -> 89.17%, B 75.10% -> 76.61%. A90/B80 targets and strict per-op gates were missed. A recall2 is 72.23%; B parity3w 51.36%, xor_mem 55.22%, recall2 66.52%. The original workflow failed in postprocessing; verified original artifacts were recovered without any extra training. See development history for checksums, audit portability and limitations.

## Replay and saved-run audit

Saved-run reproduction was verified with Python 3.12 and NumPy 2.3.5:
`python -m pip install numpy==2.3.5`. Keep BLAS/OMP threads at 1. Reconstructed
theta allows only 1e-14 rounding; physical replay remains bitwise and may reject
a different CPU/math implementation. See the development history for the original
CI failure and recovery; never change model weights to make an audit pass.

```bash
python -m tele_neuron.endophalon3_software --model models/examples/endophalon3_software/current.json --program configs/endophalon3_software/example_program.txt --checkpoint-out /tmp/new-3-state.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/audit_endophalon3_independent.py docs/endophalon3_software_runs/20261102/independent120/A
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/audit_endophalon3_independent.py docs/endophalon3_software_runs/20261102/independent120/B
```

Output paths must be new. `level A/B` changes the router default, no physics step.
`OP bit bit -> register` stores actual predictions; `@register` supplies later input.
Completed training is not repeated. Training source is scripts/train_endophalon3_independent.py
with current A/B configs, fixed seeds and checkpoints; no extra search is authorized.
Old 3 variants were removed; only experiment history remains in the [development history](../../docs/endophalon3_development.md).

The [original one-time release workflow](https://github.com/zizonhyeontae218/tele-neuron-engine/blob/2d34a9af3bdc47d0c6ef0b2291f7a024e64f2f6a/.github/workflows/endophalon3-independent.yml) includes the historical closeout procedure. Its checkout has the original paths and publication guard. The worktree above contains the saved evidence needed for the read-only audit.

## I/O-only follow-up

Start each independent module at its current published theta. Keep the spring dynamics, masses, damping, readout width, timing, 144 nodes, two substeps, and 16 zones fixed. Search the locations of active stimulus channels, shared stimulus strength and width, and 16 readout center positions. Refit one ordinary Ridge readout per candidate using the training streams only.

Each model gets 120 generations with 24 candidates per generation and one initial candidate. Rank candidates by the original validation objective plus 0.5 times the mean validation MSE of A recall2 or B recall2, xor_mem and parity3w. Use the existing train and validation streams. Evaluate the saved production module and the selected candidate on the same 64 fresh confirmation streams per level after selection. Report per-operation accuracy, the A90/B80 overall targets, and the strict overall90/all-ops85 gate.

The GitHub Actions matrix stores the models, optimizer checkpoints, logs and paired observations as artifacts. Active model cards are promoted only through a separate reviewed change. The [workflow](../../.github/workflows/endophalon3-io120.yml) uses the published A/B cards above as its starting point.
