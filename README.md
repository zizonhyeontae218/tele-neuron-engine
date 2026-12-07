# Tele-Neuron Engine

![IT'S SLOP](docs/assets/its-slop.svg)

[한국어](ko.md)

Tele-Neuron Engine is a single-PC research project on physical reservoir computing. It uses Python and NumPy simulations to test whether simple physical systems can compute logic and remember earlier inputs.

**Endophalon research is complete.** The final result on `master` is **Endophalon 5**. Its shared spring reservoir runs the 16 existing logic and memory operations and unsigned 4-bit serial addition and subtraction. Both arithmetic tests reached 100% on the held-out mixed streams. Logic-only A/B scores matched the Bleem2 reference. [Model timeline and closeout (한국어)](docs/endophalon_closeout.md) · [Final evaluation](docs/endophalon5/transitions_report.md)

## How the project developed

1. **Particle simulator.** Encode input bits as forces on particles in a 3D box. Advance the simulation for a fixed number of steps, then count particles in a readout zone. Seed search produced the first XOR model.
2. **Train the readout and the physics.** Fit a linear readout on a fixed reservoir, then compare physics presets and search for physical parameters that work with fewer readout features.
3. **Keep the reservoir running.** Feed pulses into a single state without resetting it. Replace collisions with a spring network and test recall, irregular input timing, and operation selection.
4. **Connect independent reservoirs.** Endophalon 3 passes predicted bits between A and B through software registers. Endophalon 4 measured directional physical coupling, its short recall horizon, and the cost to existing operations.
5. **Share physical state.** Bleem tested a readout of changes in physical observations. Bleem2 combined those changes with current observations on a 432-node reservoir using 32 zones. Endophalon 5 added a 48-zone digit-transition readout and uses the previous predicted carry or borrow to select the next transition.

## Models on master

| Model | What it tests | Reproduction |
| --- | --- | --- |
| [TeleNeuron-001](models/examples/tele_neuron_001.json) | Seed-search baseline for two-bit XOR with particle-count readout. | [XOR config](configs/xor_first_model.json) |
| [Endophalon](models/examples/endophalon) | Fixed particle dynamics with a fitted linear readout for XOR, parity, and a full adder. | [Guide](reproduction/endophalon/README.md) |
| [Endophalon Plus](models/examples/endophalon_plus) | Batched particle simulation and a learned gate that selects among fixed physics presets. | [Guide](reproduction/endophalon_plus/README.md) |
| [Endophalon Pro](models/examples/endophalon_pro) | Search over physical parameters so a small readout can solve logic tasks. | [Guide](reproduction/endophalon_pro/README.md) |
| [Endophalon 2](models/examples/endophalon2) | Continuous particle dynamics for XOR and recall across input pulses. | [Guide](reproduction/endophalon2/README.md) |
| [Endophalon 2 Pro](models/examples/endophalon2_pro) | A nonlinear spring reservoir tested with regular and irregular input timing. | [Guide](reproduction/endophalon2_pro/README.md) |
| [Endophalon 2 ProMax8 / ProMax16](models/examples/endophalon2_promax) | One readout handles multiple operations chosen by an input opcode. The variants use 8 or 16 readout zones. | [Guide](reproduction/endophalon2_promax/README.md) |
| [Endophalon 3](models/examples/endophalon3_software) | Independent A/B reservoirs with their own state and clocks, wired through predicted-output registers. | [Guide](reproduction/endophalon3_software/README.md) |
| [Endophalon 4](models/endophalon4) | Directional physical coupling and delayed recall. | [Report](docs/endophalon4/report.md) |
| [Endophalon Bleem](models/endophalon_bleem) | Change-based MLP and shared A/B experiments. | [Records](docs/endophalon_bleem/README.md) |
| [Endophalon Bleem2](models/endophalon_bleep2_redesign) | Current and relative observations from a shared 432-node reservoir. | [Redesign report](docs/endophalon_bleep2_redesign/report.md) |
| [Endophalon 5](models/endophalon5/transitions/model.json) | Final shared model with logic, memory, and 4-bit serial arithmetic. | [Final evaluation](docs/endophalon5/transitions_report.md) |

## Separate research branches

| Project | What it tests |
| --- | --- |
| [Roop](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/Roop) | A Reconfigurable Loop language model with a shared Transformer, token-specific low-rank updates, and Titans memory. |
| [DynaMath](https://github.com/zizonhyeontae218/tele-neuron-engine/tree/DynaMath) | Recurrent models driven by mathematical formulas, tested on text and dialogue tasks. |

## Run locally

From the repository root with Python 3.11 or newer:

```bash
python -m pip install -e . -r requirements.txt
python -m tele_neuron.endophalon5 --model models/endophalon5/transitions/model.json --program configs/endophalon5/example_program.txt
python -m tele_neuron.experiment --config configs/xor_first_model.json
python scripts/smoke_models.py
```

The saved XOR configuration reproduces all four cases. The [other starter configs](configs) include AND, OR, and XOR experiments. See the [reproduction index](reproduction/README.md) for training and replay commands by version.

| Tool | Command |
| --- | --- |
| Live simulation | `python -m tele_neuron.experiment --config configs/xor_tiny.json --display --bits 01` |
| Config Lab | `python -m tele_neuron.config_lab` |
| Learner Lab | `python -m tele_neuron.learner_lab` |

Add `--save outputs/xor_01.gif` to the live command to record a GIF. Use `--snapshot outputs/xor_01_final.png` without `--display` for a final-state image. Config Lab writes to `configs/lab/` and `outputs/lab/`. Learner Lab loads algorithms from `Vanila_learner/Algorithm/` and saves models to `models/lab/`.

[Preservation record](docs/integration/2026-11-01.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)
