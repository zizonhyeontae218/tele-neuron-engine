# Tele-Neuron Engine agent instructions

Read GOAL.md, FileTree.md, reproduction/README.md and reproduction/endophalon3_software/README.md.
Current 3 is ONLY independent A/B, connected by explicit predicted-output registers.
A/B each own physical state, clock, RNG and local history. Pause the inactive model.
144 nodes, 2 substeps, gap16, delay12, 16 zones per active model. No oracle input.

The owner authorized deletion of obsolete 3T/shared-state/old model artifacts;
experimental history is consolidated in docs/endophalon3_development.md.
Do not restore discarded versions or launch new searches without a new task.
Current A/B training is 120 generations each; report failures and accuracy gates plainly.
Preserve current models/configs/seeds, current reproducibility evidence and all v1/v2.

Master contains Endophalon through 3. The endophalon3 branch carries Endophalon 4.
Keep Roop, DynaMath, Claude and iPad Lab branches intact. Retain ipad_lab.html,
original archive tags and reachable archive commits. Keep saved examples under
models/examples/ and one reproduction guide per version. Avoid history rewrites.

Commands: python -m pytest -q; python scripts/smoke_models.py;
python scripts/verify_backup_consolidation.py; python scripts/filetree_index.py update;
python scripts/filetree_index.py lint. Install: python -m pip install -e . -r requirements.txt.
Model training/audit commands are in reproduction/.
