# Tele-Neuron Engine agent instructions

Read `GOAL.md`, `FileTree.md`, `docs/endophalon_closeout.md`, and
`reproduction/README.md` before changing the Endophalon code or records.
Endophalon research ended with Endophalon 5 on `master`. Preserve the final
checkpoint, configuration, test evidence, and earlier version archives.
Start further training only on a new request.

Endophalon 3's published models are independent A/B modules with separate
physical states, clocks, RNGs, and local histories. Their explicit software
registers transfer actual predicted bits. Preserve the published cards and
reproduction evidence. The retained copies at `models/endophalon3_software/`
serve frozen experiment paths. Old 3T and shared-state variants remain in
the historical records and Git history.

The historical `bleep2` path and schema spellings are part of replay
compatibility. Use **Bleem2** in current prose. Preserve the Endophalon
archive tags and source branches, `ipad_lab.html`, and the independent
Roop and DynaMath branches. Use ordinary merges and avoid history rewrites.

Install with `python -m pip install -e . -r requirements.txt`. Run
`python -m pytest -q`, `python scripts/smoke_models.py`,
`python scripts/verify_backup_consolidation.py`,
`python scripts/filetree_index.py update`, and `python scripts/filetree_index.py lint`.
