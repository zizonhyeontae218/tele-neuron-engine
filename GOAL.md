# Endophalon research closeout

The Endophalon research phase is complete. Endophalon 5 is the final model on
`master`. It combines existing logic and memory operations with unsigned
4-bit serial addition and subtraction on one 432-node spring reservoir.

The final held-out run scored 1,390/1,390 addition and 1,380/1,380 subtraction
words, including their final carry or borrow. On separate logic-only streams,
A and B matched the Bleem2 reference with 99.83% and 99.13% accuracy. The
full input-pair sweep included one addition error. Logic in programs that
mixed arithmetic and logic scored 95.36%. The arithmetic verdict covers 4 bits.

Use the [final checkpoint and replay](reproduction/README.md),
[project history](docs/endophalon_closeout.md), and
[final evaluation](docs/endophalon5/transitions_report.md). Earlier phases,
including the Endophalon 4 coupling search, retain their own protocols and
evidence under `docs/`.
