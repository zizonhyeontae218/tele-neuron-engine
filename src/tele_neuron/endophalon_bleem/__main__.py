"""Execute a program of B instructions using a saved Bleem readout."""

import argparse
import json
from pathlib import Path

from .runtime import BleemModel, BleemSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--program", type=Path, required=True)
    args = parser.parse_args()
    session = BleemSession(BleemModel.load(args.model))
    for line in args.program.read_text().splitlines():
        instruction = line.partition("#")[0].strip()
        if instruction:
            row = session.execute(instruction)
            print(json.dumps({"event": row.event, "instruction": instruction,
                              "score": row.score, "output": row.output}, allow_nan=False))


if __name__ == "__main__":
    main()
