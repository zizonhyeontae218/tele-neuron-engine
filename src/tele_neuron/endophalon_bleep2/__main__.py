"""Execute a command stream with a saved Bleep2 model."""

import argparse
import json
from pathlib import Path

from .runtime import Bleep2Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--program", type=Path, required=True)
    args = parser.parse_args()
    session = Bleep2Model.load(args.model).session()
    for line in args.program.read_text().splitlines():
        command = line.partition("#")[0].strip()
        if command:
            row = session.execute(command)
            print(json.dumps({"event": row.event, "instruction": command,
                              "score": row.score, "output": row.output}, allow_nan=False))


if __name__ == "__main__":
    main()
