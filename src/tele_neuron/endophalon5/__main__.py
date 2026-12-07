"""Run mixed logic and arithmetic on the saved Endophalon 5 reservoir."""

import argparse
import json
from pathlib import Path

from .runtime import Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--program", type=Path, required=True)
    args = parser.parse_args()
    session = Model.load(args.model).session()
    for line in args.program.read_text().splitlines():
        command = line.partition("#")[0].strip()
        if not command:
            continue
        tokens = command.lower().split()
        if len(tokens) == 3 and tokens[0] in ("add", "sub"):
            result = session.execute_word(tokens[0], int(tokens[1]), int(tokens[2]), 4)
        else:
            digits = session.execute(command)
            result = {"event": digits.event, "bit": digits.bit, "flag": digits.flag}
        print(json.dumps({"command": command, **result}, allow_nan=False))


if __name__ == "__main__":
    main()
