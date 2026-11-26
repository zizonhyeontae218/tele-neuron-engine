"""Prepare the pinned WikiText-2 raw train and validation text used by Roop."""

import argparse
import json
from pathlib import Path
from urllib.request import urlopen


DATASET = "https://huggingface.co/datasets/Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SUBSET = "wikitext-2-raw-v1"
LICENSE = "CC-BY-SA-3.0 AND GFDL"


def read_split(split: str) -> list[str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    url = f"{DATASET}/resolve/{REVISION}/{SUBSET}/{split}-00000-of-00001.parquet"
    with urlopen(url, timeout=60) as response:
        table = pq.read_table(pa.BufferReader(response.read()), columns=["text"])
    return [
        line.strip()
        for value in table["text"].to_pylist()
        for line in value.splitlines()
        if line.strip()
    ]


def prepare(directory: Path) -> dict:
    train_file = directory / "train.txt"
    valid_file = directory / "valid.txt"
    metadata_file = directory / "provenance.json"
    if any(path.exists() for path in (train_file, valid_file, metadata_file)):
        raise FileExistsError(f"Choose a new output directory: {directory}")

    valid = read_split("validation")
    held_out = {" ".join(record.split()) for record in valid}
    raw_train = read_split("train")
    train = [record for record in raw_train if " ".join(record.split()) not in held_out]
    metadata = {
        "source": DATASET,
        "license": LICENSE,
        "dataset_version": REVISION,
        "subset": SUBSET,
        "train_records": len(train),
        "validation_records": len(valid),
        "excluded_train_records": len(raw_train) - len(train),
    }
    directory.mkdir(parents=True, exist_ok=True)
    for path, records in ((train_file, train), (valid_file, valid)):
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(records) + "\n")
    with metadata_file.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.directory), indent=2))
    except ImportError:
        parser.error("WikiText preparation requires the optional pyarrow package.")
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
