"""Reproducible local text splits, tokenizers, and next-token batches."""

import argparse
from array import array
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterator

import torch


SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
TINY_TRAIN = (
    "A small bird sings near the river.",
    "A small fox walks beside the river.",
    "A red bird sings under the tree.",
    "A red fox walks under the bridge.",
    "The bird sings and the fox listens.",
    "The river runs past the tree and the bridge.",
    "The fox walks and the bird sings.",
    "The small bird flies over the river.",
)
TINY_VALID = (
    "A small bird flies under the bridge.",
    "The fox listens near the river.",
    "The bird sings beside the tree.",
)


class ByteTokenizer:
    """Offline UTF-8 tokenizer with four reserved IDs after the byte range."""

    vocab_size = 260
    eos_id = 259

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(token for token in ids if 0 <= token < 256).decode("utf-8", errors="replace")

    def to_record(self) -> dict:
        return {"kind": "byte", "source": "Roop UTF-8 byte tokenizer", "version": 1}


class BPETokenizer:
    """Byte-level BPE with an embedded tokenizer definition and provenance."""

    def __init__(self, record: dict):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("Byte-level BPE requires the optional tokenizers package.") from exc
        self._record = record
        self._tokenizer = Tokenizer.from_str(record["definition"])
        self.eos_id = self._tokenizer.token_to_id("<eos>")
        self.vocab_size = self._tokenizer.get_vocab_size()
        if self.eos_id is None:
            raise ValueError("The BPE tokenizer must define an <eos> token.")

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def to_record(self) -> dict:
        return self._record


def tokenizer_from_record(record: dict) -> ByteTokenizer | BPETokenizer:
    if record["kind"] == "byte" and record["version"] == 1:
        return ByteTokenizer()
    if record["kind"] == "bpe" and record["version"] == 1:
        return BPETokenizer(record)
    raise ValueError("Unsupported tokenizer format.")


def load_tokenizer(path: str | Path | None = None) -> ByteTokenizer | BPETokenizer:
    if path is None:
        return ByteTokenizer()
    return tokenizer_from_record(json.loads(Path(path).read_text(encoding="utf-8")))


def _text_records(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            if text := line.strip():
                yield text


def _record_hash(text: str) -> bytes:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).digest()


def _file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@dataclass(frozen=True)
class Corpus:
    train_file: Path | None
    valid_file: Path | None
    provenance: dict

    def records(self, split: str) -> Iterator[str]:
        if split == "train":
            yield from _text_records(self.train_file) if self.train_file is not None else TINY_TRAIN
        elif split == "valid":
            yield from _text_records(self.valid_file) if self.valid_file is not None else TINY_VALID
        else:
            raise ValueError("Expected train or valid split.")


def load_corpus(
    train_file: str | Path | None = None,
    valid_file: str | Path | None = None,
    *,
    source: str | None = None,
    license: str | None = None,
    dataset_version: str | None = None,
) -> Corpus:
    """Audit disjoint UTF-8 splits and identify the exact raw data revision."""
    if train_file is None and valid_file is None:
        if any(value is not None for value in (source, license, dataset_version)):
            raise ValueError("Corpus provenance fields require both train and validation files.")
        provenance = {
            "source": "Roop synthetic English fixture",
            "license": "Distributed with this source code",
            "version": "1",
            "train_sha256": hashlib.sha256("\n".join(TINY_TRAIN).encode("utf-8")).hexdigest(),
            "valid_sha256": hashlib.sha256("\n".join(TINY_VALID).encode("utf-8")).hexdigest(),
        }
        return Corpus(None, None, provenance)
    if train_file is None or valid_file is None or not (source and license and dataset_version):
        raise ValueError("Supply both files and their --source, --license and --dataset-version.")
    train, valid = Path(train_file), Path(valid_file)
    provenance = {
        "source": source,
        "license": license,
        "version": dataset_version,
        "train_sha256": _file_hash(train),
        "valid_sha256": _file_hash(valid),
    }
    validation_records = {_record_hash(record) for record in _text_records(valid)}
    if not validation_records:
        raise ValueError("The validation file contains no text records.")
    has_train_text = False
    for record in _text_records(train):
        has_train_text = True
        if _record_hash(record) in validation_records:
            raise ValueError("The train and validation files share a text record.")
    if not has_train_text:
        raise ValueError("The train file contains no text records.")
    return Corpus(train, valid, provenance)


class TokenStream:
    """Packed CPU token stream, with an EOS boundary between records."""

    def __init__(self, records: Iterator[str], tokenizer: ByteTokenizer | BPETokenizer):
        # ponytail: keep compact IDs in RAM; tokenize to a memory map for larger corpora.
        storage = array("i")
        for record in records:
            storage.extend(tokenizer.encode(record))
            storage.append(tokenizer.eos_id)
        if len(storage) < 2:
            raise ValueError("A split must encode to at least two tokens.")
        self.ids = torch.frombuffer(storage, dtype=torch.int32)

    def batch(
        self, batch_size: int, seq_len: int, rng: torch.Generator, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        high = len(self.ids) - seq_len
        if high < 1:
            raise ValueError(f"Each split needs at least {seq_len + 1} tokens for --seq-len {seq_len}.")
        starts = torch.randint(high, (batch_size,), generator=rng).unsqueeze(1)
        offsets = torch.arange(seq_len + 1)
        tokens = self.ids[starts + offsets].to(device=device, dtype=torch.long)
        return tokens[:, :-1], tokens[:, 1:]


def train_bpe(corpus: Corpus, output: Path, vocab_size: int = 32768) -> None:
    """Train on the audited train split and save a portable tokenizer record."""
    try:
        import tokenizers
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise RuntimeError("Byte-level BPE requires the optional tokenizers package.") from exc
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        corpus.records("train"),
        trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
            show_progress=False,
        ),
    )
    actual_size = tokenizer.get_vocab_size()
    if actual_size != vocab_size:
        raise ValueError(f"BPE reached {actual_size} tokens, expected {vocab_size}. Supply more text.")
    record = {
        "kind": "bpe",
        "version": 1,
        "definition": tokenizer.to_str(),
        "provenance": {**corpus.provenance, "tokenizers_version": tokenizers.__version__},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as destination:
        json.dump(record, destination, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    bpe = subcommands.add_parser("train-bpe", help="Train a byte-level BPE tokenizer.")
    bpe.add_argument("--train-file", required=True, type=Path)
    bpe.add_argument("--valid-file", required=True, type=Path)
    bpe.add_argument("--source", required=True)
    bpe.add_argument("--license", required=True)
    bpe.add_argument("--dataset-version", required=True)
    bpe.add_argument("--output", required=True, type=Path)
    bpe.add_argument("--vocab-size", default=32768, type=int)
    args = parser.parse_args()
    if args.vocab_size < 260:
        parser.error("--vocab-size must be at least 260 for a byte-level tokenizer.")
    try:
        corpus = load_corpus(
            args.train_file, args.valid_file, source=args.source,
            license=args.license, dataset_version=args.dataset_version,
        )
        train_bpe(corpus, args.output, args.vocab_size)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
