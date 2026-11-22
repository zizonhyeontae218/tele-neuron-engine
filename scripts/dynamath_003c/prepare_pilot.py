
from pathlib import Path
import argparse
from collections import Counter
import csv, io, hashlib, json, random
from chaos import words
parser = argparse.ArgumentParser(description="Sample the frozen Korean C corpus.")
parser.add_argument("--source", type=Path, default=Path("data/dynamath/001a/ChatbotData.csv"))
parser.add_argument("--manifest", type=Path, default=Path("data/dynamath/001a/split-manifest.json"))
parser.add_argument("--out", type=Path, default=Path("work/003c-repro/data"))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
source = args.source.read_bytes()
split = json.loads(args.manifest.read_text(encoding="utf-8"))
assert hashlib.sha256(source).hexdigest() == split["csv_sha256"]
rows = list(csv.DictReader(io.StringIO(source.decode("utf-8-sig"))))
taken = set()
rng = random.Random(111)
report = {}
for split_name, quota in (("train", (86,85,85)), ("validation", (32,32,32))):
    chosen = []
    for label, count in zip(("0","1","2"), quota, strict=True):
        ids = split["splits"][split_name][:]
        rng.shuffle(ids)
        label_rows = []
        for idx in ids:
            row = rows[idx]
            answer = " ".join(row["A"].split())
            tokens = tuple(words(answer))
            if row["label"].strip() != label or not 3 <= sum(t.isalnum() for t in tokens) <= 10 or tokens in taken:
                continue
            taken.add(tokens)
            label_rows.append(idx)
            if len(label_rows) == count:
                break
        assert len(label_rows) == count
        chosen += label_rows
    rng.shuffle(chosen)
    report[split_name] = chosen
    (args.out/f"{split_name}.txt").write_text("\n".join(" ".join(rows[i]["A"].split()) for i in chosen)+"\n",
                                              encoding="utf-8")
(args.out/"corpus.json").write_text(json.dumps({"csv_sha256":split["csv_sha256"],
    "seed":111,"text_column":"A","source_row_ids":report},indent=2)+"\n",encoding="utf-8")
print("Prepared", {k:len(v) for k,v in report.items()})
