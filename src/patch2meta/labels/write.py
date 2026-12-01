"""Write data/processed/block_labels.jsonl: one label per block from the chosen LLM run (rule labels for
blocks with no gameplay line), plus the human rows. Readers pick rows by `labeller`.

Usage: uv run python -m patch2meta.labels.write --run claude-opus-5-5-v1
Then bump block_labels.jsonl in data/processed/MANIFEST.md in the same commit.
"""

import argparse
import hashlib

from patch2meta.labels.blocks import LABELS, OUT, load_blocks, read_labels, write_labels
from patch2meta.labels.human import HUMAN


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="file stem in data/labels/, e.g. claude-opus-5-5-v1")
    args = ap.parse_args()

    ids = [b.block_id for b in load_blocks()]
    run = {lab.block_id: lab for lab in read_labels(LABELS / f"{args.run}.jsonl")}
    human = read_labels(HUMAN)
    missing = [i for i in ids if i not in run]
    if missing:
        raise SystemExit(
            f"{len(missing)} blocks have no label in {args.run}, e.g. {missing[:3]}; finish the run"
        )
    rows = [run[i] for i in ids] + sorted(human, key=lambda lab: lab.block_id)
    write_labels(OUT, rows)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()[:12]
    by = {}
    for lab in rows:
        by[lab.labeller] = by.get(lab.labeller, 0) + 1
    print(f"wrote {len(rows)} rows to {OUT} ({by}); sha256 {sha}")


if __name__ == "__main__":
    main()
