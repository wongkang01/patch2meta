"""Hand-label blocks from person 1's sample, without seeing any model or teammate labels.

Shows one block at a time and asks for a change type and an intent (definitions in
docs/labelling-guideline.md). Every answer is saved at once to data/labels/<labeller>.jsonl, so you can
stop with q and carry on later.

Usage:
  uv run python -m patch2meta.labels.human [--n 100] [--seed 0] [--labeller human]
  uv run python -m patch2meta.labels.human --labeller human_p1 --from-file data/processed/human_labels.jsonl
"""

import argparse
import csv
import json
import random
from pathlib import Path

from patch2meta.labels.blocks import ALLOWED, LABELS, SAMPLE, load_blocks, read_labels, render, write_labels
from patch2meta.schema import BlockLabel, ChangeType, Intent

HUMAN = LABELS / "human.jsonl"
TYPE_KEYS = {
    "n": ChangeType.NUMBER_TWEAK,
    "m": ChangeType.MECHANIC,
    "r": ChangeType.REWORK,
    "b": ChangeType.BUG_FIX,
    "i": ChangeType.ITEM,
    "u": ChangeType.RUNE,
    "o": ChangeType.MAP_OBJECTIVE,
}
INTENT_KEYS = {
    "+": Intent.BUFF,
    "-": Intent.NERF,
    "s": Intent.SHIFT,
    "f": Intent.FIX_QOL,
    "?": Intent.UNCLEAR,
}


def pick(n: int, seed: int) -> list[str]:
    """n block ids from the sample CSV, in a fixed random order (the CSV is already spread over eras/kinds)."""
    with SAMPLE.open() as f:
        ids = [row["block_id"] for row in csv.DictReader(f)]
    random.Random(seed).shuffle(ids)
    return ids[:n]


def ids_from_file(path: Path) -> list[str]:
    """Extract only block_ids from a JSONL or CSV file (never reading any existing labels)."""
    if path.suffix == ".csv":
        with path.open() as f:
            return [row["block_id"] for row in csv.DictReader(f)]
    return [json.loads(line)["block_id"] for line in path.read_text().splitlines() if line.strip()]


def ask(prompt: str, keys: dict) -> str | None:
    while True:
        a = input(prompt).strip()
        if a in keys or a in ("q", "u!"):
            return a
        print(f"  one of {', '.join(keys)}, u! to undo the last block, q to quit")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labeller", default="human", help="annotator id (writes data/labels/<labeller>.jsonl)")
    ap.add_argument(
        "--from-file",
        type=Path,
        help="JSONL/CSV file to pull exact block_ids from (only block_id is read, preserving blind labelling)",
    )
    args = ap.parse_args()

    out_path = LABELS / f"{args.labeller}.jsonl"
    blocks = {b.block_id: b for b in load_blocks()}
    ids = ids_from_file(args.from_file) if args.from_file else pick(args.n, args.seed)
    labels = read_labels(out_path)
    type_help = "  ".join(f"{k}={v.value}" for k, v in TYPE_KEYS.items())
    intent_help = "  ".join(f"{k}={v.value}" for k, v in INTENT_KEYS.items())
    print("Guideline: docs/labelling-guideline.md. Mixed blocks are mechanic; intent is what Riot says.\n")

    while True:
        done = {lab.block_id for lab in labels}
        todo = [i for i in ids if i not in done]
        if not todo:
            print(f"All {len(ids)} blocks labelled in {out_path}.")
            return
        b = blocks[todo[0]]
        print("=" * 100)
        print(f"{len(done) + 1}/{len(ids)}")
        print(render(b, max_lines=200))
        print(f"\ntype:   {type_help}\nintent: {intent_help}")
        t = ask("type> ", TYPE_KEYS)
        if t == "q":
            return
        if t == "u!":
            labels = labels[:-1]
            write_labels(out_path, labels)
            continue
        if TYPE_KEYS[t] not in ALLOWED[b.kind]:
            print(f"  a {b.kind} block takes one of {', '.join(sorted(x.value for x in ALLOWED[b.kind]))}")
            continue
        i = ask("intent> ", INTENT_KEYS)
        if i == "q":
            return
        if i == "u!":
            continue
        labels.append(
            BlockLabel(
                block_id=b.block_id, change_type=TYPE_KEYS[t], intent=INTENT_KEYS[i], labeller=args.labeller
            )
        )
        write_labels(out_path, labels)


if __name__ == "__main__":
    main()
