"""Hand-label blocks from person 1's sample, without seeing any model labels.

Shows one block at a time and asks for a change type and an intent (definitions in
docs/labelling-guideline.md). Every answer is saved at once to data/labels/human.jsonl, so you can stop
with q and carry on later. `labels.write` copies these rows into block_labels.jsonl with labeller="human".

Usage: uv run python -m patch2meta.labels.human [--n 100] [--seed 0]
"""

import argparse
import csv
import random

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
    args = ap.parse_args()

    blocks = {b.block_id: b for b in load_blocks()}
    ids = pick(args.n, args.seed)
    labels = read_labels(HUMAN)
    type_help = "  ".join(f"{k}={v.value}" for k, v in TYPE_KEYS.items())
    intent_help = "  ".join(f"{k}={v.value}" for k, v in INTENT_KEYS.items())
    print("Guideline: docs/labelling-guideline.md. Mixed blocks are mechanic; intent is what Riot says.\n")

    while True:
        done = {lab.block_id for lab in labels}
        todo = [i for i in ids if i not in done]
        if not todo:
            print(f"All {len(ids)} blocks labelled in {HUMAN}.")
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
            write_labels(HUMAN, labels)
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
            BlockLabel(block_id=b.block_id, change_type=TYPE_KEYS[t], intent=INTENT_KEYS[i], labeller="human")
        )
        write_labels(HUMAN, labels)


if __name__ == "__main__":
    main()
