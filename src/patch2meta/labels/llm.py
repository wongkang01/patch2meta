"""LLM labels (change type, stated intent, confidence) for change blocks, with the guideline in the prompt.

Blocks go in groups (--per-request, default 20) so the guideline is paid for once per group. Blocks with no
gameplay line (only bug fixes and cosmetics) get a rule label, bug_fix / fix_qol with labeller="rule",
unless --llm-all. Confidence is the model's own 0-1 rating, not a calibrated probability.

Order of work (docs/tasks/person-5-labels-baselines-demo.md):
  1. labels.human first: hand-label 100 sample blocks.
  2. labels.llm --scope sample: label the 150 sample blocks, then labels.agree to compare.
     If a label is weak, tighten docs/labelling-guideline.md and rerun with a new --tag.
  3. labels.llm --scope all with the tag that agreed best (blocks already labelled under that tag are kept).
  4. labels.write.

Usage: uv run python -m patch2meta.labels.llm --scope sample|all [--tag v1] [--model claude-opus-5-5]
       [--direct] [--dry-run]
"""

import argparse
import csv
import hashlib

from patch2meta import llm
from patch2meta.labels.blocks import (
    ALLOWED,
    GUIDELINE,
    LABELS,
    SAMPLE,
    load_blocks,
    read_labels,
    render,
    write_labels,
)
from patch2meta.schema import BlockLabel, ChangeBlock, ChangeType, Intent

SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "block_id": {"type": "string"},
                    "change_type": {"type": "string", "enum": [t.value for t in ChangeType]},
                    "intent": {"type": "string", "enum": [i.value for i in Intent]},
                    "confidence": {"type": "number"},
                },
                "required": ["block_id", "change_type", "intent", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["labels"],
    "additionalProperties": False,
}


def system_prompt() -> str:
    return (
        "You label League of Legends patch-note blocks for a research dataset. Each block is one heading in "
        "a patch's notes: Riot's rationale (if any) and the change lines. Label every block you are given "
        "with a change type, the intent Riot states, and your confidence from 0 to 1 that both labels are "
        "right. Follow the guideline below exactly. Judge only from the text of the notes, never from what "
        "you know about later patches or metas. Return one entry per block, with its block_id copied "
        "exactly.\n\n" + GUIDELINE.read_text()
    )


def rule_label(b: ChangeBlock) -> BlockLabel:
    return BlockLabel(
        block_id=b.block_id,
        change_type=ChangeType.BUG_FIX,
        intent=Intent.FIX_QOL,
        labeller="rule",
        confidence=None,
    )


def chunk_id(ids: list[str]) -> str:
    return "c" + hashlib.sha1("\n".join(ids).encode()).hexdigest()[:20]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["sample", "all"], required=True)
    ap.add_argument("--model", default=llm.DEFAULT_MODEL)
    ap.add_argument(
        "--tag", default="v1", help="names this prompt version; change it after editing the guideline"
    )
    ap.add_argument("--effort", default="low")
    ap.add_argument("--per-request", type=int, default=20)
    ap.add_argument("--llm-all", action="store_true", help="also send blocks with no gameplay line")
    ap.add_argument(
        "--direct", action="store_true", help="plain API calls instead of a batch (2x price, fast)"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="print the cost estimate and one prompt, send nothing"
    )
    args = ap.parse_args()

    run = f"{args.model}-{args.tag}"
    cache = LABELS / "cache" / f"{run}.jsonl"
    out = LABELS / f"{run}.jsonl"

    blocks = load_blocks()
    if args.scope == "sample":
        with SAMPLE.open() as f:
            keep = {row["block_id"] for row in csv.DictReader(f)}
        blocks = [b for b in blocks if b.block_id in keep]
    by_id = {b.block_id: b for b in blocks}

    rules = [] if args.llm_all else [rule_label(b) for b in blocks if not b.gameplay]
    ruled = {lab.block_id for lab in rules}
    send = [b for b in blocks if b.block_id not in ruled]

    labelled = {lab["block_id"] for o in llm.load_cache(cache).values() for lab in o["labels"]}
    todo = [b for b in send if b.block_id not in labelled]
    system = system_prompt()
    jobs = []
    for i in range(0, len(todo), args.per_request):
        group = todo[i : i + args.per_request]
        user = f"Label these {len(group)} blocks.\n\n" + "\n\n".join(render(b) for b in group)
        jobs.append(llm.Job(chunk_id([b.block_id for b in group]), system, user))

    print(
        f"{len(blocks)} blocks: {len(rules)} rule-labelled, {len(send) - len(todo)} already labelled, "
        f"{len(todo)} to send"
    )
    print(
        "estimate:",
        llm.estimate(jobs, args.model, out_tokens=args.per_request * 60 + 1500, batch=not args.direct),
    )
    if args.dry_run:
        if jobs:
            print(
                "\n--- system prompt ---\n"
                + system[:1500]
                + "\n...\n--- first user message ---\n"
                + jobs[0].user[:3000]
            )
        return

    results = llm.run(jobs, SCHEMA, cache, model=args.model, effort=args.effort, batch=not args.direct)

    got: dict[str, BlockLabel] = {lab.block_id: lab for lab in read_labels(out) if lab.labeller == args.model}
    bad_kind = unknown = 0
    for o in results.values():
        for r in o["labels"]:
            if r["block_id"] not in by_id:
                unknown += 1
                continue
            lab = BlockLabel(
                block_id=r["block_id"],
                change_type=r["change_type"],
                intent=r["intent"],
                labeller=args.model,
                confidence=min(max(float(r["confidence"]), 0.0), 1.0),
            )
            bad_kind += lab.change_type not in ALLOWED[by_id[lab.block_id].kind]
            got[lab.block_id] = lab
    labels = [got[b.block_id] for b in send if b.block_id in got] + rules
    write_labels(out, labels)
    missing = len(send) - sum(b.block_id in got for b in send)
    print(
        f"wrote {len(labels)} labels to {out}; {missing} blocks still unlabelled (rerun to retry), "
        f"{bad_kind} with a type not allowed for their kind, {unknown} unknown ids returned"
    )


if __name__ == "__main__":
    main()
