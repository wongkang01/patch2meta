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
Free Qwen3 on a Google Colab T4 GPU: notebooks/labels_colab.ipynb serves Qwen/Qwen3-8B-AWQ with vLLM and runs
  --backend vllm --scope sample --labels-dir <Drive folder>
OpenRouter (OPENROUTER_API_KEY in .env), e.g. Qwen3-32B with 8 requests at once:
  --backend openrouter --scope all --workers 8   (default model qwen/qwen3-32b, 10 blocks per request)
With vllm or openrouter, groups are smaller (5 or 10 blocks) and the schema lists each block of the group with the types its kind
allows, so an 8B model cannot drop, repeat or misspell a block. Output: <labels-dir>/<model>-<tag>.jsonl, e.g. Qwen_Qwen3-8B-AWQ-v1.jsonl.
"""

import argparse
import csv
import hashlib
from pathlib import Path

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


def group_schema(group: list[ChangeBlock]) -> dict:
    """For the vllm backend: one entry per block of the group, keyed by its block_id, each with only the change
    types allowed for its kind (as in labels.human), so a small model cannot skip, repeat or misname a block."""
    entry = SCHEMA["properties"]["labels"]["items"]["properties"]

    def one(b: ChangeBlock) -> dict:
        types = sorted(t.value for t in ALLOWED[b.kind])
        return {
            "type": "object",
            "properties": {
                "change_type": {"type": "string", "enum": types},
                "intent": entry["intent"],
                "confidence": entry["confidence"],
            },
            "required": ["change_type", "intent", "confidence"],
            "additionalProperties": False,
        }

    labels = {
        "type": "object",
        "properties": {b.block_id: one(b) for b in group},
        "required": [b.block_id for b in group],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"labels": labels},
        "required": ["labels"],
        "additionalProperties": False,
    }


def entries(output: dict) -> list[dict]:
    """The labels of one reply as a list: Anthropic replies with a list, vllm with an object keyed by block_id."""
    labels = output["labels"]
    if isinstance(labels, dict):
        return [{"block_id": k, **v} for k, v in labels.items()]
    return labels


def safe(model: str) -> str:
    """The model id as a file name: Qwen/Qwen3-8B-AWQ -> Qwen_Qwen3-8B-AWQ."""
    return model.replace("/", "_").replace(":", "_")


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
    ap.add_argument("--backend", choices=["anthropic", "vllm", "openrouter"], default="anthropic")
    ap.add_argument(
        "--model",
        help="anthropic: default claude-opus-5-5; vllm: Qwen/Qwen3-8B-AWQ; openrouter: qwen/qwen3-32b",
    )
    ap.add_argument(
        "--base-url", default="http://localhost:8000/v1", help="vllm: the server's OpenAI endpoint"
    )
    ap.add_argument("--max-tokens", type=int, default=3000, help="vllm, openrouter: output tokens per group")
    ap.add_argument("--workers", type=int, default=1, help="vllm, openrouter: requests sent at once")
    ap.add_argument("--labels-dir", type=Path, default=LABELS, help="where the labels and the cache go")
    ap.add_argument(
        "--tag", default="v1", help="names this prompt version; change it after editing the guideline"
    )
    ap.add_argument("--effort", default="low")
    ap.add_argument("--per-request", type=int, help="blocks per request (default 20, vllm 5, openrouter 10)")
    ap.add_argument("--llm-all", action="store_true", help="also send blocks with no gameplay line")
    ap.add_argument(
        "--direct", action="store_true", help="plain API calls instead of a batch (2x price, fast)"
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="print the cost estimate and one prompt, send nothing"
    )
    args = ap.parse_args()
    vllm = args.backend in ("vllm", "openrouter")  # both are OpenAI-compatible chat endpoints
    if args.backend == "openrouter":
        args.base_url = llm.OPENROUTER
    defaults = {"vllm": ("Qwen/Qwen3-8B-AWQ", 5), "openrouter": ("qwen/qwen3-32b", 10)}
    model, per = defaults.get(args.backend, (llm.DEFAULT_MODEL, 20))
    args.model = args.model or model
    args.per_request = args.per_request or per

    run = f"{safe(args.model)}-{args.tag}"
    cache = args.labels_dir / "cache" / f"{run}.jsonl"
    out = args.labels_dir / f"{run}.jsonl"

    blocks = load_blocks()
    if args.scope == "sample":
        with SAMPLE.open() as f:
            keep = {row["block_id"] for row in csv.DictReader(f)}
        blocks = [b for b in blocks if b.block_id in keep]
    by_id = {b.block_id: b for b in blocks}

    rules = [] if args.llm_all else [rule_label(b) for b in blocks if not b.gameplay]
    ruled = {lab.block_id for lab in rules}
    send = [b for b in blocks if b.block_id not in ruled]

    labelled = {lab["block_id"] for o in llm.load_cache(cache).values() for lab in entries(o)}
    todo = [b for b in send if b.block_id not in labelled]
    system = system_prompt()
    jobs, schemas = [], {}
    for i in range(0, len(todo), args.per_request):
        group = todo[i : i + args.per_request]
        ids = [b.block_id for b in group]
        user = f"Label these {len(group)} blocks.\n\n" + "\n\n".join(render(b) for b in group)
        jobs.append(llm.Job(chunk_id(ids), system, user))
        schemas[jobs[-1].custom_id] = group_schema(group)

    print(
        f"{len(blocks)} blocks: {len(rules)} rule-labelled, {len(send) - len(todo)} already labelled, "
        f"{len(todo)} to send"
    )
    print(f"{len(jobs)} requests of up to {args.per_request} blocks")
    if not vllm:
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

    if vllm:
        results = llm.run_openai(
            jobs,
            schemas.__getitem__,
            cache,
            model=args.model,
            base_url=args.base_url,
            max_tokens=args.max_tokens,
            workers=args.workers,
        )
    else:
        results = llm.run(jobs, SCHEMA, cache, model=args.model, effort=args.effort, batch=not args.direct)

    got: dict[str, BlockLabel] = {lab.block_id: lab for lab in read_labels(out) if lab.labeller == args.model}
    bad_kind = unknown = 0
    for o in results.values():
        for r in entries(o):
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
