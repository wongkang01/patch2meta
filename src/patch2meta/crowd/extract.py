"""LLM extraction of winner and loser calls per champion from each preview thread.

One request per thread: the post (title and text) and up to --max-comments comments posted before cut(P).
The model counts, per champion, how many distinct comments call it a winner of the patch (will be strong,
over-buffed, must-ban, meta) and how many call it a loser (gutted, dead, nerfed too hard). Champion names
are restricted to the names in prepatch_stats.parquet, so they match the label files.

Writes data/crowd/calls_<model>.jsonl (local): one row per thread with its calls.
Usage: uv run python -m patch2meta.crowd.extract [--pro-dir data/processed] [--dry-run] [--direct]
Free Qwen3 on a Google Colab T4 GPU: notebooks/crowd_colab.ipynb serves Qwen/Qwen3-8B-AWQ with vLLM and runs
  --backend vllm --model Qwen/Qwen3-8B-AWQ --out-dir <Drive folder>
OpenRouter (OPENROUTER_API_KEY in .env): --backend openrouter --workers 4 (default model qwen/qwen3-32b)
The longest thread is ~20k tokens with 250 comments, well inside Qwen3's 40,960-token context.
"""

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd

from patch2meta import llm
from patch2meta.crowd.fetch import RAW, is_preview

OUT = Path("data/crowd")

SYSTEM = """You read a Reddit thread from r/leagueoflegends that discusses an upcoming patch preview, \
posted before the patch notes went live. For each champion that commenters judge, count how many distinct \
comments call it a WINNER of the patch (it will be strong, broken, over-buffed, must-pick, must-ban, back in \
the meta, "X is going to be giga busted") and how many call it a LOSER (gutted, dead, nerfed too hard, still \
weak, buffs not enough, unplayable). Count each comment at most once per champion. A comment that only \
repeats the change ("Ahri Q +10 damage") without a judgment counts for neither. Sarcasm counts by its meaning. \
Count the post text too, as one comment. Leave out champions that no comment judges. Use champion names \
exactly as in this list:\n"""

SCHEMA_ITEM = {
    "type": "object",
    "properties": {
        "champion": {"type": "string"},
        "winner": {"type": "integer"},
        "loser": {"type": "integer"},
    },
    "required": ["champion", "winner", "loser"],
    "additionalProperties": False,
}


def schema(champions: list[str], max_items: int | None = None) -> dict:
    """A list of calls in any order. On OpenRouter (max_items=60): Qwen3-32B with keyed_schema skipped to
    champions late in the alphabet, since a keyed object must be written in schema order."""
    item = json.loads(json.dumps(SCHEMA_ITEM))
    item["properties"]["champion"]["enum"] = champions
    calls_ = {"type": "array", "items": item}
    if max_items:
        calls_["maxItems"] = max_items
    return {
        "type": "object",
        "properties": {"calls": calls_},
        "required": ["calls"],
        "additionalProperties": False,
    }


def keyed_schema(champions: list[str]) -> dict:
    """vLLM: calls keyed by champion, so each champion appears at most once and the answer is bounded.
    With the list schema a small model kept listing champions, repeating them, until it hit max_tokens."""
    count = {"type": "integer", "minimum": 0}
    item = {
        "type": "object",
        "properties": {"winner": count, "loser": count},
        "required": ["winner", "loser"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "calls": {
                "type": "object",
                "properties": {c: item for c in champions},
                "additionalProperties": False,
            }
        },
        "required": ["calls"],
        "additionalProperties": False,
    }


PAD_RUN = 5


def drop_padding(rows: list[dict]) -> list[dict]:
    """Remove padding from a list answer: runs of PAD_RUN or more consecutive entries with at most one call
    each, in alphabetical order. Qwen3-32B sometimes walks the champion list after its real calls, giving
    every champion a single invented call; real calls are not written alphabetically."""
    pad = set()
    for i in range(len(rows) - PAD_RUN + 1):
        w = rows[i : i + PAD_RUN]
        small = all(x["winner"] + x["loser"] <= 1 for x in w)
        if small and all(a["champion"] < b["champion"] for a, b in itertools.pairwise(w)):
            pad.update(range(i, i + PAD_RUN))
    return [r for i, r in enumerate(rows) if i not in pad]


def calls(output: dict) -> list[dict]:
    """The calls as a list of {champion, winner, loser}, from either schema; champions judged by no comment
    are dropped."""
    c = output["calls"]
    # a keyed answer is alphabetical by construction and cannot pad, so only lists are checked
    rows = [{"champion": k, **v} for k, v in c.items()] if isinstance(c, dict) else drop_padding(c)
    first: dict[str, dict] = {}
    for r in rows:  # a repeated champion is a model slip, not more votes: keep its first entry
        first.setdefault(r["champion"], r)
    return [r for r in first.values() if r["winner"] or r["loser"]]


def thread_text(t: dict, max_comments: int) -> tuple[str, int]:
    cs = [json.loads(x) for x in (RAW / "comments" / f"{t['id']}.jsonl").read_text().splitlines()]
    cs = [
        c
        for c in cs
        if c.get("body") and c["body"] not in ("[deleted]", "[removed]") and len(c["body"]) >= 15
    ]
    # archived scores are mostly near zero, so keep the longest comments: they carry the judgments
    cs = sorted(cs, key=lambda c: (c.get("score") or 0, len(c["body"])), reverse=True)[:max_comments]
    body = (t.get("selftext") or "")[:8000]
    parts = [f"Thread: {t['title']}", f"Post text:\n{body or '(link or image post)'}", "Comments:"]
    parts += [f"- {c['body'][:500].replace(chr(10), ' ')}" for c in cs]
    return "\n".join(parts), len(cs)


def safe(model: str) -> str:
    """The model id as a file name: Qwen/Qwen3-8B-AWQ -> Qwen_Qwen3-8B-AWQ."""
    return model.replace("/", "_").replace(":", "_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--backend", choices=["anthropic", "vllm", "openrouter"], default="anthropic")
    ap.add_argument(
        "--model", help="anthropic: claude-opus-5-5; vllm: Qwen/Qwen3-8B-AWQ; openrouter: qwen/qwen3-32b"
    )
    ap.add_argument(
        "--base-url", default="http://localhost:8000/v1", help="vllm: the server's OpenAI endpoint"
    )
    ap.add_argument("--max-tokens", type=int, default=6000, help="vllm, openrouter: output tokens per thread")
    ap.add_argument("--workers", type=int, default=2, help="vllm, openrouter: threads sent at once")
    ap.add_argument("--effort", default="low", help="anthropic only")
    ap.add_argument("--max-comments", type=int, default=250)
    ap.add_argument("--direct", action="store_true", help="anthropic only: no batch")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="where calls_<model>.jsonl and the cache go")
    ap.add_argument("--limit", type=int, help="send at most this many threads (a test run)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    defaults = {"vllm": "Qwen/Qwen3-8B-AWQ", "openrouter": "qwen/qwen3-32b"}
    args.model = args.model or defaults.get(args.backend, llm.DEFAULT_MODEL)
    if args.backend == "openrouter":
        args.base_url = llm.OPENROUTER

    champions = sorted(
        pd.read_parquet(args.pro_dir / "prepatch_stats.parquet", columns=["champion"]).champion.unique()
    )
    threads = [json.loads(x) for x in (RAW / "threads.jsonl").read_text().splitlines()]
    threads = [t for t in threads if t["id"] is not None and is_preview(t["title"], t["num_comments"])]
    system = SYSTEM + ", ".join(champions)
    jobs, n_comments = [], {}
    for t in threads:
        text, n = thread_text(t, args.max_comments)
        n_comments[t["id"]] = n
        jobs.append(llm.Job(f"t_{t['id']}", system, text))

    cache = args.out_dir / "cache" / f"{safe(args.model)}.jsonl"
    done = llm.load_cache(cache)
    todo = [j for j in jobs if j.custom_id not in done]
    if args.limit is not None:
        jobs = [j for j in jobs if j.custom_id in done] + todo[: args.limit]
        todo = todo[: args.limit]
    print(f"{len(threads)} threads, {len(todo)} to send")
    longest = max((len(j.system) + len(j.user) for j in jobs), default=0) / 3.5
    print(f"longest prompt ~{longest:,.0f} tokens")
    if args.backend == "anthropic":
        print("estimate:", llm.estimate(todo, args.model, out_tokens=2500, batch=not args.direct))
    if args.dry_run:
        if todo:
            print("\n--- first thread ---\n" + todo[0].user[:3000])
        return

    if args.backend in ("vllm", "openrouter"):
        results = llm.run_openai(
            jobs,
            keyed_schema(champions) if args.backend == "vllm" else schema(champions, max_items=60),
            cache,
            model=args.model,
            base_url=args.base_url,
            max_tokens=args.max_tokens,
            workers=args.workers,
        )
    else:
        results = llm.run(
            jobs, schema(champions), cache, model=args.model, effort=args.effort, batch=not args.direct
        )
    out = args.out_dir / f"calls_{safe(args.model)}.jsonl"
    with out.open("w") as f:
        for t in threads:
            r = results.get(f"t_{t['id']}")
            if r is None:
                continue
            row = {
                "patch": t["patch"],
                "thread": t["id"],
                "title": t["title"],
                "n_comments": n_comments[t["id"]],
                "calls": calls(r),
            }
            f.write(json.dumps(row) + "\n")
    print(f"wrote {out}; {len(jobs) - len(results)} threads missing (rerun to retry)")


if __name__ == "__main__":
    main()
