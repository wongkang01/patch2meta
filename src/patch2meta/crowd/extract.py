"""LLM extraction of winner and loser calls per champion from each preview thread.

One request per thread: the post (title and text) and up to --max-comments comments posted before cut(P).
The model counts, per champion, how many distinct comments call it a winner of the patch (will be strong,
over-buffed, must-ban, meta) and how many call it a loser (gutted, dead, nerfed too hard). Champion names
are restricted to the names in prepatch_stats.parquet, so they match the label files.

Writes data/crowd/calls_<model>.jsonl (local): one row per thread with its calls.
Usage: uv run python -m patch2meta.crowd.extract [--pro-dir data/processed] [--dry-run] [--direct]
"""

import argparse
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


def schema(champions: list[str]) -> dict:
    item = json.loads(json.dumps(SCHEMA_ITEM))
    item["properties"]["champion"]["enum"] = champions
    return {
        "type": "object",
        "properties": {"calls": {"type": "array", "items": item}},
        "required": ["calls"],
        "additionalProperties": False,
    }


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-comments", type=int, default=250)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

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

    cache = OUT / "cache" / f"{args.model}.jsonl"
    done = llm.load_cache(cache)
    todo = [j for j in jobs if j.custom_id not in done]
    print(f"{len(threads)} threads, {len(todo)} to send")
    print("estimate:", llm.estimate(todo, args.model, out_tokens=2500, batch=not args.direct))
    if args.dry_run:
        if todo:
            print("\n--- first thread ---\n" + todo[0].user[:3000])
        return

    results = llm.run(
        jobs, schema(champions), cache, model=args.model, effort=args.effort, batch=not args.direct
    )
    out = OUT / f"calls_{args.model}.jsonl"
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
                "calls": r["calls"],
            }
            f.write(json.dumps(row) + "\n")
    print(f"wrote {out}; {len(jobs) - len(results)} threads missing (rerun to retry)")


if __name__ == "__main__":
    main()
