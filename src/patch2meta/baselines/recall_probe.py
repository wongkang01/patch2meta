"""Closed-book recall probe for the contamination study (docs/analysis-plan.md §6).

The model gets only a patch number, its release date and the champion list (no notes, no statistics) and is
asked each champion's presence in pro play on that patch. Accurate answers on patches before the model's
cutoff and not after it mean the model remembers outcomes, separately from forecasting skill.

Writes data/contamination/recall_<--name>.csv (patch, champion, recalled_presence); a champion the model
leaves out is missing, not 0. Finished patches are cached under the run name, model and prompt hash.
Usage: uv run python -m patch2meta.baselines.recall_probe --model qwen/qwen3-32b --name qwen3-32b [--workers 4]
"""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from patch2meta import llm

OUT_DIR = Path("data/contamination")
CACHE = Path("data/baselines/cache")

SYSTEM = (
    "You answer from memory about professional League of Legends. Presence is the share of pro games in which "
    "a champion is picked or banned, a number between 0 and 1. No data is provided: give your best recollection "
    "for every champion in the list, using its name exactly as written."
)
USER = (
    "Patch {patch} of League of Legends was released on {release_date}. What was each champion's presence in "
    "professional play on patch {patch}?\n\nChampions: {champions}"
)
PROMPT_HASH = hashlib.sha1((SYSTEM + USER).encode()).hexdigest()[:8]


def schema(champions: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "presence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "champion": {"type": "string", "enum": champions},
                        "presence": {"type": "number"},
                    },
                    "required": ["champion", "presence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["presence"],
        "additionalProperties": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="OpenRouter model id, e.g. qwen/qwen3-32b")
    ap.add_argument("--name", required=True, help="run name for the output file, e.g. qwen3-32b")
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pm = pd.read_csv(args.pro_dir / "patch_map.csv", dtype={"patch": str, "prev_patch": str})
    stats = pd.read_parquet(args.pro_dir / "prepatch_stats.parquet")
    pm = pm[pm.kept & pm.prev_patch.notna()]
    jobs, champs = [], {}
    for p in pm.itertuples():
        cs = sorted(stats[stats.patch == p.patch].champion)
        if not cs:
            continue
        champs[p.patch] = cs
        user = USER.format(patch=p.patch, release_date=p.release_date, champions=", ".join(cs))
        jobs.append((p.patch, llm.Job(f"r_{p.patch.replace('.', '_')}", SYSTEM, user)))
    print(f"{len(jobs)} kept pro patches")
    if args.dry_run:
        print("\n--- system ---\n" + SYSTEM + "\n--- first user message ---\n" + jobs[0][1].user[:800])
        return

    cache = CACHE / f"recall_{args.name}_{args.model.replace('/', '_')}_{PROMPT_HASH}.jsonl"
    schemas = {job.custom_id: schema(champs[patch]) for patch, job in jobs}
    results = llm.run_openai(
        [j for _, j in jobs],
        schemas.__getitem__,
        cache,
        model=args.model,
        base_url=llm.OPENROUTER,
        max_tokens=args.max_tokens,
        workers=args.workers,
    )
    rows = []
    for patch, job in jobs:
        out = results.get(job.custom_id)
        if out is None:
            print(f"  {patch}: no result; rerun to retry")
            continue
        got: dict[str, float] = {}
        for r in out["presence"]:
            got.setdefault(r["champion"], min(max(float(r["presence"]), 0.0), 1.0))
        rows += [{"patch": patch, "champion": c, "recalled_presence": v} for c, v in got.items()]
    out_path = OUT_DIR / f"recall_{args.name}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
