"""Crowd baseline: rank champions by net Reddit votes from the preview threads.

For a pro patch P the notes are those of every Riot patch in (P', P], so the calls of all their preview
threads add up. pred_delta_presence = (winner calls - loser calls) / comments read; only the order within a
patch matters for the Spearman metric. Every champion in prepatch_stats.parquet for P gets a row (0 when no
one judged it). Searched patches with no preview thread get no rows, since the crowd said nothing about them.

Usage: uv run python -m patch2meta.crowd.predict [--pro-dir data/processed] [--model claude-opus-5-5]
  (Qwen on Colab: --model Qwen/Qwen3-8B-AWQ, with calls_Qwen_Qwen3-8B-AWQ.jsonl copied into data/crowd/)
Writes data/predictions/crowd.csv.
"""

import argparse
import collections
import json
from pathlib import Path

import pandas as pd

from patch2meta import llm
from patch2meta.crowd.extract import OUT as CALLS_DIR
from patch2meta.crowd.extract import safe
from patch2meta.crowd.fetch import RAW
from patch2meta.schema import Prediction

OUT = Path("data/predictions/crowd.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--model", default=llm.DEFAULT_MODEL)
    ap.add_argument("--calls-dir", type=Path, default=CALLS_DIR, help="where calls_<model>.jsonl is")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    pm = pd.read_csv(args.pro_dir / "patch_map.csv", dtype={"patch": str, "prev_patch": str})
    stats = pd.read_parquet(args.pro_dir / "prepatch_stats.parquet", columns=["patch", "champion"])
    rows = [
        json.loads(x) for x in (args.calls_dir / f"calls_{safe(args.model)}.jsonl").read_text().splitlines()
    ]

    searched = {json.loads(x)["patch"] for x in (RAW / "threads.jsonl").read_text().splitlines()}
    net: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    read: collections.Counter = collections.Counter()
    for r in rows:
        read[r["patch"]] += r["n_comments"] + 1
        for c in r["calls"]:
            net[r["patch"]][c["champion"]] += c["winner"] - c["loser"]

    preds, skipped = [], []
    for p in pm[pm.kept].itertuples():
        riot = (
            p.riot_patches_since_prev.split(";") if isinstance(p.riot_patches_since_prev, str) else [p.patch]
        )
        n = sum(read[x] for x in riot)
        champs = stats.champion[stats.patch == p.patch]
        if n == 0 or champs.empty:
            if not champs.empty and all(x in searched for x in riot):
                skipped.append(p.patch)
            continue
        votes: collections.Counter = collections.Counter()
        for x in riot:
            votes.update(net[x])  # update keeps negative counts; Counter + Counter would drop them
        preds += [
            Prediction(
                model="crowd", patch=p.patch, champion=c, pred_delta_presence=votes[c] / n
            ).model_dump()
            for c in champs
        ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(preds)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows for {df.patch.nunique() if len(df) else 0} patches to {args.out}")
    if skipped:
        print(f"no preview thread for {len(skipped)} kept patches, left out: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
