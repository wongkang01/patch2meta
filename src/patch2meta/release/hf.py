"""Release bundle for Hugging Face: parsed change records with source links, block labels, and per-champion
pro stats per patch.

Builds data/release/ locally; uploads only with --push <user/repo> (needs HF_TOKEN in .env). The 2026 test
labels stay out unless --include-test, which is for after the single test run.

Usage: uv run python -m patch2meta.release.hf [--pro-dir data/processed] [--include-test] [--push user/repo]
"""

import argparse
import json
import shutil
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

OUT = Path("data/release")
WIKI = "https://wiki.leagueoflegends.com/en-us/V{patch}"

CARD = """---
license: cc-by-sa-4.0
pretty_name: Patch2Meta
task_categories:
- text-classification
- tabular-regression
language:
- en
tags:
- league-of-legends
- esports
- patch-notes
configs:
- config_name: changes
  data_files: changes.jsonl
- config_name: block_labels
  data_files: block_labels.jsonl
- config_name: champion_patch
  data_files: champion_patch.parquet
---

# Patch2Meta

League of Legends patch notes from 9.1 to {last}, parsed into change records, with labels and the pro
draft presence of each champion on each patch. Built for the SUTD 50.040 NLP project Patch2Meta, which
forecasts how a champion's pro pick and ban presence moves on a new patch from the notes alone.

## Files

- `changes.jsonl` ({n_blocks:,} rows): one heading of a patch's notes (a champion, item, rune or system
  block). `lines` holds each change with the old and new values as written, `rel_change` (mean relative
  change across ranks, null when not comparable), the wiki's tag and a gameplay flag; `rationale` is Riot's
  prose (omitted when built with `--no-rationale`). `wiki_url` and `riot_url` link the sources.
- `block_labels.jsonl` ({n_labels:,} rows): change type and stated intent per block. `labeller` is the LLM
  that labelled it, `rule` for blocks with no gameplay line, or `human` / `human_p1` for the hand-labelled
  sample.
- `champion_patch.parquet` ({n_champ:,} rows): per pro patch and champion, games, presence
  ((picks + bans) / games), presence on the previous pro patch with at least 100 games, and the change.
  {test_note}

## Sources and License

Change lines are derived from the League of Legends Wiki (CC BY-SA) and pro match data from Leaguepedia via
the gptilt dataset (CC BY-SA 3.0); all wiki and Leaguepedia derivatives are released under **CC BY-SA 4.0**.
Riot Games' patch-note rationale text is linked via `riot_url` and remains the property of Riot Games under
Riot's non-commercial / Legal Jibber Jabber terms rather than CC BY-SA. League of Legends is a trademark of
Riot Games; this dataset is not endorsed by Riot Games.

Built {today}.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--include-test", action="store_true")
    ap.add_argument(
        "--no-rationale", action="store_true", help="omit Riot rationale prose (keep riot_url links only)"
    )
    ap.add_argument("--push", metavar="REPO_ID")
    args = ap.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    pm = pd.read_csv(args.pro_dir / "patch_map.csv", dtype={"patch": str})
    riot_url = {r.patch: r.riot_url for r in pm.itertuples() if isinstance(r.riot_url, str)}
    n_blocks = 0
    last = ""
    with (OUT / "changes.jsonl").open("w") as f:
        for line in Path("data/processed/changes.jsonl").read_text().splitlines():
            b = json.loads(line)
            if args.no_rationale:
                b["rationale"] = None
            b["wiki_url"] = WIKI.format(patch=b["patch"])
            b["riot_url"] = riot_url.get(b["patch"])
            f.write(json.dumps(b) + "\n")
            n_blocks += 1
            last = b["patch"]

    labels_src = Path("data/processed/block_labels.jsonl")
    n_labels = 0
    if labels_src.exists():
        shutil.copy(labels_src, OUT / "block_labels.jsonl")
        n_labels = sum(1 for _ in labels_src.open())
    else:
        print("no block_labels.jsonl yet; the release goes out without it")

    champ = pd.read_parquet(args.pro_dir / "labels.parquet")
    test = Path("data/private/labels_test.parquet")
    if args.include_test and test.exists():
        champ = pd.concat([champ, pd.read_parquet(test)], ignore_index=True)
    champ.to_parquet(OUT / "champion_patch.parquet", index=False)

    test_note = (
        "Includes the 2026 test patches."
        if args.include_test
        else "2026 patches are held out until the project's test run and will be added after it."
    )
    (OUT / "README.md").write_text(
        CARD.format(
            last=last,
            n_blocks=n_blocks,
            n_labels=n_labels,
            n_champ=len(champ),
            test_note=test_note,
            today=date.today().isoformat(),
        )
    )
    print(f"built {OUT}: {n_blocks} blocks, {n_labels} labels, {len(champ)} champion-patch rows")

    if args.push:
        from huggingface_hub import HfApi

        load_dotenv()
        api = HfApi()
        api.create_repo(args.push, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            repo_id=args.push, repo_type="dataset", folder_path=OUT, commit_message="Patch2Meta release"
        )
        print(f"pushed to https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
