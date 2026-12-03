"""Release bundle for Hugging Face: parsed change records with source links, block labels, gold labels, and
per-champion pro stats per patch, with the Data Statement (docs/release/data-statement.md); and, separately, the
trained model with its Model Card (docs/release/model-card.md).

Builds data/release/ locally; uploads only with --push <user/repo> (needs HF_TOKEN in .env). The 2026 test
labels stay out unless --include-test, which is for after the single test run.
--push-model <user/repo> --model-dir <dir> uploads a saved model folder with the Model Card as its README.
Nothing is uploaded while either document still has a TODO line.

Usage: uv run python -m patch2meta.release.hf [--pro-dir data/processed] [--include-test] [--no-rationale]
       [--push user/repo] [--push-model user/repo --model-dir checkpoints/final]
"""

import argparse
import json
import shutil
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

OUT = Path("data/release")
DOCS = Path("docs/release")
DATA_STATEMENT = DOCS / "data-statement.md"
MODEL_CARD = DOCS / "model-card.md"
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
- config_name: gold_labels
  data_files: gold_labels.jsonl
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
  that labelled it, `rule` for blocks with no gameplay line, or `human` for the hand-labelled sample.
- `gold_labels.jsonl` ({n_gold:,} rows): the adjudicated gold labels for the hand-labelled sample, the
  reference for label agreement.
- `champion_patch.parquet` ({n_champ:,} rows): per pro patch and champion, games, presence
  ((picks + bans) / games), presence on the previous pro patch with at least 100 games, and the change.
  {test_note}

## Sources and License

Change lines are derived from the League of Legends Wiki (CC BY-SA) and pro match data from Leaguepedia via
the gptilt dataset (CC BY-SA 3.0); all wiki and Leaguepedia derivatives are released under **CC BY-SA 4.0**.
Riot Games' patch-note rationale text is linked via `riot_url` and remains the property of Riot Games under
Riot's non-commercial / Legal Jibber Jabber terms rather than CC BY-SA. League of Legends is a trademark of
Riot Games; this dataset is not endorsed by Riot Games.

See `DATA_STATEMENT.md` for how the data was collected and labelled, and its limitations.

Built {today}.
"""


def todos(path: Path) -> list[str]:
    """Lines of a release document still marked TODO."""
    return [line.strip() for line in path.read_text().splitlines() if "TODO" in line]


def refuse_if_todo(path: Path) -> None:
    left = todos(path)
    if left:
        print(f"{path} still has {len(left)} TODO line(s); fill them in before uploading:")
        print("\n".join(f"  {line[:110]}" for line in left[:10]))
        raise SystemExit(1)


def build_dataset(pro_dir: Path, include_test: bool, no_rationale: bool) -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    pm = pd.read_csv(pro_dir / "patch_map.csv", dtype={"patch": str})
    riot_url = {r.patch: r.riot_url for r in pm.itertuples() if isinstance(r.riot_url, str)}
    n_blocks = 0
    last = ""
    with (OUT / "changes.jsonl").open("w") as f:
        for line in (pro_dir / "changes.jsonl").read_text().splitlines():
            b = json.loads(line)
            if no_rationale:
                b["rationale"] = None
            b["wiki_url"] = WIKI.format(patch=b["patch"])
            b["riot_url"] = riot_url.get(b["patch"])
            f.write(json.dumps(b) + "\n")
            n_blocks += 1
            last = b["patch"]

    labels_src = pro_dir / "block_labels.jsonl"
    n_labels = 0
    if labels_src.exists():
        shutil.copy(labels_src, OUT / "block_labels.jsonl")
        n_labels = sum(1 for _ in labels_src.open())
    else:
        print("no block_labels.jsonl yet; the release goes out without it")

    gold_src = pro_dir / "gold_labels.jsonl"
    n_gold = 0
    if gold_src.exists():
        shutil.copy(gold_src, OUT / "gold_labels.jsonl")
        n_gold = sum(1 for _ in gold_src.open())
    shutil.copy(DATA_STATEMENT, OUT / "DATA_STATEMENT.md")

    champ = pd.read_parquet(pro_dir / "labels.parquet")
    test = Path("data/private/labels_test.parquet")
    if include_test and test.exists():
        champ = pd.concat([champ, pd.read_parquet(test)], ignore_index=True)
    champ.to_parquet(OUT / "champion_patch.parquet", index=False)

    test_note = (
        "Includes the 2026 test patches."
        if include_test
        else "2026 patches are held out until the project's test run and will be added after it."
    )
    (OUT / "README.md").write_text(
        CARD.format(
            last=last,
            n_blocks=n_blocks,
            n_labels=n_labels,
            n_gold=n_gold,
            n_champ=len(champ),
            test_note=test_note,
            today=date.today().isoformat(),
        )
    )
    print(
        f"built {OUT}: {n_blocks} blocks, {n_labels} labels, {n_gold} gold, {len(champ)} champion-patch rows"
    )
    for doc in (DATA_STATEMENT, MODEL_CARD):
        if todos(doc):
            print(f"  {doc}: {len(todos(doc))} TODO line(s) left")


def push_model(repo_id: str, model_dir: Path) -> None:
    refuse_if_todo(MODEL_CARD)
    if not model_dir.is_dir():
        raise SystemExit(f"{model_dir} is not a folder")
    from huggingface_hub import HfApi

    load_dotenv()
    api = HfApi()
    api.create_repo(repo_id, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=model_dir, commit_message="Patch2Meta model")
    api.upload_file(
        path_or_fileobj=str(MODEL_CARD),
        path_in_repo="README.md",
        repo_id=repo_id,
        commit_message="Model card",
    )
    print(f"pushed to https://huggingface.co/{repo_id}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--include-test", action="store_true")
    ap.add_argument(
        "--no-rationale", action="store_true", help="omit Riot rationale prose (keep riot_url links only)"
    )
    ap.add_argument("--push", metavar="REPO_ID")
    ap.add_argument("--push-model", metavar="REPO_ID", help="upload --model-dir as a model repo")
    ap.add_argument("--model-dir", type=Path, help="saved model folder (weights, config, tokenizer)")
    args = ap.parse_args(argv)
    if args.push_model and not args.model_dir:
        ap.error("--push-model needs --model-dir")

    if not args.push_model or args.push:
        build_dataset(args.pro_dir, args.include_test, args.no_rationale)

    if args.push:
        refuse_if_todo(DATA_STATEMENT)
        from huggingface_hub import HfApi

        load_dotenv()
        api = HfApi()
        api.create_repo(args.push, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            repo_id=args.push, repo_type="dataset", folder_path=OUT, commit_message="Patch2Meta release"
        )
        print(f"pushed to https://huggingface.co/datasets/{args.push}")

    if args.push_model:
        push_model(args.push_model, args.model_dir)


if __name__ == "__main__":
    main()
