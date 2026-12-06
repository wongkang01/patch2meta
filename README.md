# Patch2Meta

Forecast how each League of Legends champion's pro draft priority (pick + ban presence) shifts on a new patch, from the patch notes alone, before teams play it.
SUTD 50.040 Natural Language Processing custom project, 2026 September term.

## Setup

```bash
git clone https://github.com/wongkang01/patch2meta.git && cd patch2meta
uv sync                       # Python 3.12, core deps (on macOS, LightGBM also needs: brew install libomp)
uv add <package>              # add what your part needs, commit pyproject.toml and uv.lock
uv run python -m patch2meta.notes.fetch   # raw patch notes for all patches, about 45 minutes
uv run python -m patch2meta.notes.build   # data/processed/changes.jsonl and the labelling sample, seconds
```

On the SUTD GPU cluster (one shared group account), clone into the home directory, since only `~` survives restarts.
Idle instances stop after 2 hours, so save checkpoints to `~/patch2meta/checkpoints/` as you go.
The account password is shared in the team chat, never in this repo.

## Data sources

| Source | Gives | Coverage | Access |
|---|---|---|---|
| [LoL Wiki version pages](https://wiki.leagueoflegends.com/en-us/V9.22) | Change lines in templated wikitext; patch chain and release dates | 9.1 to now | MediaWiki API |
| [Riot patch notes, en-us](https://www.leagueoflegends.com/en-us/news/tags/patch-notes/) | The same lines plus Riot's rationale prose | 9.1 to now (the en-sg index only lists 12.17 on) | Public HTML |
| Wayback Machine | Fallback if a Riot page disappears | First capture after release | CDX API |
| gptilt (Leaguepedia) on Hugging Face | Pro games with picks and bans (96,835 used) | 2019 to 2025 | HF datasets |
| Leaguepedia Cargo API | 2026 pro games (12,260) and draft order | 2019 to 2026 | Cargo API |
| CommunityDragon | Ability text (the numeric check of parsed values was deferred) | 10.1 on | Static JSON |
| Reddit via Arctic Shift | Crowd baseline from patch preview threads | | Arctic Shift API |

The wiki has no rationale text, so the prose comes from the Riot pages.
Riot adds "Mid-Patch Updates" sections after publishing; the parser must strip them so the model sees only patch-day information.

## Pipeline and owners

Each person's instructions are in [`docs/tasks/`](docs/tasks/).

| # | Owner | Owns | Writes |
|---|---|---|---|
| 1 | Wong Kang | Notes: fetch, strip mid-patch sections, split into blocks, parse numbers | `changes.jsonl` |
| 2 | Jovita Eliana Djoyohadikusumo | Pro data: labels, pre-patch statistics, patch mapping, Fearless flags, relation graph; shared eval code, Stage 2 graph | `labels.parquet`, `prepatch_stats.parquet`, relation graph, `predictions/graph*.csv` |
| 3 | Elisha Tan Kai Yi | CommunityDragon diffs and ability text, LightGBM baseline & OOF | `ability_text.parquet`, `predictions/lightgbm_oof.csv` |
| 4 | Fazeelathunnisa D/O Jafar Sathik Basha | Text models (ModernBERT), Qwen3-8B QLoRA, ablations, attribution, GPU bookings | `predictions/text_*.csv`, `attribution/*.jsonl` |
| 5 | Hugo Chen | Block labelling with an LLM, contamination study, crowd and zero-shot LLM baselines, demo, release | `block_labels.jsonl`, `predictions/crowd.csv`, `predictions/llm_zeroshot.csv` |

Code goes in `src/patch2meta/<area>/` (`notes`, `pro`, `eval`, `baselines`, `models`, `crowd`, `demo`), each area owned by one person.

Critical path: notes → `changes.jsonl` → text model → freeze.
Everyone else can build against stub rows that match `schema.py` and switch to real files when they land.
Person 1 should finish 12.17 onward first so modelling can start early.

## Data contracts

`src/patch2meta/schema.py` defines every shared file as a pydantic model.
Validate rows against it before writing, and change a contract only in a PR that tells its readers.

| File | Model | Producer |
|---|---|---|
| `data/raw/patches.jsonl` | `PatchSource` | 1 |
| `data/processed/changes.jsonl` | `ChangeBlock` | 1 |
| `data/processed/changes_sample.csv` | 150 gameplay `ChangeBlock`s for hand labelling | 1 |
| `data/processed/block_labels.jsonl` | `BlockLabel` | 5 |
| `data/processed/labels.parquet` (train and dev) | `ChampionPatch` | 2 |
| `data/private/labels_test.parquet` (2026 test rows; read only through logged test runs) | `ChampionPatch` | 2 |
| `data/processed/prepatch_stats.parquet` (model inputs, all splits) | `PrePatchStats` | 2 |
| `data/processed/patch_map.csv` | `PatchMapRow` | 2 |
| `data/processed/relation_graph.parquet` | `RelationEdge` | 2 |
| `data/predictions/<model>.csv` | `Prediction` | 3, 4, 5 |

Read patch IDs as strings, `pd.read_csv(path, dtype={"patch": str})`, because a file that holds only 2026 patches turns `26.10` into `26.1` on a plain read.
A predictions file has one row per `prepatch_stats.parquet` row of the scored split, and a NaN prediction counts as a missing row.
Rows flagged `new_champion` are scored as their own stratum, outside the headline numbers.

`data/processed/` is committed, so `git pull` brings the latest files.
`data/predictions/` and `data/results/` are committed too, so every model's predictions and scores are shared through git.
`data/processed/MANIFEST.md` lists each file's current version, build date and row count; bump it in the same commit as the file.
File names stay fixed so nobody's code breaks; older versions are in git history.
`data/raw/` (60 MB) stays local and is rebuilt by the fetch script and `pro download`.
The variant builds in `data/processed/variants/` (one full build per data choice) stay out of git, except `comparison.json`.
The 2026 test labels are committed in `data/private/labels_test.parquet`.
The main test run was made on 2026-12-03 at 06:41 UTC, and a second logged read scored the graph stage at 07:17 UTC (`data/results/test_runs.log`). Any further read through `patch2meta.eval` needs `--i-agree-to-score-test --i-agree-to-rescore-test` and team agreement. The demo export (`patch2meta.demo.export`) also reads the test labels, to show realised outcomes.

## Block labels

Qwen3-32B labels every gameplay block with a `ChangeType` and a stated `Intent` (definitions in `schema.py`), and a fixed rule labels blocks with no gameplay line.
Intent is what Riot says it is doing ("it's time to nerf her" is a nerf even if Q damage goes up), not a prediction.
One person labels 100 random blocks, sampled across eras and block kinds, without seeing the model's labels; we report agreement per label.

## Evaluation

Train on 2019 to 2024 patches, dev on 2025, test on 2026 (26.01 to 26.20), scored after the model freeze.
Primary metric: mean within-patch Spearman between predicted and realised Δpresence, for changed, unchanged and all champions.
All models are scored by the same code in `src/patch2meta/eval/`.
Model inputs use only games played before cut(P), 00:00 UTC on the day before P's release date, when the notes are usually out.
Inputs for a 2026 patch hold the outcomes of earlier 2026 patches, so use the 2026 and 26.22 rows of `prepatch_stats.parquet` and `relation_graph.parquet` only for the frozen models' predictions.

```bash
uv run python -m patch2meta.pro download     # raw pro data into data/raw/pro/ (Leaguepedia rate-limits; allow time)
uv run python -m patch2meta.pro build        # games, patch map, labels, pre-patch statistics, relation graph
uv run python -m patch2meta.pro variants     # one build per open data choice in data/processed/variants/, compared
uv run python -m patch2meta.eval baselines   # no_change, last_delta, mean_reversion
uv run python -m patch2meta.eval score --split dev
uv run python -m patch2meta.models.lgbm.features  # data/features/lgbm_features.parquet, the LightGBM inputs
uv run python -m patch2meta.models.lgbm.groups    # post hoc: LightGBM refit per input group (report Table 8)
uv run python -m patch2meta.pro share        # optional: data/share/, a bundle with train and dev rows only
```

The Stage 2 graph for unchanged champions (RQ2, H2) is in `src/patch2meta/graphstage/`; its method, checks and dev results are in `docs/graph-stage.md`.

```bash
uv run python -m patch2meta.graphstage build      # data/predictions/graph*.csv: main (sum) and secondary (mean) models
uv run python -m patch2meta.graphstage diagnose   # train and dev checks into data/results/graph_stage_diagnostics.json
```

## Demo site

Live at **https://patch2meta.vercel.app**.

`web/` is the patch-day demo: a static React site (Vite, TanStack Router and Query, Tailwind, GSAP) that replays every 2025 dev and 2026 test patch as forecast against pro reality, with the model arena and the findings.
It reads only committed files, so a host needs Node alone (Vercel: Root Directory `web`).

```bash
uv run python -m patch2meta.demo.export           # web/public/data/ from predictions, results and labels
uv run python -m patch2meta.demo.export --check   # fails when the committed data is stale
uv run python -m patch2meta.demo.contract         # web/schema.json, then: pnpm --dir web gen:types
uv run --with pillow python -m patch2meta.demo.icons   # web/public/champions/, once per new champion
pnpm --dir web install && pnpm --dir web build    # type-check and build web/dist
pnpm --dir web e2e                                # Playwright walk-through of the built site, screenshots in web/test-results/
```

The JSON contract is `src/patch2meta/demo/contract.py`; the site's types are generated from it.
Per-patch scores come from `patch2meta.eval.metrics`, and the export stops unless their means equal `data/results/`.
The older single-file page (`demo/build.py`, `template.html`) and its Pages workflow are still in place.

## Conventions

- Branch per task, PR into `main`, one reviewer.
- `uv run ruff check . && uv run ruff format .` before pushing.
- No credentials or API keys in git. Put keys in `.env`.
