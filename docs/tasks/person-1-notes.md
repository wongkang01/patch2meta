# Person 1: patch notes, integration and data freeze

You own the patch-note pipeline, branch integration, data freeze v2, and act as the second blind human annotator for Cohen's kappa.

## Links

- Riot patch notes index (en-us): https://www.leagueoflegends.com/en-us/news/tags/patch-notes/
- LoL Wiki version pages, e.g. https://wiki.leagueoflegends.com/en-us/V9.22
- Wayback CDX API: https://web.archive.org/cdx/search/cdx

## Completed

- Raw notes fetched (`data/raw/patches.jsonl`, `data/raw/wiki/*.wikitext`, `data/raw/riot/*.html`).
- `data/processed/changes.jsonl` v3 (9,075 blocks across 192 patches, mid-patch updates stripped per C2) and `data/processed/changes_sample.csv` (150 gameplay blocks).
- Merged `person2/pro-labels` and `feat/baseline-zeroshot-llm` into `main`.
- Applied `docs/checks/fearless-fix.patch` (A1/A2), populated `riot_url` (192/194 rows) in `patch_map.csv`, rebuilt and froze `data/processed/` v2 (`games.parquet`, `patch_map.csv`, `labels.parquet`, `prepatch_stats.parquet`).
- Committed `docs/analysis-plan.md` locking data choices and pre-registered experiments.
- Added multi-annotator `--labeller` / `--from-file` support to `patch2meta.labels.human` and two-human kappa support to `patch2meta.labels.agree`; fixed CC BY-SA licensing in `patch2meta.release.hf`.

## Remaining Steps

1. **Blind second-annotator labelling (100 blocks):**
   - Independently label the exact 100 blocks in `data/processed/human_labels.jsonl` without viewing Person 5's labels:
     ```bash
     uv run python -m patch2meta.labels.human --labeller human_p1 --from-file data/processed/human_labels.jsonl
     ```
   - Alternatively, fill in the blind CSV workbook and convert to `BlockLabel` JSONL with `labeller="human_p1"`.
   - Hand `data/labels/human_p1.jsonl` to Person 5 so `patch2meta.labels.agree` computes human–human kappa and adjudicates disagreements.
2. **Wayback snapshot alignment:**
   - Either update `notes.fetch` to fetch the Wayback snapshot closest to publication for Riot pages (matching the proposal's leakage claim), or confirm the report's Leakage Controls wording accurately states live pages with Wayback fallback.
3. **Co-sign the single test run:** Review the model freeze and co-sign Person 2's single `--split test --i-agree-to-score-test` run.

## Who waits on you

Everyone reads frozen `data/processed/` v2; Person 5 waits on your blind `human_p1` labels for human–human kappa.
