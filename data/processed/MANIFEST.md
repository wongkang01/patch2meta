# Processed data

File names stay fixed; the version and build date live here.
When you replace a file, bump its version, update its row in the same commit, and add a line to the history.
Check which copy you have with `shasum -a 256 <file> | cut -c1-12`.

| File | Version | Built | Rows | SHA-256 (first 12) | Producer | Contract |
|---|---|---|---|---|---|---|
| `changes.jsonl` | v5 | 2026-12-01 | 9,075 blocks | `b74f9a355f55` | 1 | `ChangeBlock` |
| `changes_sample.csv` | v5 | 2026-12-01 | 150 blocks | `20477f69b77a` | 1 | gameplay `ChangeBlock`s for hand labelling |
| `labels.parquet` | v2 | 2026-12-01 | 24,349 rows (train and dev) | `eada3f5c57f7` | 2 | `ChampionPatch` |
| `prepatch_stats.parquet` | v2 | 2026-12-01 | 27,797 rows | `190f5b348c71` | 2 | `PrePatchStats` |
| `relation_graph.parquet` | v1 | 2026-11-22 | 1,826,684 edges | `a4de2257f6d2` | 2 | `RelationEdge` |
| `patch_map.csv` | v2 | 2026-12-01 | 194 patches (192 with `riot_url`) | `0368bc719f6f` | 2 | `PatchMapRow` |
| `games.parquet` | v2 | 2026-12-01 | 109,095 games (26,872 Fearless) | `ae55ae108ca6` | 2 | games table (`pro/games.py`) |
| `draft.parquet` | v1 | 2026-11-22 | 1,752,880 draft actions | `b2fcf41f0785` | 2 | draft order (`pro/draft.py`) |
| `variants/comparison.json` | v1 | 2026-11-22 | 9 builds | `9b2b68b5af79` | 2 | data-choice comparison, train and dev only (`pro/variants.py`) |
| `data/private/labels_test.parquet` | v1 | 2026-11-22 | 3,275 rows (test) | `61f30f20edd9` | 2 | `ChampionPatch` |
| `block_labels.jsonl` | v1 | 2026-12-01 | 9,175 rows | `08eabc549f56` | 5 | `BlockLabel`: one per block (Qwen/Qwen3-8B-AWQ or rule) plus 100 `human` |
| `human_labels.jsonl` | v1 | 2026-12-01 | 100 blocks | `e211ebd262a2` | 5 | `BlockLabel`, `labeller="human"`, from `changes_sample.csv` |
| `gold_labels.jsonl` | v1 | 2026-12-02 | 100 blocks | `4d61303c438d` | 1, 5 | `BlockLabel`, `labeller="gold"`, adjudicated on `changes.jsonl` v5 |
| `gold_labels.csv` | v1 | 2026-12-02 | 100 blocks | `86eabc245d9c` | 1, 5 | tabular mirror of `gold_labels.jsonl` (`block_id, patch, kind, name, change_type, intent`) |
| `llm_zeroshot.csv` | v1 | 2026-12-01 | 5,838 rows, 34 patches | `4edb891aa801` | 5 | `Prediction`, zero-shot Qwen/Qwen3-8B-AWQ |

Patches 9.1 to 26.23 (192 patches).
Rebuild with `uv run python -m patch2meta.notes.build` after fetching `data/raw/`.
Person 2's files are built from `data/raw/pro/` (`pro download`) with `uv run python -m patch2meta.pro build`, `pro draft` and `pro variants`.
`labels.parquet` v1 uses `changes.jsonl` v3. The 2026 test labels are in `data/private/labels_test.parquet` (last row); score them only in the single test run after the freeze.

`block_labels.jsonl`: 6,445 gameplay blocks labelled by Qwen/Qwen3-8B-AWQ (run `Qwen_Qwen3-8B-AWQ-v1`, `notebooks/labels_colab.ipynb`), 2,630 blocks with no gameplay line by rule (`labeller="rule"`), and the 100 human rows; pick rows by `labeller`. Agreement with the human labels: change type 0.88 (kappa 0.85), intent 0.64 (kappa 0.51). Rebuild with `patch2meta.labels.write --run Qwen_Qwen3-8B-AWQ-v1`.
`human_labels.jsonl` is Person 5's independent hand-labelled reference (kept untouched for inter-annotator agreement; working copy: `data/labels/human.jsonl`).
`gold_labels.jsonl` (and its tabular mirror `gold_labels.csv`) is the 100-block adjudicated gold set on `changes.jsonl` v5 (53 unchanged v3 agreements, 33 Person 1 confirmations, 14 guideline-reviewed adjudications); score v5 LLM label runs with `uv run python -m patch2meta.labels.agree --ref data/processed/gold_labels.jsonl --run <run>`.
`llm_zeroshot.csv`: patches 25.10 to 26.22 after Qwen3's release (cutoff 2025-04-29), 26.15 missing; champions the model left out are 0. Rebuild with `patch2meta.baselines.llm_zeroshot` (see `notebooks/zeroshot_colab.ipynb`).

## History

- `gold_labels.jsonl` & `gold_labels.csv` v1, 2026-12-02: added 100-block adjudicated gold set on `changes.jsonl` v5 (`BlockLabel` JSONL with `labeller="gold"` for `patch2meta.labels.agree`, plus CSV mirror); `human_labels.jsonl` v1 kept intact as Person 5's independent annotations (69/100 exact match with gold: change type 0.94 / kappa 0.92, intent 0.74 / kappa 0.65).
- `changes.jsonl` v5, 2026-12-01: added `notes/content_match.py` fallback and `notes/riot.py` parser extensions (empty titled blocks inheriting non-signpost `sec_intro`, bare/prose cards, nested `h4`s, `old => new` numeric pairs, universal stat-delta & rounding cleanup rules, sub-entity/fuzzy/alias matching, own-card sibling-borrowing guard, and same-section page-order system sub-card concatenation); recovers 712 missing rationales (gameplay coverage 4,592 -> 5,304 of 6,445; 0 v4 rationale changes, 0 gameplay/key changes). Note: `human_labels.jsonl` v1 and `block_labels.jsonl` v1 were generated before v4/v5 rationale updates and should be refreshed on v5 before final agreement/model runs.
- `changes.jsonl` v4, 2026-12-01: fixed `notes/riot.py` grouped-card rationale leakage (`div.white-stone` scoping, `h4` category headers, multi-`h3.change-title` splitting, unhandled `h3` headings, removed-items callout & Classic/sub-`h2` skip, tightened loose prefix matching); 386/386 confirmed audit errors fixed (zero gameplay/key changes).
- Pro data v2, 2026-12-01: applied `docs/checks/fearless-fix.patch` (hard/reset/soft Fearless detection; +3,295 Fearless games in `games.parquet`), populated `riot_url` (192/194 rows) in `patch_map.csv` from `data/raw/patches.jsonl`, and rebuilt `labels.parquet` and `prepatch_stats.parquet` (`data/private/labels_test.parquet` unchanged).
- 2026-12-01: added `block_labels.jsonl` v1, `human_labels.jsonl` v1 (updated `e347b91`) and `llm_zeroshot.csv` v1.
- Person 2's test labels v1, 2026-11-22: `data/private/labels_test.parquet` committed; score it only in the single test run after the freeze.
- Person 2's files v1, 2026-11-22: first commit of the labels, inputs, graph, patch map, games, draft order and the data-choice comparison.
- v3, 2026-11-22: `rel_change` is (new - old) / |old| and null when old and new are not the same kind of value; 26.01 `gs` values parsed; units from `key=%` shown in `old`, `new` and `raw`.
- v2, 2026-11-20: added `tag` and `gameplay`; system blocks use 31 fixed names; rationale for 12.10 and 14.1; the sample draws only gameplay blocks.
- v1, 2026-11-19: first build. Copies of v1 and v2 were shared by hand; switch to this version.
