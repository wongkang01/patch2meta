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
| `block_labels.jsonl` | v2 | 2026-12-02 | 9,175 rows | `6de3f9cad11d` | 5 | `BlockLabel`: one per block (qwen/qwen3-32b or rule) plus 100 `human` |
| `human_labels.jsonl` | v1 | 2026-12-01 | 100 blocks | `e211ebd262a2` | 5 | `BlockLabel`, `labeller="human"`, from `changes_sample.csv` |
| `gold_labels.jsonl` | v1 | 2026-12-02 | 100 blocks | `4d61303c438d` | 1, 5 | `BlockLabel`, `labeller="gold"`, adjudicated on `changes.jsonl` v5 |
| `gold_labels.csv` | v1 | 2026-12-02 | 100 blocks | `86eabc245d9c` | 1, 5 | tabular mirror of `gold_labels.jsonl` (`block_id, patch, kind, name, change_type, intent`) |
| `llm_zeroshot.csv` | v2 | 2026-12-02 | 6,011 rows, 35 patches | `72e5aaa3a70c` | 5 | `Prediction`, zero-shot qwen/qwen3-32b |
| `crowd.csv` | v1 | 2026-12-02 | 7,195 rows, 42 patches | `ecc20b9ebe9a` | 5 | `Prediction`, Reddit preview-thread calls extracted by qwen/qwen3-32b |
| `ability_text.parquet` | v1 | 2026-12-02 | 126,010 rows (25,202 champion-patches, 155 patches) | `aae5a7d51d97` | 3 | `AbilityText` (zstd Parquet, 1.74 MB) |

Patches 9.1 to 26.23 (192 patches).
Rebuild with `uv run python -m patch2meta.notes.build` after fetching `data/raw/`.
Person 2's files are built from `data/raw/pro/` (`pro download`) with `uv run python -m patch2meta.pro build`, `pro draft` and `pro variants`.
`labels.parquet` v1 uses `changes.jsonl` v3. The 2026 test labels are in `data/private/labels_test.parquet` (last row); score them only in the single test run after the freeze.

`block_labels.jsonl`: built on `changes.jsonl` v5. 6,445 gameplay blocks labelled by qwen/qwen3-32b via OpenRouter (run `qwen_qwen3-32b-v1`, `patch2meta.labels.llm --backend openrouter --scope all --workers 8`, 10 blocks per request, about US$0.26), 2,630 blocks with no gameplay line by rule (`labeller="rule"`), and the 100 human rows; pick rows by `labeller`. Agreement with the adjudicated `gold_labels.jsonl` (PR #7, `4d61303c438d`): change type 0.95 (kappa 0.94), intent 0.80 (kappa 0.73); with Person 5's `human_labels.jsonl` (`e211ebd262a2`): change type 0.95 (kappa 0.94), intent 0.69 (kappa 0.58). 53 of the 100 gold labels come from blocks where Person 5 and Opus 5.5 agreed, so the gold set is not fully independent of LLM judgement. Rebuild with `patch2meta.labels.write --run qwen_qwen3-32b-v1`.
`human_labels.jsonl` is Person 5's independent hand-labelled reference, kept for inter-annotator agreement; it cannot be rebuilt (working copy: `data/labels/human.jsonl`).
`gold_labels.jsonl` (and its tabular mirror `gold_labels.csv`) is the 100-block gold set on `changes.jsonl` v5, agreed by Persons 1 and 5 (53 labels where Person 5 and Claude Opus 5.5 agreed; the other 47 reviewed by Person 1 against the guideline and agreed with Person 5); score v5 LLM label runs with `uv run python -m patch2meta.labels.agree --ref data/processed/gold_labels.jsonl --run <run>`.
`llm_zeroshot.csv`: qwen/qwen3-32b via OpenRouter on `changes.jsonl` v5, patches 25.10 to 26.22 after Qwen3's release (cutoff 2025-04-29, so only these are leak-free); champions the model left out are 0. About US$0.06. Note: `llm_zeroshot.csv` v2 was built with the prompt at `74d5878`, before the P' Fearless-share line was added to `zeroshot_prompt.txt` for the contamination study. Rebuild with `patch2meta.baselines.llm_zeroshot --cutoff 2025-04-29 --model qwen/qwen3-32b --max-tokens 8000`.
`crowd.csv`: 109 r/leagueoflegends preview threads (Arctic Shift, comments before the cut), winner/loser calls per champion extracted by qwen/qwen3-32b via OpenRouter (about US$0.13); a repeated champion counts once and alphabetical runs of single-call padding are dropped (`crowd/extract.py`). pred_delta_presence = (winner - loser calls) / comments read, so only the order within a patch is meaningful. Covers 25.S1.1 to 26.20 (26.01 has no preview thread; 26.22 has `split="none"`, outside the default `dev,test` fetch scope). Rebuild with `patch2meta.crowd.extract --backend openrouter` then `patch2meta.crowd.predict --model qwen/qwen3-32b`.
`ability_text.parquet`: every kept pro patch from 10.1 on (client version from `patch_map.csv`), every champion, slots P, Q, W, E and R; covers 100% of the label and `prepatch_stats` rows from 10.1 on. Stored as zstd-compressed Parquet (1.74 MB vs 61.7 MB uncompressed JSONL). `text` is the plain description (no numbers); `detail` is the tooltip with per-rank numbers filled in, `null` for passives and for the 310 spell rows with no tooltip template; unresolved numbers are `?` (spells fully resolved: 62% in 10.x, 76-84% from 11.x on). CDragon has no client data for 11.7, so its descriptions are 11.6's (numbers are 11.7's). Rebuild with `uv run python -m patch2meta.cdragon.fetch` (cache in `data/raw/cdragon/`, about 8 hours) and `uv run python -m patch2meta.cdragon.text`.

## History

- `ability_text.parquet` v1, 2026-12-02: first build from CommunityDragon (stored as zstd Parquet instead of JSONL to avoid 61.7 MB repo bloat).
- 2026-12-02: `llm_zeroshot.csv` v2 (qwen/qwen3-32b on v5 notes, all 35 patches; v1 was Qwen3-8B-AWQ on v3 notes without 26.15) and `crowd.csv` v1 added.
- `block_labels.jsonl` v2, 2026-12-02: relabelled every gameplay block on `changes.jsonl` v5 with qwen/qwen3-32b via OpenRouter (v1: Qwen3-8B-AWQ on v3 notes); agreement with the human labels up from 0.88 / 0.64 to 0.95 / 0.69 (type / intent).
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
