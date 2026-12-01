# Processed data

File names stay fixed; the version and build date live here.
When you replace a file, bump its version, update its row in the same commit, and add a line to the history.
Check which copy you have with `shasum -a 256 <file> | cut -c1-12`.

| File | Version | Built | Rows | SHA-256 (first 12) | Producer | Contract |
|---|---|---|---|---|---|---|
| `changes.jsonl` | v3 | 2026-11-22 | 9,075 blocks | `e5e3d6cfac95` | 1 | `ChangeBlock` |
| `changes_sample.csv` | v3 | 2026-11-22 | 150 blocks | `f84ac5b80ebd` | 1 | gameplay `ChangeBlock`s for hand labelling |
| `block_labels.jsonl` | v1 | 2026-12-01 | 9,175 rows | `08eabc549f56` | 5 | `BlockLabel`: one per block (Qwen/Qwen3-8B-AWQ or rule) plus 100 `human` |
| `human_labels.jsonl` | v1 | 2026-12-01 | 100 blocks | `e211ebd262a2` | 5 | `BlockLabel`, `labeller="human"`, from `changes_sample.csv` |
| `llm_zeroshot.csv` | v1 | 2026-12-01 | 5,838 rows, 34 patches | `4edb891aa801` | 5 | `Prediction`, zero-shot Qwen/Qwen3-8B-AWQ |

Patches 9.1 to 26.23 (192 patches).
Rebuild with `uv run python -m patch2meta.notes.build` after fetching `data/raw/`.

`block_labels.jsonl`: 6,445 gameplay blocks labelled by Qwen/Qwen3-8B-AWQ (run `Qwen_Qwen3-8B-AWQ-v1`, `notebooks/labels_colab.ipynb`), 2,630 blocks with no gameplay line by rule (`labeller="rule"`), and the 100 human rows; pick rows by `labeller`. Agreement with the human labels: change type 0.88 (kappa 0.85), intent 0.64 (kappa 0.51). Rebuild with `patch2meta.labels.write --run Qwen_Qwen3-8B-AWQ-v1`.
`human_labels.jsonl` is the hand-labelled reference for the LLM labels; it cannot be rebuilt (working copy: `data/labels/human.jsonl`).
`llm_zeroshot.csv`: patches 25.10 to 26.22 after Qwen3's release (cutoff 2025-04-29), 26.15 missing; champions the model left out are 0. Rebuild with `patch2meta.baselines.llm_zeroshot` (see `notebooks/zeroshot_colab.ipynb`).

## History

- 2026-12-01: added `block_labels.jsonl` v1, `human_labels.jsonl` v1 and `llm_zeroshot.csv` v1.
- v3, 2026-11-22: `rel_change` is (new - old) / |old| and null when old and new are not the same kind of value; 26.01 `gs` values parsed; units from `key=%` shown in `old`, `new` and `raw`.
- v2, 2026-11-20: added `tag` and `gameplay`; system blocks use 31 fixed names; rationale for 12.10 and 14.1; the sample draws only gameplay blocks.
- v1, 2026-11-19: first build. Copies of v1 and v2 were shared by hand; switch to this version.
