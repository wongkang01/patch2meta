# Person 5: block labels, contamination and crowd baselines, demo, release and stakeholders

You own block labelling agreement & full LLM labelling, the contamination study and Reddit crowd baseline, the live demo, the Hugging Face dataset + model release, and stakeholder validation.

See `docs/analysis-plan.md` for all locked choices.

## Completed

- `data/processed/human_labels.jsonl` (100 hand-labelled blocks from `changes_sample.csv`).
- `data/processed/llm_zeroshot.csv` (Qwen3-8B-AWQ zero-shot across 34 patches `25.10`–`26.22`, `26.15` missing).
- Colab vLLM notebooks (`notebooks/zeroshot_colab.ipynb`, `labels_colab.ipynb`, `crowd_colab.ipynb`).
- Single-file demo builder (`demo/build.py`, `template.html`) and HF release script (`release/hf.py`, license fixed to CC BY-SA 4.0).

## Next Steps

### 1. Block labels & double-annotator agreement (100 blocks)
- Keep the 100-block gold scope (Person 1 independently labels the same 100 blocks blindly as `human_p1`).
- Run `labels.agree` for **both** human–human kappa and human–LLM kappa:
  ```bash
  uv run python -m patch2meta.labels.agree --ref data/processed/human_labels.jsonl --other data/labels/human_p1.jsonl
  uv run python -m patch2meta.labels.agree --run <model-tag>
  ```
- Adjudicate human disagreements, refine `docs/labelling-guideline.md` if needed, run full LLM block labelling (`labels/llm.py` or `notebooks/labels_colab.ipynb`, keeping `gameplay=False` auto-ruled as `bug_fix/fix_qol`), and commit `data/processed/block_labels.jsonl` + `MANIFEST.md`.

### 2. Upgraded Contamination Study (RQ4 / H4)
- Backfill missing patch `26.15` in `llm_zeroshot.csv`.
- Add `prev_fearless_share` as **one patch-level header line** in `src/patch2meta/baselines/zeroshot_prompt.txt` (not a repeated CSV column; omit `prev_win_rate`).
- Run **pre-cutoff and post-cutoff** patches and evaluate as **`LLM − non-LLM baseline` per patch** to remove the Standard → Fearless era confound.
- Add an **anonymization arm** scrubbing **both champion names and ability names** (`Champion_01`, `Ability_Q`).
- Add a **closed-book recall probe** (ask for a champion's presence on a patch with *no notes* given) to test memorization separately from forecasting skill.
- Evaluate a **larger open model and 1–2 hosted models** alongside Qwen3-8B. Hold 2026 test scoring until the single test run.

### 3. Reddit crowd baseline
- Run `patch2meta.crowd.fetch`, `crowd.extract` (or `notebooks/crowd_colab.ipynb`), and `crowd.predict` directly against merged `data/processed/` (no `--pro-dir` workaround needed).

### 4. Demo (`demo/build.py`, `template.html`)
- Host live on **GitHub Pages** with **real model predictions + Person 4's line attributions** (never share fake-prediction builds externally).
- Add a **side-by-side Text Model vs. LightGBM column** and a **prospective forecast view (`26.23+`)**.
- Support lookup by **patch number or Riot URL** (not free-text paste, since the parser needs structured pages); add a **graph ripple view only if Person 3's H3 graph stage shows signal**.

### 5. Hugging Face release & stakeholder validation
- Confirm `riot_url` is populated (done in `patch_map.csv` v2) and keep the **CC BY-SA 4.0** license + Riot rationale provenance notice (use `--no-rationale` if publishing without Riot prose).
- Release **both** the dataset and Person 4's trained model weights with a Model Card and a Bender & Friedman **Data Statement**.
- Share the live real-prediction demo and accumulating prospective forecasts (`26.23+`) with **3–5 real stakeholders** (collegiate/semi-pro coaches or analysts), follow forecasts across multiple patches, and record structured feedback for the report and presentation.
