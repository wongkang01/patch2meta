# Patch2Meta — Pre-Registered Analysis & Data Plan

Committed before scoring `data/private/labels_test.parquet`. Any deviation from the locked choices below must be noted explicitly in the final report.

## 1. Locked Data Choices (Data Freeze v2)

| ID | Choice | Locked Decision | Rationale |
|---|---|---|---|
| **A1/A2** | Fearless detection | Applied `docs/checks/fearless-fix.patch` (hard, reset-decider, soft) | Recovers 29 soft + 5 reset Fearless tournaments (+3,295 Fearless games). |
| **A3** | Format granularity | Per-tournament | Avoids fragile manual stage overrides. |
| **A4** | Fearless series games | **All games primary**; Game-1-only (`--fearless-games first`) as **eval-only sensitivity rescoring** | Retains all 24 dev & 19 test patches; rescores frozen predictions without retraining. |
| **B2** | `Δpriority` ordering | By **draft position** (not map side) | Handles 2026's red-side first-pick rule; report shift specific to `Δpriority`. |
| **B3** | Games without bans | Keep (default) | Dev rank agreement `0.997–0.999`; dropping loses a test patch. |
| **C1** | Multi-patch gaps `(P', P]` | Concatenate all gameplay blocks across `riot_patches_since_prev` chronologically with `[Patch X]` headers | Matches `ChampionPatch.changed` semantics. |
| **C2** | Mid-patch hotfixes | **Keep stripped from model inputs** | Preserves zero leakage at `cut(P)`; cite hotfixes in Error Analysis only. |
| **C3** | Forecast cutoff `cut(P)` | Day before release, `00:00 UTC` (default) | Zero label move vs. release day without early-reaction leakage risk. |
| **C4** | Disabled / pro-illegal champions | Compile across all splits from Riot's public disable notices by a fixed rule; score as a separate stratum like `new_champion` | Avoids test-outcome peeking while isolating non-notes presence drops. |
| **C5** | Full reworks | Keep as ordinary rows (default) | Required to test H1 (prose gains on mechanic changes & reworks). |
| **D1** | Tournament scope | **All tournaments primary**; major-league / tier-weighted as **secondary evaluation** | Keeps statistical power (174 vs. 83 patches) while transparently reporting the `0.469` construct gap. |
| **D2** | Missing-patch games | Keep dropping (default) | ~1.2% of games; date inference is noisy due to league patch lag. |
| **D3** | Min games per kept patch | 100 games (default) | Raising to 200 drops 24 train patches with zero noise-ceiling gain. |
| **Target vs. input `prev_presence`** | `ChampionPatch.prev_presence` uses all $P'$ games; `PrePatchStats.prev_presence` uses pre-cut $P'$ games | Keep full-$P'$ target (`pres_P - pres_P'_all`), pass `prev_n_games` as an input uncertainty feature, and document the pre-cut drift explicitly | Preserves clean patch-to-patch ground truth without injecting small-sample pre-cut noise into targets. |

## 2. Locked Modeling & Evaluation Protocol

1. **Model selection:** Use expanding-window **rolling-origin CV over 2019–2025 (~150 patches)**; 2026 test remains untouched until freeze.
2. **Structured baseline fairness (LightGBM):**
   - Invert `rel_change` signs for lower-is-better attributes (`cooldown`, `mana cost`, `cost`, `cast time`, `recharge`, `channel`).
   - **Forbidden:** Never pass LLM `block_labels.jsonl` (`intent` / `change_type`) as LightGBM input features (prevents prose/hindsight leakage into the no-prose baseline).
3. **Fusion comparison:** Compare **Concat** (`concat(text_emb, tabular) -> MLP`) against **Forward-Chaining OOF LightGBM Residual** ($y - \hat{y}_{\text{LGBM}}^{\text{OOF}}$) under rolling-origin CV; treat changed-row loss weight as a tuned hyperparameter; **do not** apply a zero-sum projection (shift-invariant under Spearman/top-$k$).
4. **Pre-specified ablations:**
   - Text-only (no pre-patch stats)
   - Drop rationale (**reported both overall and conditioned on `rationale is not None`**)
   - Drop ability text
   - Drop system-change context
   - System-block retrieval (after ability text lands), evaluated on unchanged champions and heavy system patches
   - Multi-task auxiliary head (`change_type` + `intent` from `block_labels.jsonl` as training targets only)
5. **Fearless refit & uncertainty:** Run multiple random seeds per final model (report seed variance alongside patch bootstrap CIs), and refit frozen hyperparameters on **`train + dev`** before the single 2026 test run so models train on Fearless data.
6. **Contamination study (RQ4/H4):**
   - Compare `LLM − non-LLM baseline` per patch pre-cutoff vs. post-cutoff (removes Standard → Fearless confound).
   - Include champion+ability anonymization arm and closed-book recall probe (no notes), across Qwen3-8B, a larger open model, and 1–2 hosted models.
   - *Deviation (2026-12-02):* Qwen3-32B replaces Qwen3-8B as the zero-shot and contamination model, since Qwen3-8B is no longer available on OpenRouter; it is the same Qwen3 release (2025-04-29), so the cutoff is unchanged.
   - *Deviation (2026-12-02):* the contamination study runs Qwen3-32B and the larger open model Qwen3-235B-A22B-2507 (release date 2025-07-22 as cutoff); no hosted model is run, for budget and because the project's OpenRouter account allows only zero-data-retention endpoints, which excluded Gemini 2.5 Flash-Lite. Whether the result carries over to other model families is therefore not tested.
   - *Deviation (2026-12-02):* the contamination study arms add the pre-cut previous-patch ($P'$) Fearless share to `zeroshot_prompt.txt`; the committed headline `llm_zeroshot.csv` v2 baseline was built at `74d5878` prior to that prompt line.
7. **Human gold labels:** 100 blocks from `changes_sample.csv` double-labelled blindly by Person 5 (`human`) and Person 1 (`human_p1`); report both human–human $\kappa$ and human–LLM $\kappa$.
   - *Deviation (2026-12-02):* Person 1 did not label the 100 blocks blind, so no human–human $\kappa$ is reported. Instead Claude Opus 5.5 labelled the same blocks; the 53 labels where Person 5 and Opus agreed were kept, Person 1 reviewed the other 47 against the guideline (keeping the Opus label in some cases and proposing a different label in others), and Person 5 agreed to each final label. `gold_labels.jsonl` (PR #7) holds these labels agreed by Persons 1 and 5 (`human_labels.jsonl` kept untouched as Person 5's independent set); because the Opus labels were among the candidates, it is not fully independent of LLM judgement.
8. **Single test run & prospective forecasts:** Designate **one** owner (Person 2, co-signed by Person 1) for the single `--split test --i-agree-to-score-test` run after freeze. Commit timestamped prospective forecasts for every new patch (`26.23+`) before pro games are played.
   - *Deviation (2026-12-03):* `data/results/test_runs.log` records two reads of `labels_test.parquet`: the main freeze run (`2026-12-03T06:41:21Z`, PR #12) and a second pre-committed read for the Stage-2 graph models (`2026-12-03T07:17:36Z`, PR #13, method committed before scoring in `ba08c17`).
   - *Deviation (2026-12-03):* Fine-tuned ModernBERT (`text_B_modernbert_ft`) and Qwen3-8B QLoRA (`text_qlora_qwen3_8b`) in PR #11 ran on Kaggle with `w_changed = 1` rather than the CV-selected `w_changed = 4` (CV difference `0.376` vs `0.378`, within seed noise `0.006–0.008`), and LightGBM/text CV folds included 2025 so dev scores are slightly optimistic (2026 test was untouched during tuning).
   - *Deviation (2026-12-03):* Deferred **B2 (`Δpriority` secondary target)**, **C4 (disabled/pro-illegal champion stratum)**, and the standalone CommunityDragon numeric diff audit; **A4 (Fearless Game-1-only)** and **D1 (Major-league-only)** eval-only sensitivity rescoring, **residualized Riot intent vs. pro adoption**, **conditioned-on-rationale dev ablation**, and **multi-seed variance** are committed in `data/results/posthoc_analysis.json` and `docs/posthoc-analysis.md` (computed on train/dev and committed result JSONs without reading `labels_test.parquet`).
   - *Clarification (2026-12-03):* `notes/fetch.py` fetches live Riot patch-notes HTML pages with mid-patch update sections stripped (`C2`) and falls back to the Wayback Machine only when live pages are unavailable; the report's Leakage Controls section should state this explicitly rather than Wayback-first capture.
