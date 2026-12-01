# Person 4: text models, fusion comparison, retrieval, QLoRA and attribution

You train the models that read the patch notes and isolate what prose adds over numbers. Keep other work off your plate: this is on the critical path.

See `docs/analysis-plan.md` for all locked choices and pre-registered experiments.

## GPU account (do first)

1. Find the group number in the sheet linked on eDimension.
2. Log in at http://login2.gpucluster.sutd.edu.sg:8888/ as `50040_group_<number>` and keep a booking list in the team chat (one shared account).
3. Checkpoint to `~/patch2meta/checkpoints/` (only `~` survives restarts).

## Steps

1. **Multi-patch input formatting (C1):**
   - For each `(patch, champion)`, concatenate gameplay change blocks from **every** Riot patch in `riot_patches_since_prev` in chronological order with explicit `[Patch X]` headers, followed by ability text (from Person 3) and item/rune/system blocks.
   - Apply simple line capping for extreme system-heavy outlier patches (`10.23`, `26.01`).
   - Unchanged champions receive an empty direct-change block plus ability text and shared system context.
2. **Compare both fusion designs under Person 2's rolling-origin CV (DeBERTa-v3-base & ModernBERT-base):**
   - **Concat design:** `concat(pooled_text_emb, tabular) -> MLP` with inverse-variance Huber + within-patch RankNet loss.
   - **OOF Residual design:** Predict Person 3's **forward-chaining OOF LightGBM residuals** ($y - \hat{y}_{\text{LGBM}}^{\text{OOF}}$) with inverse-variance weighting on unchanged rows.
   - Treat any changed-row loss weight as a tuned hyperparameter (unchanged rows carry 54–60% of target variance and all of H3).
3. **Pre-specified ablations & extensions:**
   - Run the 4 proposal ablations: text-only (no pre-patch stats), drop rationale (**evaluated both overall and conditioned on `rationale is not None`**), drop ability text, drop system-change context.
   - **System-block retrieval** (once Person 3 delivers ability text): retrieve/attend to relevant item/rune/system blocks per champion based on ability text, judged on unchanged champions and large system-change patches.
   - **Multi-task auxiliary head** (one pre-specified ablation): jointly predict `change_type` and Riot's stated `intent` from `block_labels.jsonl` as training targets only (never test inputs).
   - **Secondary target (`Δpriority`):** Train against Person 2's locked `Δpriority` target.
   - **Qwen3-8B QLoRA:** Run last, once encoder models and ablations are locked.
4. **Statistical rigor & Fearless refit:**
   - Run **multiple random seeds** for every final model so Person 2 can report seed variance next to patch bootstrap CIs.
   - Refit frozen hyperparameters on **`train + dev`** before the single 2026 test run so models train on Fearless data.
5. **Attribution, checkpoints & prospective outputs:**
   - Compute leave-one-sentence-out line attributions in Person 5's JSONL contract (`patch, champion, block_id, line, weight`), including a worked case study (e.g., Caitlyn `26.21`).
   - Write `data/predictions/<model>.csv` (including prospective `26.23+` forecasts) and save clean model checkpoints for Person 5's Hugging Face model release.
