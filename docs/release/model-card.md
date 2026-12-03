---
license: apache-2.0
base_model: answerdotai/ModernBERT-base
datasets:
- wongkang01/patch2meta
language:
- en
library_name: transformers
pipeline_tag: text-classification
tags:
- league-of-legends
- esports
- patch-notes
- regression
---

# Patch2Meta: pro draft forecast from patch notes

Model card following Mitchell et al. (2019).

## Model details

- **Developed by:** Wong Kang (Person 1), Jovita Eliana Djoyohadikusumo (Person 2), Elisha Tan Kai Yi (Person 3), Fazeelathunnisa D/O Jafar Sathik Basha (Person 4), and Hugo Chen (Person 5) — SUTD 50.040 Natural Language Processing, September 2026 term
- **Model type:** `answerdotai/ModernBERT-base` fine-tuned for regression (3 random seeds, averaged), fused with polarity-aware LightGBM tabular predictions in the **LightGBM-residual design** (`y - y_hat_lgbm_oof`, selected over concat-MLP by expanding-window rolling-origin CV: 0.378 vs. 0.277)
- **Input:** for one champion and one pro patch, the champion's gameplay change blocks from every Riot patch since the previous pro patch (with `[Patch X]` headers and Riot's rationale), its CommunityDragon ability text, and the patch's item, rune and system blocks; plus the champion's statistics on the previous pro patch (presence, pick and ban rates, recent changes, Fearless share) via the LightGBM base.
- **Output:** predicted change in pro draft presence from the previous pro patch, a point forecast in [−1, 1] (3-seed ensemble mean).
- **Version:** v1 (2026-12-03); trained on `changes.jsonl` v5, `ability_text.parquet` v1, and pro data v2 (fine-tuned with `w_changed = 1`, vs. CV-selected `w_changed = 4`; CV difference 0.376 vs. 0.378, within seed SD 0.006–0.008).
- **License:** Apache-2.0 (matching `answerdotai/ModernBERT-base`).
- **Code:** https://github.com/wongkang01/patch2meta
- **Live demo:** https://patch2meta.vercel.app
- **Contact:** Wong Kang (<kang_wong@mymail.sutd.edu.sg>), Jovita Eliana Djoyohadikusumo (<jovitaeliana_djoyohadikusumo@mymail.sutd.edu.sg>), Elisha Tan Kai Yi (<elisha_tan@mymail.sutd.edu.sg>), Fazeelathunnisa D/O Jafar Sathik Basha (<fazeelathunnisa_jafarsathikbasha@mymail.sutd.edu.sg>), Hugo Chen (<hugo_chen@mymail.sutd.edu.sg>)
- **Citation:** Wong Kang, Jovita Eliana Djoyohadikusumo, Elisha Tan Kai Yi, Fazeelathunnisa D/O Jafar Sathik Basha, and Hugo Chen (2026). *Patch2Meta: Forecasting League of Legends Pro Meta Shifts from Patch Notes*. SUTD 50.040 Natural Language Processing project. https://github.com/wongkang01/patch2meta

## Intended use

- **Primary use:** research on whether natural-language patch notes predict how a game's competitive meta shifts, and on what the prose adds over parsed numbers.
- **Primary users:** NLP and game-analytics researchers; esports analysts and coaches exploring a new patch.
- **Out of scope:** betting or any financial decision; solo-queue or ranked predictions (the model is trained only on pro play); patches of other games; non-English notes; treating a forecast as a statement about a champion's actual strength.

## Factors

Performance is reported separately for:

- **Changed vs unchanged champions:** champions directly changed in the notes vs champions only affected through others' changes, items or systems.
- **Draft format:** Standard vs Fearless-heavy patches (2025 onward), plus eval-only sensitivity rescoring on Fearless Game-1-only (`docs/posthoc-analysis.md`).
- **New champions:** scored as their own stratum, outside the headline numbers.
- **Disabled / pro-illegal champions:** deferred as a standalone stratum and noted in error analysis (`docs/analysis-plan.md`).
- **Tournament tier:** all tournaments (primary) and major leagues only (eval-only secondary sensitivity on dev, `docs/posthoc-analysis.md`).

## Metrics

- **Primary:** Spearman rank correlation between predicted and actual Δpresence over all champions of a patch, averaged over patches (per-patch Spearman), with 95% intervals from resampling patches and the spread over 3 random seeds.
- **Secondary:** per-patch Spearman on changed and unchanged champions separately; mean absolute error; top-10 precision for the largest risers and fallers.
- Ranking metrics are primary because what matters on patch day is which champions move most, and because presence shifts are heavy-tailed.

## Training and evaluation data

The [Patch2Meta dataset](https://huggingface.co/datasets/wongkang01/patch2meta) (see its Data Statement): patch notes 9.1–26.23 and 109,095 pro games.

- **Train:** 2019–2024 pro patches (130; residual base starts in 2020 for forward-chaining OOF). Hyperparameters were chosen by expanding-window rolling-origin cross-validation over 2021–2025.
- **Dev:** 2025 (24 pro patches).
- **Test:** 2026 (19 pro patches), scored after the model freeze (`data/results/test_runs.log`). The final model was refit on train + dev with frozen hyperparameters, so it has seen Fearless-era data.
- `block_labels.jsonl` labels are used only as auxiliary training targets in one ablation, never as inputs.

## Quantitative analyses

### Dev set (2025, 24 patches), per-patch Spearman

| Model | All champions | Changed | Unchanged | MAE |
|---|---|---|---|---|
| Mean reversion (−previous presence) | 0.152 | 0.366 | 0.125 | n/a (ranking only) |
| Reddit crowd calls | 0.079 | 0.216 | 0.031 | n/a (ranking only) |
| Zero-shot Qwen3-32B (15 post-cutoff dev patches) | 0.077 | 0.380 | −0.059 | 0.030 |
| LightGBM, numbers only (no prose) | 0.234 | 0.439 | 0.190 | 0.027 |
| **This model (`text_B_modernbert_ft`, 3-seed mean)** | **0.234** (sd 0.0003) | **0.440** (sd 0.0010) | **0.190** (sd 0.0003) | **0.027** |
| Qwen3-8B QLoRA + numbers (3-seed mean) | 0.231 (sd 0.0021) | 0.440 (sd 0.0003) | 0.187 (sd 0.0031) | 0.027 |

### Test set (2026, 19 patches, held-out freeze run)

| Model | All [95% CI] | Changed [95% CI] | Unchanged [95% CI] | MAE |
|---|---|---|---|---|
| Mean reversion | 0.178 [+0.089, +0.269] | 0.271 [+0.145, +0.399] | 0.169 [+0.075, +0.265] | n/a |
| Reddit crowd (18 patches) | 0.104 [+0.060, +0.146] | 0.379 [+0.250, +0.498] | 0.020 [−0.018, +0.056] | n/a |
| Zero-shot Qwen3-32B | 0.105 [+0.027, +0.178] | 0.369 [+0.190, +0.529] | −0.014 [−0.067, +0.041] | 0.029 |
| LightGBM, numbers only | 0.261 [+0.192, +0.334] | 0.449 [+0.313, +0.573] | 0.224 [+0.158, +0.292] | 0.026 |
| **This model (`text_B_modernbert_ft`, 3-seed mean)** | **0.261 [+0.192, +0.335]** (sd 0.0003) | **0.449 [+0.313, +0.573]** (sd 0.0021) | **0.224 [+0.158, +0.292]** (sd 0.0004) | **0.026** |
| Qwen3-8B QLoRA + numbers | 0.258 [+0.190, +0.332] | 0.444 [+0.308, +0.571] | 0.222 [+0.157, +0.288] | 0.026 |

- Paired `LightGBM − Mean reversion` (test, all): **+0.082 `[+0.036, +0.134]`** (15/19 patches).
- Paired `ModernBERT-ft − LightGBM` (test): **−0.0001 `[−0.0007, +0.0005]`** all, **−0.0000 `[−0.0007, +0.0007]`** changed — a clean null confirmed by forced-training diagnostics (`data/results/text_diagnostic_summary.csv`) and leave-one-line-out attribution (`max |w| = 0.010 pp` across 2,591 lines in `data/attribution/text_B_modernbert_ft.jsonl`).

### Pre-specified ablations (2025 dev, 3-seed means, frozen ModernBERT residual)

| Variant | All (mean ± sd) | Changed (mean ± sd) | Unchanged (mean ± sd) |
|---|---|---|---|
| Full frozen (`text_B_modernbert`) | 0.234 ± 0.0000 | 0.439 ± 0.0000 | 0.190 ± 0.0000 |
| No rationale (overall; conditioned on `rationale is not None`: 0.465 vs. 0.465 full) | 0.234 ± 0.0000 | 0.439 ± 0.0000 | 0.190 ± 0.0000 |
| No ability text | 0.226 ± 0.0148 | 0.437 ± 0.0072 | 0.190 ± 0.0003 |
| No system context | 0.204 ± 0.0065 | 0.439 ± 0.0034 | 0.157 ± 0.0017 |
| System-block retrieval | 0.229 ± 0.0089 | 0.441 ± 0.0032 | 0.183 ± 0.0124 |
| Multi-task aux head (`change_type` + `intent`) | 0.215 ± 0.0059 | 0.441 ± 0.0075 | 0.162 ± 0.0098 |
| Text only (no pre-patch stats / LightGBM base) | −0.003 ± 0.0269 | 0.177 ± 0.0193 | −0.025 ± 0.0355 |

## Ethical considerations

- The model is trained on public game data and Riot's published notes; no personal data is used.
- A public forecast could, in principle, influence how teams or players approach a patch. Forecasts are shown with their track record on past patches so that users can judge how much to trust them.
- Riot's rationale text is quoted for research under Riot's terms; the model is not endorsed by Riot Games.

## Caveats and recommendations

- Pro presence depends on team strategy, draft rules and schedules as well as on the notes. Most champions move little, and many large moves come from changes elsewhere (items, systems, other champions), which the model sees only indirectly.
- The switch to Fearless draft (mostly 2025 onward) shifts presence for reasons unrelated to the notes.
- Riot's rationale states intent, which can differ from a change's real effect.
- Pretrained language models may know past metas from their pretraining data. The project's contamination study found no measurable inflation for zero-shot LLMs (Qwen3-32B and Qwen3-235B: forecasts were no better on patches before their training cutoff), and `answerdotai/ModernBERT-base` predates all dev and test patches.
- Use forecasts to rank champions to watch on a new patch, not as exact presence values.

## How to use

```python
from patch2meta.models.text.data import load_frame
from patch2meta.models.text.load import load

rows = load_frame()
dev_rows = rows[rows["split"] == "dev"]
model = load("checkpoints/final/train")  # or checkpoints/final/trainval for 2026+
pred_delta_presence = model.predict(dev_rows)
```
