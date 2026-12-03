---
license: TODO  # match the base model: MIT for DeBERTa-v3, Apache-2.0 for ModernBERT
base_model: TODO  # microsoft/deberta-v3-base or answerdotai/ModernBERT-base
datasets:
- TODO/patch2meta  # the Hugging Face dataset id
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

Model card following Mitchell et al. (2019). Placeholders are filled in from Person 4's final run before release; `patch2meta.release.hf --push-model` refuses to upload while any remain.

## Model details

- **Developed by:** TODO: team members' names, SUTD 50.040 Natural Language Processing, September 2026 term
- **Model type:** text encoder (TODO: DeBERTa-v3-base or ModernBERT-base) fine-tuned for regression, fused with tabular pre-patch statistics (TODO: concat-MLP or LightGBM-residual design, whichever was selected by rolling-origin CV)
- **Input:** for one champion and one pro patch, the champion's gameplay change blocks from every Riot patch since the previous pro patch (with `[Patch X]` headers and Riot's rationale), its ability text, and the patch's item, rune and system blocks; plus the champion's statistics on the previous pro patch (presence, pick and ban rates, recent changes, Fearless share).
- **Output:** predicted change in pro draft presence from the previous pro patch, a number in [−1, 1] (TODO: and an interval, if the final model gives one).
- **Version:** TODO: version and date; trained on `changes.jsonl` v5 and pro data v2.
- **License:** TODO (see the header).
- **Code:** https://github.com/wongkang01/patch2meta
- **Contact:** TODO
- **Citation:** TODO: report citation once available

## Intended use

- **Primary use:** research on whether natural-language patch notes predict how a game's competitive meta shifts, and on what the prose adds over parsed numbers.
- **Primary users:** NLP and game-analytics researchers; esports analysts and coaches exploring a new patch.
- **Out of scope:** betting or any financial decision; solo-queue or ranked predictions (the model is trained only on pro play); patches of other games; non-English notes; treating a forecast as a statement about a champion's actual strength.

## Factors

Performance is reported separately for:

- **Changed vs unchanged champions:** champions directly changed in the notes vs champions only affected through others' changes, items or systems.
- **Draft format:** Standard vs Fearless-heavy patches (2025 onward).
- **New champions:** scored as their own stratum, outside the headline numbers.
- **Disabled / pro-illegal champions:** compiled from Riot's public disable notices and scored as their own stratum alongside new champions.
- **Tournament tier:** all tournaments (primary) and major leagues only (secondary).

## Metrics

- **Primary:** Spearman rank correlation between predicted and actual Δpresence over all champions of a patch, averaged over patches (per-patch Spearman), with 95% intervals from resampling patches and the spread over TODO random seeds.
- **Secondary:** per-patch Spearman on changed and unchanged champions separately; mean absolute error; top-k precision for the largest risers and fallers.
- Ranking metrics are primary because what matters on patch day is which champions move most, and because presence shifts are heavy-tailed.

## Training and evaluation data

The [Patch2Meta dataset](TODO) (see its Data Statement): patch notes 9.1–26.23 and 109,095 pro games.

- **Train:** 2019–2024 pro patches (130). Hyperparameters were chosen by expanding-window rolling-origin cross-validation over 2019–2025.
- **Dev:** 2025 (24 pro patches).
- **Test:** 2026 (19 pro patches), scored once after the model freeze. The final model was refit on train + dev with frozen hyperparameters, so it has seen Fearless-era data.
- `block_labels.jsonl` labels are used only as auxiliary training targets in one ablation, never as inputs.

## Quantitative analyses

Dev set (2025), per-patch Spearman. Baseline numbers are from the project's evaluation code; TODO rows are filled from Person 4's and Person 3's final runs.

| Model | All champions | Changed | Unchanged | MAE |
|---|---|---|---|---|
| Mean reversion (−previous presence) | 0.152 | 0.366 | 0.125 | n/a (ranking only) |
| Reddit crowd calls | 0.079 | 0.216 | 0.031 | n/a (ranking only) |
| Zero-shot Qwen3-32B (15 post-cutoff dev patches) | 0.077 | 0.380 | −0.059 | 0.030 |
| LightGBM, numbers only (no prose) | TODO | TODO | TODO | TODO |
| **This model** | TODO | TODO | TODO | TODO |

Test set (2026, single run): TODO.

Pre-specified ablations (dev): TODO: text only, without rationale (overall and on blocks with a rationale), without ability text, without system context, with system-block retrieval, with the multi-task head.

## Ethical considerations

- The model is trained on public game data and Riot's published notes; no personal data is used.
- A public forecast could, in principle, influence how teams or players approach a patch. Forecasts are shown with their track record on past patches so that users can judge how much to trust them.
- Riot's rationale text is quoted for research under Riot's terms; the model is not endorsed by Riot Games.

## Caveats and recommendations

- Pro presence depends on team strategy, draft rules and schedules as well as on the notes. Most champions move little, and many large moves come from changes elsewhere (items, systems, other champions), which the model sees only indirectly.
- The switch to Fearless draft (mostly 2025 onward) shifts presence for reasons unrelated to the notes.
- Riot's rationale states intent, which can differ from a change's real effect.
- Pretrained language models may know past metas from their pretraining data. The project's contamination study found no measurable inflation for zero-shot LLMs (Qwen3-32B and Qwen3-235B: forecasts were no better on patches before their training cutoff), but the encoder base models used here predate all dev and test patches.
- Use forecasts to rank champions to watch on a new patch, not as exact presence values.

## How to use

TODO: loading and prediction snippet from Person 4's final code, e.g.

```python
# from patch2meta.models... import load, predict
```
