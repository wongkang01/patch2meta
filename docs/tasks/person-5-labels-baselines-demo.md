# Person 5: block labels, crowd and LLM baselines, demo

You label every change block, build two baselines that do not use our models, and build the demo.

## 1. Block labels

Every block gets a change type and a stated intent; the definitions are the `ChangeType` and `Intent` enums in `src/patch2meta/schema.py`.
Person 3 and the eval code use these labels to break results down by change type, which H1 depends on.

Rules:
- Mixed blocks (numbers and a mechanic change): label `mechanic`.
- Intent is what Riot *says*, not what you think will happen.
  Caitlyn 26.21 is a `nerf` ("it's time to nerf her"), even though her Q damage goes up.
- No rationale and numbers pointing both ways: `unclear`.

Steps, in this order:
1. Write a one-page guideline: the definitions above plus 5 to 10 worked examples.
2. Human labels first.
   From person 1's sample CSV, label 100 blocks yourself without looking at any model output.
   Save as `BlockLabel` rows with `labeller="human"`.
3. LLM labels for every block in `changes.jsonl`.
   Use a strong model (Claude Opus, GPT) with the guideline in the prompt, or a decision model (OpenRouter Jev, Gemini Decision 1) that returns calibrated probabilities.
   Save as `BlockLabel` rows with `labeller=<model id>` and `confidence` where available.
4. Compare the LLM with your 100 human labels: agreement per label and a confusion matrix.
   If one label is weak, tighten its definition in the prompt and rerun.
   If you try more than one model, keep the one that agrees best.
5. Write `data/processed/block_labels.jsonl`.

The labels describe the notes, not pro play, so it does not matter whether the LLM has read about past metas.

## 2. Baselines

- Crowd: Reddit patch preview threads posted before the notes go live, via the Arctic Shift API (https://github.com/ArthurHeitmann/arctic_shift).
  An LLM extracts winner and loser calls per champion; rank champions by net votes.
  Write `data/predictions/crowd.csv`.
- Zero-shot LLM: a hosted LLM gets the same inputs as the text model and predicts Δpresence.
  Score it only on patches released after that model's training cutoff.
  Write `data/predictions/llm_zeroshot.csv`.

Hosted LLM spend for the whole project should stay around US$10 to 15; keep API keys in `.env`.

## 3. Demo and release

- A patch-day page: champions expected to rise and fall, with intervals, and the note lines behind each call (from person 4's attribution).
  Replays any 2019 to 2026 patch next to what teams actually drafted.
  Build it on fake predictions now; switch to real ones after the freeze.
- Release the parsed change records (with source links) and per-champion stats on Hugging Face.

## Targets

- Nov 19: guideline written
- Nov 20: 100 human labels (sample from person 1 on Nov 19)
- Nov 21: LLM labels for all blocks, agreement reported
- Nov 22: crowd baseline
- Nov 23: model freeze
- Nov 30: demo with real predictions

## How to run

Put `ANTHROPIC_API_KEY=...` in `.env`. Every LLM step prints a cost estimate first; `--dry-run` stops there.
Until person 2's branch is merged, point `--pro-dir` at a folder holding their `patch_map.csv`,
`labels.parquet` and `prepatch_stats.parquet`.

```bash
# Block labels (guideline: docs/labelling-guideline.md)
uv run python -m patch2meta.labels.human                       # 100 hand labels, resumable, before any LLM run
uv run python -m patch2meta.labels.llm --scope sample --tag v1 # the 150 sample blocks, ~US$0.30
uv run python -m patch2meta.labels.agree --run claude-opus-5-5-v1
#   weak label? edit the guideline, rerun with --tag v2, compare again
uv run python -m patch2meta.labels.llm --scope all --tag v1    # ~6,400 gameplay blocks, ~US$11 as a batch
uv run python -m patch2meta.labels.write --run claude-opus-5-5-v1   # then bump MANIFEST.md

# Crowd baseline (dev and test pro patches by default)
uv run python -m patch2meta.crowd.fetch                        # Arctic Shift, slow: allow an hour or two
uv run python -m patch2meta.crowd.extract                      # LLM calls per thread
uv run python -m patch2meta.crowd.predict                      # data/predictions/crowd.csv

# Zero-shot LLM baseline: free Qwen3 on OpenRouter (see below), patches after Qwen3's release only
uv run python -m patch2meta.baselines.llm_zeroshot --cutoff 2025-04-29 --model <qwen3 id ending in :free>

# Demo (fake predictions until the freeze) and release bundle
uv run python -m patch2meta.demo.build [--predictions data/predictions/<model>.csv] [--attribution ...]
uv run python -m patch2meta.release.hf [--push user/repo]
```

Working files stay local: `data/labels/` (human and LLM labels, caches), `data/raw/crowd/`, `data/crowd/`,
`data/demo/`, `data/release/`. `data/labels/human.jsonl` exists only on your machine until
`labels.write` copies it into `block_labels.jsonl`, so back it up.
Non-gameplay blocks (only bug fixes and cosmetics) get the rule label `bug_fix` / `fix_qol` without an LLM call.

### Zero-shot with Qwen3 on OpenRouter (free)

1. Make a free account at openrouter.ai, create a key, and put `OPENROUTER_API_KEY=...` in `.env`.
2. List the free Qwen3 models and pick one with structured outputs and a context of at least 40k tokens
   (the longest prompt, 26.01, is about 28k tokens plus 4k of output):
   `uv run python -m patch2meta.baselines.llm_zeroshot --list-models`
3. Run it. `--cutoff 2025-04-29` is Qwen3's release date, so all 35 predicted patches (25.10 to 26.22) are ones
   the model cannot have seen; score the file only on those patches.
   ```bash
   uv run python -m patch2meta.baselines.llm_zeroshot --cutoff 2025-04-29 --model <id ending in :free> --dry-run
   uv run python -m patch2meta.baselines.llm_zeroshot --cutoff 2025-04-29 --model <id ending in :free>
   ```

- Free models allow 20 requests a minute and 50 a day (1,000 a day after buying US$10 of credit).
  The 35 patches fit in one day; finished patches are cached in `data/baselines/cache/`, so a rerun the next
  day only sends the rest.
- "No endpoints found that support response_format" means no free provider of that model enforces JSON
  schemas; pick another id from `--list-models`.
- `--think` turns on Qwen3's thinking mode (a separate cache, so you can compare both on dev).
