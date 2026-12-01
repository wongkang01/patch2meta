# Person 3: game data, polarity-aware LightGBM and the graph stage

You extract CommunityDragon ability text, audit parsed numbers, build the strongest no-prose baseline (LightGBM), export out-of-fold predictions for Person 4's residual fusion model, and build the Stage 2 relation graph.

See `docs/analysis-plan.md` for all locked choices and guardrails.

## Links

- CommunityDragon raw game data: https://raw.communitydragon.org/
  Do not use Riot's Data Dragon for ability values: they are zero after patch 12.10.

## Steps

1. **Ability text & numeric diff audit (CommunityDragon, 10.1 onward):**
   - Extract per-champion per-patch ability text for Person 4 (text model & system retrieval) and for your ability-similarity graph edges.
   - Audit Person 1's parsed numeric fields in `changes.jsonl` against CommunityDragon patch diffs; report mismatch rate and failures to Person 1.
2. **Polarity-aware LightGBM baseline (`data/predictions/lightgbm.csv`):**
   - **Fix attribute polarity:** Negate `rel_change` for lower-is-better attributes (`cooldown`, `mana cost`, `cost`, `cast time`, `recharge`, `channel`, etc.) before summing/aggregating features.
   - **Strict no-prose guardrail:** **Never** use Person 5's LLM `block_labels.jsonl` (`intent` / `change_type`) as LightGBM input features—that would leak prose and LLM hindsight into the structured baseline.
   - Features: `prepatch_stats.parquet` (including `prev_n_games` and `prev_fearless_share`), rule-parsed polarity-adjusted numeric diffs/counts from `changes.jsonl` aggregated across `riot_patches_since_prev` (C1), system change counts by kind, and neighbour-aggregated features from `relation_graph.parquet`.
   - Tune under Person 2's **rolling-origin CV** (for both `Δpresence` and `Δpriority`).
   - **Export forward-chaining OOF predictions** (patch-grouped) over train/dev so Person 4 can train the residual fusion design without in-sample shrinkage leakage.
   - Refit frozen hyperparameters on `train + dev` before the single 2026 test run, and generate prospective `26.23+` predictions.
   - *(Optional early text reference)*: Build a fast TF-IDF ridge / frozen-embedding PCA residual model on top of LightGBM as an immediate benchmark.
3. **Stage 2 graph for unchanged champions (`data/predictions/graph.csv`):**
   - Learned weighted sum over partners, counters, and substitutes from `relation_graph.parquet`.
   - Compare edge weights from game statistics vs. ability-text embedding similarity.
   - Build first on LightGBM predictions, then switch to Person 4's best text model.
   - **Do not** add a zero-sum projection (shift-invariant under Spearman/top-$k$ and empirically false).

## Who waits on you

Person 4 needs ability text and forward-chaining OOF LightGBM predictions; Person 5 uses LightGBM predictions for the demo comparison column.
