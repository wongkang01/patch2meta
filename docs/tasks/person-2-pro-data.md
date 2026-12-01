# Person 2: pro data extensions and shared evaluation

Your core pro pipeline (`games.parquet`, `labels.parquet`, `prepatch_stats.parquet`, `relation_graph.parquet`, `draft.parquet`, `patch_map.csv`, `eval/`, tests) is merged into `main`, with `fearless-fix.patch` applied and `riot_url` populated in data v2.

See `docs/analysis-plan.md` for all locked data and evaluation choices.

## Next Steps

1. **Rolling-origin (expanding-window) CV in `src/patch2meta/eval/`:**
   - Add expanding-window folds over 2019–2025 (~150 patches, leaving 2026 untouched) so Persons 3 and 4 can select models and ablations with adequate statistical power instead of tuning on 24 dev patches alone.
2. **Secondary target (`Δpriority` from `draft.parquet`):**
   - Define fixed slot weights ordered by **draft position** (not map side, per B2) and expose `Δpriority` labels and scoring in `eval/`.
   - Include a breakdown noting 2026's red-side first-pick rule change as a shift specific to `Δpriority`.
3. **Eval-only sensitivity scorers (rescoring frozen predictions without retraining):**
   - **A4 (Fearless Game-1-only):** Add a CLI option to rescore any model's frozen predictions against `--fearless-games first` labels.
   - **D1 (Major-league / tier-weighted):** Add secondary evaluation against major-league-only (or tier-weighted) labels alongside the all-tournament default.
4. **C4 disabled / pro-illegal champions stratum:**
   - Compile disabled/illegal champions across *all* splits from Riot's public disable notices using a fixed, reproducible rule, and score them as a separate stratum like `new_champion`.
5. **Post-hoc analysis utilities in `eval/`:**
   - Residualized **Riot intent vs. pro adoption** analysis (conditioned on `prev_presence` or the mean-reversion residual so it is not confounded by regression to the mean).
   - Multi-seed variance aggregation reported alongside patch bootstrap CIs and noise-ceiling framing.
6. **Single test-run stewardship & prospective scoring:**
   - Own the single `--split test --i-agree-to-score-test` run after the team freeze, plus scoring for accumulated prospective patches (`26.23+`).

## Who waits on you

Persons 3 and 4 need the rolling-origin CV harness and `Δpriority` target; the whole team uses the A4/D1 sensitivity scorers and final test table.
