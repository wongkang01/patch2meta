# Stage 2 graph for unchanged champions (RQ2, H2)

This note fixes the graph-stage method before its test score is read.
Person 2 (Jovita) built the stage on 3 Dec 2026, after taking it over from Person 3 (Elisha).

## Disclosure

The main test run was made on 2026-12-03 at 06:41 UTC (`data/results/test_runs.log`), before this stage existed.
Every model in that run had its test score known before the graph stage was built.
The method below is fixed by the commit that adds this file, and that commit is pushed before the graph models are scored.
The graph models are then scored in one further test read with `--i-agree-to-rescore-test`, which the log records as a second read.
The main and secondary models are both reported, whichever scores better.

Suggested sentence for the report:
"The graph stage (H2) was specified and built after the main test results were known; its method was fixed in a commit before it was scored in a second, logged test read."

## Question

H2 in the proposal has two parts.

- **H2a:** on unchanged champions, the graph stage beats "no change".
- **H2b:** edges from ability-text similarity add to edges from game statistics.

This note also reports a third comparison, which the proposal implies but does not state.

- **H2c:** on unchanged champions, LightGBM plus the graph stage beats LightGBM alone.
  H2c matters because LightGBM already uses neighbour features built from the same relation graph.

## Inputs

| Input | File | Notes |
|---|---|---|
| Relations | `data/processed/relation_graph.parquet` | Partners, counters and substitutes per forecast patch, from games before cut(P). `share` is the edge weight. |
| Neighbour predictions | `data/predictions/lightgbm_oof.csv` | Out-of-fold for 2020 to 2025; 2026 from the train + dev refit (PR #5). |
| Ability text | `data/processed/ability_text.parquet` | The same file as PR #5 (blob `1fd4468`), used for the text relation. |
| `changed` | `data/processed/changes.jsonl` through `pro.labels.changed_pairs` | Known when the notes are published. Matches `labels.parquet` on all 24,349 train and dev rows. |

The proposal says to switch the base from LightGBM to the best text model.
The text models' predictions equal LightGBM's (largest difference 1e-17 for `text_B_modernbert`), so the switch would not change any result.

## Method

### Neighbour signal

For champion `c` on forecast patch `P` and relation `r`, with `pred(n)` the base model's predicted shift of neighbour `n` on the same patch:

```
main model (proposal)   S_r(c) = Σ_n share(c, n) · pred(n)
secondary model         S_r(c) = Σ_n share(c, n) · pred(n) / Σ_n share(c, n)
```

A neighbour without a base prediction is left out of the sum and of the secondary model's denominator.
A champion with no scored neighbour in relation `r` gets `S_r(c) = 0`.

### Why a secondary model

The proposal's weighted sum grows with the total edge weight a champion has.
On patch 26.05, the total partner share runs from 0.23 for a rarely played champion to 3.70 for Ahri, and its Spearman correlation with the champion's previous presence is 0.91 (0.84 for counters, 0.02 for substitutes).
The summed signal therefore mixes the neighbours' predicted shifts with the champion's own popularity.
The secondary model divides by the total edge weight, so it keeps only the neighbours' predicted shifts.
The main model stays as the proposal wrote it; the secondary model is a declared sensitivity check, not a replacement.

### Models

Each model exists in a main version (sum) and a secondary version (mean), giving six prediction files.

| Main | Secondary | Prediction | Answers |
|---|---|---|---|
| `graph_only` | `graph_mean_only` | `Σ_r β_r S_r(c) + a` for every row | H2a, against `no_change` |
| `graph` | `graph_mean` | `base(c) + Σ_r β_r S_r(c) + a` for unchanged rows; `base(c)` for changed rows | H2c, against `lightgbm_oof` |
| `graph_text` | `graph_mean_text` | As `graph`, with a fourth relation `text` | H2b, against `graph` |

### Fitting

- **Rows:** unchanged, non-new champions of the fit patches that have a base prediction (from 2020; LightGBM has no 2019 predictions).
- **Target:** `delta_presence` for `graph_only`; `delta_presence − base` for `graph` and `graph_text`.
- **Estimator:** ordinary least squares on values with each patch's mean subtracted, because every metric ranks within a patch. The intercept `a` sets the mean fitted value to the mean target.
- **Fit patches:** dev rows use weights fitted on train (2020 to 2024). Test rows use weights refitted on train and dev (2020 to 2025), the same rule as the LightGBM base.
- **No tuning:** no setting was chosen by dev score. The text relation's `k = 10` was set before any dev score was computed.

### Text relation

The proposal names ability-text embedding similarity, which needs a GPU run.
This stage uses TF-IDF cosine similarity on the ability names and descriptions (P, Q, W, E, R) instead.
The text for patch `P` comes from the latest patch with ability text at or before `P'`, so the forecast patch's own changes are not in it.
Champion-name tokens and tokens of two letters or fewer are removed.
Each champion links to its 10 most similar champions on the patch, with the cosine as `share`.
Spot checks show mixed quality: Malphite links to Sion, Nautilus and Braum, but Jinx links to Briar and Blitzcrank.

### Not covered

- **26.22 forecasts:** `lightgbm_oof.csv` has no 26.22 rows, so the graph stage has none either.
- **Draft-slot target (`Δprio`):** not built.

## Checks on train and dev

All checks are in `data/results/graph_stage_diagnostics.json` (`uv run python -m patch2meta.graphstage diagnose`).

| Check | Result |
|---|---|
| Relation-graph windows end before the forecast patch | True for all 1.8 million edges |
| `changed` from `changes.jsonl` against `labels.parquet` | 0 mismatches in 24,349 rows |
| Base coverage | 0 missing rows in dev and test; 73 dev and 66 test rows have no neighbour and get signal 0 |
| β = 0 reproduces LightGBM | Largest difference 0.0 |
| One signal recomputed by hand (Aatrox, 25.S1.1, partner) | Sum and mean match the code exactly |
| In-sample squared error on train (within patch) | 74.45 for LightGBM, 74.22 for `graph`, as least squares requires |
| Unit tests (`tests/test_graph_stage.py`) | 6 pass, including a check that the code never reads the test labels |

## Dev results (2025, 24 patches)

Mean within-patch Spearman from `patch2meta.eval`, fitted on train.

| Model | All | Changed | Unchanged |
|---|---|---|---|
| no_change | 0.000 | 0.000 | 0.000 |
| lightgbm_oof | 0.234 | 0.439 | 0.190 |
| graph_only | 0.061 | 0.120 | 0.050 |
| graph | 0.218 | 0.439 | 0.173 |
| graph_text | 0.218 | 0.439 | 0.173 |
| graph_mean_only | 0.029 | 0.050 | 0.018 |
| graph_mean | 0.212 | 0.439 | 0.166 |
| graph_mean_text | 0.211 | 0.439 | 0.166 |

Paired differences on unchanged champions (95% patch-bootstrap interval):

| Comparison | Main (sum) | Secondary (mean) |
|---|---|---|
| H2a: graph only − no change | +0.050 [+0.012, +0.087] | +0.018 [−0.022, +0.058] |
| H2c: LightGBM + graph − LightGBM | −0.017 [−0.038, +0.005] | −0.024 [−0.047, −0.001] |
| H2b: + text − graph | +0.0001 [−0.0006, +0.0008] | −0.0002 [−0.0012, +0.0008] |

### Robustness on dev

| Variant | graph_only | graph | graph_mean_only | graph_mean |
|---|---|---|---|---|
| As specified | 0.050 | 0.173 | 0.018 | 0.166 |
| Fitted on 2022 to 2024 only (patches 12.x to 14.x) | 0.049 | 0.172 | 0.018 | 0.162 |
| Neighbour predictions shuffled within each patch | 0.030 | 0.178 | 0.011 | 0.179 |
| Train, in sample | 0.091 | 0.193 | 0.038 | 0.195 |

LightGBM scores 0.190 on dev and 0.205 on train in sample.

### Reading the dev results

- **H2a:** the main model beats "no change" on dev, but more than half of its score (0.030 of 0.050) remains when the neighbour predictions are shuffled. That part comes from the summed edge weight, which tracks the champion's own popularity, not from the neighbours. The secondary model, which removes that effect, is not distinguishable from "no change".
- **H2c:** adding the graph to LightGBM lowers the unchanged-champion score, on dev and in sample on train. The fit lowers squared error as it must, but 64% of that error comes from the 5% of rows with the largest shifts, so the weights follow a few large movers and do not improve the ranking. LightGBM's own neighbour features already carry the graph information.
- **H2b:** the text relation changes nothing. Its weights are near zero, with intervals spanning zero.
- **Weights:** in the neighbours-only models the signs are as expected (partner positive, substitute negative). In the models on top of LightGBM, partner and counter weights are negative, which reflects correlation with LightGBM's own features and should not be read as an effect.

## Test run

One further read of the test labels, after this note is pushed:

```bash
uv run python -m patch2meta.eval score --split test --i-agree-to-score-test --i-agree-to-rescore-test \
  --models no_change,lightgbm_oof,graph_only,graph,graph_text,graph_mean_only,graph_mean,graph_mean_text \
  --compare graph_only:no_change@unchanged --compare graph:lightgbm_oof@unchanged --compare graph_text:graph@unchanged \
  --compare graph_mean_only:no_change@unchanged --compare graph_mean:lightgbm_oof@unchanged \
  --compare graph_mean_text:graph_mean@unchanged
```

`no_change` and `lightgbm_oof` are rescored only because the paired comparisons need them in the same run; their scores are already known from the main run.

## Test results (2026, 19 patches)

Run on 2026-12-03 at 07:17 UTC, after commit `ba08c17` fixed the method above (second line of `data/results/test_runs.log`).
The rescored `no_change` and `lightgbm_oof` results are identical to the main run.

| Model | All | Changed | Unchanged |
|---|---|---|---|
| no_change | 0.000 | 0.000 | 0.000 |
| lightgbm_oof | 0.261 | 0.449 | 0.224 |
| graph_only | 0.106 | 0.209 | 0.095 |
| graph | 0.237 | 0.449 | 0.197 |
| graph_text | 0.237 | 0.449 | 0.196 |
| graph_mean_only | 0.070 | 0.268 | 0.042 |
| graph_mean | 0.243 | 0.449 | 0.206 |
| graph_mean_text | 0.244 | 0.449 | 0.206 |

Paired differences on unchanged champions (95% patch-bootstrap interval):

| Comparison | Main (sum) | Secondary (mean) |
|---|---|---|
| H2a: graph only − no change | +0.095 [+0.033, +0.147] | +0.042 [+0.004, +0.081] |
| H2c: LightGBM + graph − LightGBM | −0.028 [−0.082, +0.017] | −0.018 [−0.051, +0.011] |
| H2b: + text − graph | −0.0006 [−0.0019, +0.0007] | +0.0003 [−0.0005, +0.0012] |

### Reading the test results

- **H2a is supported in its stated form.** Both the main and the secondary model beat "no change" on unchanged champions, with intervals above zero. On dev, part of the main model's score came from popularity rather than neighbours (see the shuffle check), so the secondary model's +0.042 is the cleaner estimate of the neighbour effect. The shuffle check was not run on test, because it would need a third read of the test labels.
- **H2c is not supported.** Adding the graph to LightGBM does not improve unchanged-champion ranking; both point estimates are negative and both intervals include zero. LightGBM's own neighbour features already carry what the graph stage adds.
- **H2b is not supported.** The TF-IDF text relation changes nothing, as on dev. This tests TF-IDF links, not the embedding links named in the proposal.
- **Changed champions:** `graph` and `graph_text` keep LightGBM's prediction on changed rows by design, so their changed-champion scores equal LightGBM's.

## Reproduce

```bash
uv run python -m patch2meta.graphstage build      # data/predictions/graph*.csv, data/results/graph_stage_fits.json
uv run python -m patch2meta.graphstage diagnose   # data/results/graph_stage_diagnostics.json (train and dev only)
uv run pytest tests/test_graph_stage.py
```
