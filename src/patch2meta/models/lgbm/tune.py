"""Tune LightGBM by expanding-window rolling-origin CV over 2019-2025 (docs/analysis-plan.md, 2.1).

Folds: for each year Y in 2021..2025, fit on train/dev patches released before Y and score Y.
Score per fold: mean within-patch Spearman on all rows and on changed rows (new_champion rows left out,
as in the eval code's headline). Selection metric: the mean of the two, averaged over folds.
Each configuration is trained once per fold up to its largest tree count and scored at several tree
counts, so the number of trees is tuned with the rest. The 2026 test split is never read.

Writes data/results/lgbm_tuning.csv (every configuration x tree count) and
src/patch2meta/models/lgbm/best_params.json (the chosen configuration, read by train.py).

Usage: uv run python -m patch2meta.models.lgbm.tune [--n-configs 40]
"""

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from patch2meta.eval.load import RESULTS
from patch2meta.eval.metrics import patch_spearman
from patch2meta.models.lgbm.train import (
    BEST,
    CATEGORICAL,
    PARAMS,
    TARGET,
    config_columns,
    config_params,
    load_data,
)

FOLD_YEARS = (2021, 2022, 2023, 2024, 2025)
TREE_COUNTS = (100, 200, 300, 500, 800, 1200, 1600)
SPACE = {
    "objective": ["huber", "huber", "regression"],
    "alpha": [0.02, 0.05, 0.1],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "num_leaves": [7, 15, 31, 63],
    "min_data_in_leaf": [20, 50, 100, 200],
    "feature_fraction": [0.5, 0.7, 0.9],
    "bagging_fraction": [0.7, 0.8, 1.0],
    "lambda_l2": [0.0, 1.0, 10.0],
    "neighbours": [True, False],  # keep the nb_ relation-graph features
}


def sample_configs(n: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    v1 = {k: PARAMS[k] for k in SPACE if k in PARAMS} | {"neighbours": True}
    configs, seen = [v1], {json.dumps(v1, sort_keys=True)}
    while len(configs) < n:
        c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        key = json.dumps(c, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            configs.append(c)
    return configs


def fold_scores(pred: np.ndarray, valid: pd.DataFrame) -> tuple[float, float]:
    x = valid[["patch", TARGET, "changed"]].assign(pred_delta_presence=pred)
    return float(patch_spearman(x)[0].mean()), float(patch_spearman(x[x["changed"]])[0].mean())


def run(df: pd.DataFrame, configs: list[dict]) -> pd.DataFrame:
    rows = []
    usable = df[(df["split"] != "test") & ~df["new_champion"]]
    for i, config in enumerate(configs):
        t = time.time()
        cols = config_columns(df, config)
        for year in FOLD_YEARS:
            train, valid = usable[usable["year"] < year], usable[usable["year"] == year]
            data = lgb.Dataset(
                train[cols], train[TARGET], weight=train["weight"], categorical_feature=CATEGORICAL
            )
            booster = lgb.train(config_params(config, seed=0), data, max(TREE_COUNTS))
            for n in TREE_COUNTS:
                s_all, s_changed = fold_scores(booster.predict(valid[cols], num_iteration=n), valid)
                rows.append({"config": i, "year": year, "trees": n, "all": s_all, "changed": s_changed})
        print(f"config {i}: {time.time() - t:.0f}s {config}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-configs", type=int, default=40)
    args = ap.parse_args()

    df = load_data()
    configs = sample_configs(args.n_configs)
    res = run(df, configs)
    res["score"] = (res["all"] + res["changed"]) / 2
    summary = res.groupby(["config", "trees"])[["all", "changed", "score"]].mean().reset_index()
    summary["score_sd_over_folds"] = res.groupby(["config", "trees"])["score"].std().values
    summary = summary.join(pd.DataFrame(configs), on="config").sort_values("score", ascending=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    res.to_csv(RESULTS / "lgbm_tuning_folds.csv", index=False)
    summary.to_csv(RESULTS / "lgbm_tuning.csv", index=False)

    best = summary.iloc[0]
    config = configs[int(best["config"])]
    BEST.write_text(
        json.dumps(
            {
                "config": config,
                "trees": int(best["trees"]),
                "cv": {k: round(float(best[k]), 4) for k in ("all", "changed", "score")},
                "folds": list(FOLD_YEARS),
                "n_configs": len(configs),
            },
            indent=2,
        )
        + "\n"
    )
    v1 = summary[summary["config"] == 0].iloc[0]
    print(f"\nv1 config best at {int(v1['trees'])} trees: all {v1['all']:.3f} changed {v1['changed']:.3f}")
    print(summary.head(10).round(3).to_string(index=False))
    per_year = res[(res["config"] == best["config"]) & (res["trees"] == best["trees"])]
    print("best per fold:\n", per_year[["year", "all", "changed"]].round(3).to_string(index=False))
    print("wrote", BEST)


if __name__ == "__main__":
    main()
