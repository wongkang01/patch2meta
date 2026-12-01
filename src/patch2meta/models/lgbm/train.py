"""Train the numbers-only LightGBM baseline (v1) and the ridge reference; write dev predictions.

Protocol (dev stays untouched until scoring):
  1. Fit on train patches released before 2024, early-stop on the 2024 train patches to pick the
     number of trees.
  2. Refit on all train patches (2019-2024) with that many trees; predict every dev (2025) row.
Rows with new_champion=True are left out of training: their shift reflects tournament legality, not
the notes, and the eval code scores them separately.
Sample weight: 1 / max(p(1-p)/n + p'(1-p')/n', 1e-4), the eval code's inverse-variance weight.

Writes data/predictions/lightgbm.csv and ridge.csv (dev rows), and
data/results/lightgbm_importance.csv (gain per feature).

Usage: uv run python -m patch2meta.models.lgbm.train [--seeds 5]
"""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pydantic import TypeAdapter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from patch2meta.eval.load import PATCH_MAP, PREDICTIONS, RESULTS, load_labels
from patch2meta.eval.metrics import VAR_FLOOR, label_variance
from patch2meta.models.lgbm.features import KEYS, feature_columns
from patch2meta.models.lgbm.features import OUT as FEATURES
from patch2meta.schema import Prediction

TARGET = "delta_presence"
CATEGORICAL = ["pre_main_role"]
INNER_VALID_YEAR = 2024

PARAMS = {
    "objective": "huber",
    "alpha": 0.05,  # Huber threshold, in presence units (train target sd is about 0.09)
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
}
MAX_ROUNDS = 5000


def load_data() -> pd.DataFrame:
    """Train and dev label rows joined with their features, plus weight and release year."""
    labels = load_labels(["train", "dev"])
    feats = pd.read_parquet(FEATURES).drop(columns=["split", "prev_patch"])
    df = labels.merge(feats, on=KEYS, how="left", validate="one_to_one")
    pm = pd.read_csv(PATCH_MAP, dtype={"patch": str}).set_index("patch")
    prev_n = df["prev_patch"].map(pm["n_pro_games"])
    df["weight"] = 1.0 / np.maximum(label_variance(df, prev_n), VAR_FLOOR)
    df["year"] = pd.to_datetime(df["patch"].map(pm["release_date"])).dt.year
    assert df["year"].notna().all()
    return df


def lgb_dataset(df: pd.DataFrame, cols: list[str], reference=None) -> lgb.Dataset:
    return lgb.Dataset(
        df[cols],
        df[TARGET],
        weight=df["weight"],
        categorical_feature=CATEGORICAL,
        reference=reference,
        free_raw_data=False,
    )


def fit_lightgbm(train: pd.DataFrame, cols: list[str], seed: int) -> tuple[lgb.Booster, int]:
    """Pick the tree count on the inner validation year, then refit on all of `train`."""
    params = {**PARAMS, "seed": seed}
    inner, valid = train[train["year"] < INNER_VALID_YEAR], train[train["year"] == INNER_VALID_YEAR]
    d_inner = lgb_dataset(inner, cols)
    probe = lgb.train(
        params,
        d_inner,
        MAX_ROUNDS,
        valid_sets=[lgb_dataset(valid, cols, d_inner)],
        callbacks=[lgb.early_stopping(200, verbose=False)],
    )
    rounds = max(probe.best_iteration, 50)
    return lgb.train(params, lgb_dataset(train, cols), rounds), rounds


def fit_ridge(train: pd.DataFrame, cols: list[str]):
    num = [c for c in cols if c not in CATEGORICAL]
    pre = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
                num,
            ),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="none"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                CATEGORICAL,
            ),
        ]
    )
    model = make_pipeline(pre, RidgeCV(alphas=np.logspace(-2, 4, 13)))
    X = train[cols].astype({c: "object" for c in CATEGORICAL})
    model.fit(X, train[TARGET], ridgecv__sample_weight=train["weight"])
    return model


def write_predictions(name: str, rows: pd.DataFrame, pred: np.ndarray) -> Path:
    out = pd.DataFrame(
        {
            "model": name,
            "patch": rows["patch"].values,
            "champion": rows["champion"].values,
            "pred_delta_presence": pred,
        }
    )
    TypeAdapter(list[Prediction]).validate_python(out.to_dict("records"))
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS / f"{name}.csv"
    out.to_csv(path, index=False)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    df = load_data()
    cols = feature_columns(df)
    train = df[(df["split"] == "train") & ~df["new_champion"]]
    dev = df[df["split"] == "dev"]
    print(
        f"train {len(train)} rows / {train['patch'].nunique()} patches, dev {len(dev)} rows / "
        f"{dev['patch'].nunique()} patches, {len(cols)} features; target sd {train[TARGET].std():.4f}"
    )

    preds, gains = [], []
    for seed in range(args.seeds):
        booster, rounds = fit_lightgbm(train, cols, seed)
        preds.append(booster.predict(dev[cols]))
        gains.append(pd.Series(booster.feature_importance("gain"), index=cols))
        print(f"  seed {seed}: {rounds} trees")
    print("wrote", write_predictions("lightgbm", dev, np.mean(preds, axis=0)))

    ridge = fit_ridge(train, cols)
    print(f"ridge alpha {ridge[-1].alpha_:g}")
    print(
        "wrote",
        write_predictions("ridge", dev, ridge.predict(dev[cols].astype({c: "object" for c in CATEGORICAL}))),
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    imp = pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False)
    (imp / imp.sum()).rename("gain_share").to_csv(RESULTS / "lightgbm_importance.csv", index_label="feature")
    print("top features by gain:", (imp / imp.sum()).head(12).round(3).to_dict())


if __name__ == "__main__":
    main()
