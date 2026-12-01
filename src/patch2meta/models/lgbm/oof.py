"""Forward-chaining out-of-fold LightGBM predictions for person 4's residual fusion (docs/analysis-plan.md, 2.3).

Every train and dev row from 2020 to 2025 is predicted by a model fit only on earlier years: year Y by a
model trained on 2019..Y-1. No row is predicted by a model that saw it or any later patch, so person 4 can
train on y - pred under any rolling-origin split. 2019 has no earlier year and gets no row.
2026 (test) rows are predicted by one model refit on all of 2019-2025, as for the single test run; only
their features are read, never their labels.

Settings: best_params.json (tune.py), seeds averaged. Every model trains without new_champion rows, as in
train.py, but those rows are still predicted, so person 4 can choose whether to use them. Note the
settings were chosen by rolling-origin CV scored on 2021-2025, so these years' predictions are not fully
independent of the hyperparameter choice.

Writes data/predictions/lightgbm_oof.csv (Prediction rows, model=lightgbm_oof).

Usage: uv run python -m patch2meta.models.lgbm.oof [--seeds 5]
"""

import argparse
import json

import numpy as np
import pandas as pd

from patch2meta.eval.load import PATCH_MAP
from patch2meta.models.lgbm.features import OUT as FEATURES
from patch2meta.models.lgbm.train import BEST, fit_tuned, load_data, write_predictions

FIRST_OOF_YEAR = 2020
NAME = "lightgbm_oof"


def predict(train: pd.DataFrame, rows: pd.DataFrame, best: dict, seeds: int) -> np.ndarray:
    preds = []
    for seed in range(seeds):
        booster, cols = fit_tuned(train, best, seed)
        preds.append(booster.predict(rows[cols]))
    return np.mean(preds, axis=0)


def test_rows() -> pd.DataFrame:
    """Features of the 2026 test keys; labels are never read."""
    feats = pd.read_parquet(FEATURES)
    return feats[feats["split"] == "test"].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    best = json.loads(BEST.read_text())
    df = load_data()
    usable = df[~df["new_champion"]]
    parts = []
    for year in sorted(y for y in df["year"].unique() if y >= FIRST_OOF_YEAR):
        rows = df[df["year"] == year]
        train = usable[usable["year"] < year]
        parts.append(rows[["patch", "champion"]].assign(pred=predict(train, rows, best, args.seeds)))
        print(f"{year}: {len(rows)} rows from a model on {len(train)} rows before {year}", flush=True)

    test = test_rows()
    parts.append(test[["patch", "champion"]].assign(pred=predict(usable, test, best, args.seeds)))
    print(f"test: {len(test)} rows from a model refit on {len(usable)} train+dev rows", flush=True)

    out = pd.concat(parts, ignore_index=True)
    order = pd.read_csv(PATCH_MAP, dtype={"patch": str})["patch"].reset_index().set_index("patch")["index"]
    out = out.sort_values(["patch", "champion"], key=lambda s: s.map(order) if s.name == "patch" else s)
    print("wrote", write_predictions(NAME, out, out["pred"].to_numpy()))


if __name__ == "__main__":
    main()
