"""LightGBM base for the residual fusion design (B): one base prediction per prepatch_stats row from 2020 on.

  2020-2025 (train, dev)    forward-chaining out-of-fold predictions, data/predictions/lightgbm_oof.csv
                            (person 3's models/lgbm/oof.py: year Y from a model fit on years before Y)
  2026 test, 26.22, later   one refit on all 2019-2025 train+dev rows, the same refit oof.py uses for test

The refit is repeated here with the same settings and seeds as oof.py so its boosters can be saved
(checkpoints/final/lgbm/) and so split-`none` rows (26.22, prospective patches), which oof.py does not
predict, get a base. Its test predictions must match lightgbm_oof.csv; main() checks this.

Caveats for the report: r̂ is learned on OOF residuals but applied to test/26.22 on top of a refit on more
data; and best_params.json was tuned by CV scored on 2021-2025, so the OOF base is not fully independent of
those years.

Writes data/features/lgbm_base.csv (patch, champion, base, source) and data/features/lgbm_boosters/.
Usage: uv run python -m patch2meta.models.text.lgbm_base [--seeds 5]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from patch2meta.eval.load import PREDICTIONS
from patch2meta.models.lgbm.features import OUT as FEATURES
from patch2meta.models.lgbm.train import BEST, fit_tuned, load_data

OOF = PREDICTIONS / "lightgbm_oof.csv"
OUT = Path("data/features/lgbm_base.csv")
BOOSTERS = Path("data/features/lgbm_boosters")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    best = json.loads(BEST.read_text())
    df = load_data()
    usable = df[~df["new_champion"]]
    feats = pd.read_parquet(FEATURES)
    refit_rows = feats[feats["split"].isin(["test", "none"])].reset_index(drop=True)

    BOOSTERS.mkdir(parents=True, exist_ok=True)
    preds = []
    for seed in range(args.seeds):
        booster, cols = fit_tuned(usable, best, seed)
        booster.save_model(str(BOOSTERS / f"booster_seed{seed}.txt"))
        preds.append(booster.predict(refit_rows[cols]))
    (BOOSTERS / "columns.json").write_text(json.dumps(cols))
    refit = refit_rows[["patch", "champion"]].assign(base=np.mean(preds, axis=0), source="refit")

    oof = pd.read_csv(OOF, dtype={"patch": str})
    split = feats.set_index(["patch", "champion"])["split"]
    oof["split"] = [split.get((p, c)) for p, c in zip(oof["patch"], oof["champion"])]
    check = oof[oof["split"] == "test"].merge(refit, on=["patch", "champion"])
    gap = float((check["pred_delta_presence"] - check["base"]).abs().max())
    print(f"test rows: refit vs lightgbm_oof.csv max |diff| = {gap:.2e} over {len(check)} rows")
    if gap > 1e-6:
        raise SystemExit("the refit does not reproduce oof.py's test predictions; check settings and data")

    base = pd.concat(
        [
            oof[oof["split"].isin(["train", "dev"])][["patch", "champion"]].assign(
                base=oof["pred_delta_presence"], source="oof"
            ),
            refit,
        ],
        ignore_index=True,
    )
    assert not base.duplicated(["patch", "champion"]).any()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {base['source'].value_counts().to_dict()}, boosters in {BOOSTERS}")


if __name__ == "__main__":
    main()
