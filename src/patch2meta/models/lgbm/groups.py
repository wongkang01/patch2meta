"""Post hoc: which inputs the numbers-only LightGBM relies on (final report, Section 6 and Appendix J, Table 8).

Refits LightGBM as train.py does (the configuration and tree count in best_params.json, train patches without
new champions, the mean of seeds 0-4), once with every feature the frozen model uses and once per input group,
and scores 2025 dev as patch2meta.eval does (new champions left out):
  all          pre_, own_ and sys_ features: the frozen model (best_params.json turns the nb_ features off)
  stats_only   pre-patch statistics (pre_)
  notes_only   the patch notes' parsed numbers (own_, sys_) plus the champion's main role (pre_main_role)
Each group keeps the frozen model's column order, because feature_fraction picks columns by position.
Intervals and paired differences use patch2meta.eval.bootstrap with its defaults, like every other interval in
the report. Table 8's mean-reversion row is data/results/mean_reversion_dev.json. Only train and dev labels are
read.

Usage: uv run python -m patch2meta.models.lgbm.groups [--seeds 5]
Writes data/results/lightgbm_feature_groups.json.
"""

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from patch2meta.eval.bootstrap import paired_difference, patch_ci
from patch2meta.eval.load import RESULTS
from patch2meta.eval.metrics import PRED, patch_spearman
from patch2meta.models.lgbm.train import BEST, config_columns, config_params, lgb_dataset, load_data

OUT = RESULTS / "lightgbm_feature_groups.json"
SUBSETS = ("all", "changed", "unchanged")


def group_columns(cols: list[str]) -> dict[str, list[str]]:
    """The frozen model's columns, and the columns of each input group in the same order."""
    return {
        "all": cols,
        "stats_only": [c for c in cols if c.startswith("pre_")],
        "notes_only": [c for c in cols if c.startswith(("own_", "sys_")) or c == "pre_main_role"],
    }


def per_patch_scores(dev: pd.DataFrame, pred: np.ndarray) -> dict[str, pd.Series]:
    """Spearman per dev patch for all, changed and unchanged champions, as in eval's score_model."""
    base = dev.assign(**{PRED: pred})[~dev["new_champion"]]
    rows = {"all": base, "changed": base[base["changed"]], "unchanged": base[~base["changed"]]}
    return {name: patch_spearman(d)[0] for name, d in rows.items()}


def years(d: pd.DataFrame) -> str:
    lo, hi = int(d["year"].min()), int(d["year"].max())
    return str(lo) if lo == hi else f"{lo}-{hi}"


def summary(per_patch: pd.Series) -> dict:
    return {"mean": float(per_patch.mean()), "ci": patch_ci(per_patch), "n_patches": len(per_patch)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    best = json.loads(BEST.read_text())
    df = load_data()
    train = df[(df["split"] == "train") & ~df["new_champion"]]
    dev = df[df["split"] == "dev"]
    groups = group_columns(config_columns(train, best["config"]))

    scores, gains = {}, []
    for name, cols in groups.items():
        preds = []
        for seed in range(args.seeds):
            booster = lgb.train(config_params(best["config"], seed), lgb_dataset(train, cols), best["trees"])
            preds.append(booster.predict(dev[cols]))
            if name == "all":
                gains.append(pd.Series(booster.feature_importance("gain"), index=cols))
        scores[name] = per_patch_scores(dev, np.mean(preds, axis=0))

    share = pd.concat(gains, axis=1).mean(axis=1)
    share = (share / share.sum()).sort_values(ascending=False)
    by_group = share.groupby(share.index.str.split("_").str[0]).sum()
    out = {
        "settings": {
            "config": best["config"],
            "trees": best["trees"],
            "seeds": list(range(args.seeds)),
            "train_years": years(train),
            "dev_years": years(dev),
        },
        "n_features": {name: len(cols) for name, cols in groups.items()},
        "split_gain_share": {
            "by_group": {k: float(v) for k, v in by_group.items()},
            "top_features": {k: float(v) for k, v in share.head(5).items()},
        },
        "spearman": {name: {s: summary(v[s]) for s in SUBSETS} for name, v in scores.items()},
        "paired": {
            f"all_minus_{other}": {s: paired_difference(scores["all"][s], scores[other][s]) for s in SUBSETS}
            for other in ("stats_only", "notes_only")
        },
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")

    for name in groups:
        means = "  ".join(f"{s} {out['spearman'][name][s]['mean']:.3f}" for s in SUBSETS)
        print(f"{name:11s} {out['n_features'][name]:3d} features  {means}")
    d = out["paired"]["all_minus_stats_only"]["all"]
    print(
        f"all - stats_only, all champions: {d['mean_difference']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
    )
    print("split-gain share by group:", {k: round(v, 2) for k, v in by_group.items()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
