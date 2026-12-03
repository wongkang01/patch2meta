"""Build the Stage 2 graph predictions and their dev diagnostics. Usage:

  uv run python -m patch2meta.graphstage build       write data/predictions/graph*.csv (dev and test rows)
  uv run python -m patch2meta.graphstage diagnose    dev-only checks into data/results/graph_stage_diagnostics.json

Dev rows use weights fitted on train patches; test rows use weights refitted on train and dev patches,
the same rule as the LightGBM base. Neither command reads the 2026 test labels.
"""

import argparse
import json

import numpy as np
import pandas as pd

from patch2meta.eval.metrics import PRED, TRUE, patch_spearman
from patch2meta.graphstage.stage import (
    ABILITY_TEXT,
    GAME_RELATIONS,
    GRAPH,
    HOWS,
    KEYS,
    LABELS,
    PATCH_MAP,
    PREDICTIONS,
    fit,
    fit_rows,
    frame,
    load_base,
    load_keys,
    predict,
    text_edges,
)
from patch2meta.pro.labels import changed_pairs
from patch2meta.pro.patches import patch_key

RESULTS_PATH = "data/results/graph_stage_diagnostics.json"
FITS = {"dev": ("train",), "test": ("train", "dev")}
KINDS = {"_only": (False, False), "": (True, False), "_text": (True, True)}  # suffix: (residual, text)


def model_name(how: str, kind: str) -> str:
    return f"graph{HOWS[how]}{kind}"


def inputs():
    keys = load_keys()
    pm = pd.read_csv(PATCH_MAP, dtype={"patch": str})
    pairs = changed_pairs(pm)
    if pairs is None:
        raise SystemExit("data/processed/changes.jsonl is missing; `changed` is needed for every row")
    keys["changed"] = [(p, c) in pairs for p, c in zip(keys["patch"], keys["champion"])]
    labels = pd.read_parquet(LABELS)
    base = load_base()
    edges = pd.read_parquet(
        GRAPH, columns=["patch", "champion", "neighbour", "relation", "share", "window_last"]
    )
    text = text_edges(pd.read_parquet(ABILITY_TEXT), keys)
    return keys, labels, base, edges, text


def build_one(how, kind, keys, labels, base, edges, text, target_splits=("dev", "test"), fit_splits=None):
    """Predictions for the target splits; each split uses its own fit (FITS unless fit_splits given)."""
    residual, with_text = KINDS[kind]
    df = frame(how, with_text, base, keys, edges.drop(columns="window_last"), text)
    out, fits = [], {}
    for split in target_splits:
        rows = fit_rows(df, labels, fit_splits or FITS[split])
        y = rows["delta_presence"] - (rows["base"] if residual else 0)
        rel = [c for c in df.columns if c in (*GAME_RELATIONS, "text")]
        beta, a = fit(rows[rel], y, rows["patch"])
        fits[split] = {"beta": beta.round(6).to_dict(), "intercept": round(a, 8), "n_fit_rows": len(rows)}
        d = df[df["split"] == split]
        out.append(d[KEYS].assign(pred_delta_presence=predict(d, beta, a, residual, d["changed"]).values))
    return pd.concat(out, ignore_index=True), fits, df


def cmd_build() -> None:
    keys, labels, base, edges, text = inputs()
    summary = {}
    for how in HOWS:
        for kind in KINDS:
            name = model_name(how, kind)
            preds, fits, _ = build_one(how, kind, keys, labels, base, edges, text)
            preds = preds.dropna(subset=["pred_delta_presence"])
            preds.insert(0, "model", name)
            preds.to_csv(PREDICTIONS / f"{name}.csv", index=False)
            summary[name] = fits
            print(f"{name}: {len(preds)} rows; dev β {fits['dev']['beta']}; test β {fits['test']['beta']}")
    (PREDICTIONS.parent / "results").mkdir(exist_ok=True)
    with open("data/results/graph_stage_fits.json", "w") as f:
        json.dump(summary, f, indent=2)


def dev_unchanged_spearman(preds: pd.DataFrame, labels: pd.DataFrame) -> pd.Series:
    lab = labels[(labels["patch"].isin(preds["patch"])) & ~labels["changed"] & ~labels["new_champion"]]
    m = lab.merge(preds[KEYS + [PRED]], on=KEYS, how="inner")
    return patch_spearman(m[[*KEYS, PRED, TRUE]])[0]


def beta_ci(rows: pd.DataFrame, rel: list[str], residual: bool, n_boot: int = 300) -> dict:
    """95% interval of each β, resampling fit patches."""
    rng = np.random.default_rng(0)
    patches = rows["patch"].unique()
    by = {p: d for p, d in rows.groupby("patch")}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(patches, size=len(patches))
        d = pd.concat([by[p].assign(patch=f"{p}#{i}") for i, p in enumerate(pick)])
        y = d["delta_presence"] - (d["base"] if residual else 0)
        draws.append(fit(d[rel], y, d["patch"])[0])
    q = pd.DataFrame(draws).quantile([0.025, 0.975])
    return {r: [round(q.loc[0.025, r], 6), round(q.loc[0.975, r], 6)] for r in rel}


def cmd_diagnose() -> None:
    keys, labels, base, edges, text = inputs()
    report: dict = {}

    # Leakage: graph windows end before the forecast patch; text comes from P' or earlier.
    report["graph_window_before_patch"] = bool(
        (edges["window_last"].map(patch_key) < edges["patch"].map(patch_key)).all()
    )
    report["n_text_edges"] = len(text)

    # `changed` recomputed from changes.jsonl matches labels.parquet on train and dev.
    chk = keys.merge(labels[KEYS + ["changed"]], on=KEYS, suffixes=("", "_label"))
    report["changed_matches_labels"] = {
        "rows": len(chk),
        "mismatches": int((chk["changed"] != chk["changed_label"]).sum()),
    }

    # Coverage of the base model and of neighbours, per split.
    cov = {}
    for split in ("dev", "test"):
        k = keys[keys["split"] == split].merge(base.reset_index(), on=KEYS, how="left")
        e = edges[edges["patch"].isin(k["patch"])]
        has = e.groupby(["patch", "champion"])["relation"].agg(set)
        cov[split] = {
            "rows": len(k),
            "base_missing": int(k["base"].isna().sum()),
            "rows_with_no_neighbour": int(len(k) - k.set_index(KEYS).index.isin(has.index).sum()),
        }
    report["coverage"] = cov

    # Dev results: each model's fit on train, its unchanged-row Spearman on dev, and β intervals.
    lab_dev = labels[labels["patch"].isin(keys.loc[keys["split"] == "dev", "patch"])]
    lgbm = base.reset_index().rename(columns={"base": PRED})
    report["dev_unchanged_spearman"] = {
        "lightgbm_oof": round(dev_unchanged_spearman(lgbm, lab_dev).mean(), 4)
    }
    report["beta_ci_train_fit"] = {}
    for how in HOWS:
        for kind, (residual, _) in KINDS.items():
            name = model_name(how, kind)
            preds, fits, df = build_one(how, kind, keys, labels, base, edges, text, ("dev",))
            report["dev_unchanged_spearman"][name] = round(dev_unchanged_spearman(preds, lab_dev).mean(), 4)
            rel = list(fits["dev"]["beta"])
            report["beta_ci_train_fit"][name] = {
                "beta": fits["dev"]["beta"],
                "ci": beta_ci(fit_rows(df, labels, ("train",)), rel, residual),
            }

    # Robustness 1: fit on 2022-2024 train patches only.
    late = keys[(keys["split"] == "train") & keys["patch"].str.match(r"^(12|13|14)\.")]["patch"].unique()
    keys_late = keys.assign(split=np.where(keys["patch"].isin(late), "late", keys["split"]))
    report["dev_unchanged_spearman_fit_12_to_14"] = {}
    for how in HOWS:
        for kind in KINDS:
            preds, _, _ = build_one(how, kind, keys_late, labels, base, edges, text, ("dev",), ("late",))
            report["dev_unchanged_spearman_fit_12_to_14"][model_name(how, kind)] = round(
                dev_unchanged_spearman(preds, lab_dev).mean(), 4
            )

    # Robustness 2: shuffle the neighbour predictions within each patch. The neighbours-only model
    # should fall to about 0, and base + graph to about LightGBM.
    rng = np.random.default_rng(0)
    b = base.reset_index()
    b["base"] = b.groupby("patch")["base"].transform(lambda s: rng.permutation(s.to_numpy()))
    shuffled = b.set_index(KEYS)["base"]
    report["dev_unchanged_spearman_shuffled_neighbours"] = {}
    for how in HOWS:
        for kind in ("_only", ""):
            # Signals use shuffled neighbour predictions; the base term keeps the true predictions.
            residual, with_text = KINDS[kind]
            df = frame(how, with_text, shuffled, keys, edges.drop(columns="window_last"), text)
            df["base"] = df.set_index(KEYS).index.map(base).to_numpy()
            rows = fit_rows(df, labels, ("train",))
            rel = list(GAME_RELATIONS)
            beta, a = fit(
                rows[rel], rows["delta_presence"] - (rows["base"] if residual else 0), rows["patch"]
            )
            d = df[df["split"] == "dev"]
            p = d[KEYS].assign(**{PRED: predict(d, beta, a, residual, d["changed"]).values})
            report["dev_unchanged_spearman_shuffled_neighbours"][model_name(how, kind)] = round(
                dev_unchanged_spearman(p, lab_dev).mean(), 4
            )

    # Correctness 1: with β = 0 and no intercept, `graph` reproduces the base model exactly.
    df = frame("sum", False, base, keys, edges.drop(columns="window_last"), text)
    d = df[df["split"] == "dev"]
    zero = predict(d, pd.Series(0.0, index=list(GAME_RELATIONS)), 0.0, True, d["changed"])
    report["beta_zero_reproduces_base_max_abs_diff"] = float((zero - d["base"]).abs().max())

    # Correctness 2: one champion's sum and mean signal recomputed by hand.
    row = d[~d["changed"]].iloc[0]
    e = edges[(edges["patch"] == row["patch"]) & (edges["champion"] == row["champion"])]
    e = e[e["relation"] == "partner"].merge(
        base.rename("p").rename_axis(["patch", "neighbour"]).reset_index(), on=["patch", "neighbour"]
    )
    by_hand = float((e["share"] * e["p"]).sum())
    mean_df = frame("mean", False, base, keys, edges.drop(columns="window_last"), text)
    mean_row = mean_df[(mean_df["patch"] == row["patch"]) & (mean_df["champion"] == row["champion"])]
    report["hand_check_partner_signal"] = {
        "patch": row["patch"],
        "champion": row["champion"],
        "sum_by_hand": by_hand,
        "sum_by_code": float(row["partner"]),
        "mean_by_hand": by_hand / float(e["share"].sum()),
        "mean_by_code": float(mean_row["partner"].item()),
    }

    # In-sample: Spearman on the train fit rows themselves, to tell a weak signal from a coding error.
    report["train_in_sample_unchanged_spearman"] = {}
    lab_train = labels[labels["patch"].isin(keys.loc[keys["split"] == "train", "patch"])]
    lab_train = lab_train[lab_train["patch"].isin(base.reset_index()["patch"])]
    report["train_in_sample_unchanged_spearman"]["lightgbm_oof"] = round(
        dev_unchanged_spearman(lgbm[lgbm["patch"].isin(lab_train["patch"])], lab_train).mean(), 4
    )
    keys_in = keys.assign(split=keys["split"].replace({"train": "insample"}))
    for how in HOWS:
        for kind in KINDS:
            preds, _, _ = build_one(
                how, kind, keys_in, labels, base, edges, text, ("insample",), ("insample",)
            )
            report["train_in_sample_unchanged_spearman"][model_name(how, kind)] = round(
                dev_unchanged_spearman(preds, lab_train).mean(), 4
            )

    with open(RESULTS_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="patch2meta.graphstage")
    ap.add_argument("command", choices=["build", "diagnose"])
    args = ap.parse_args()
    cmd_build() if args.command == "build" else cmd_diagnose()


if __name__ == "__main__":
    main()
