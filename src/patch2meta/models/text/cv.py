"""Tier A: rolling-origin CV of the fusion heads on frozen text vectors, ablations, and final fits.

Folds (person 3's models/lgbm/tune.py): for Y in 2021..2025, train on labelled rows of years < Y and score
year Y by mean within-patch Spearman (all, changed, unchanged; new_champion rows left out of scoring and of
training, as in the eval code and LightGBM). Training rows start in 2020 for every design, because design B
needs the out-of-fold LightGBM base, which starts in 2020; design A from 2019 is a separate run
(`--from-year 2019`).

Designs
  A   concat: [text segments | person 3's full numeric feature table] -> MLP -> y
  B   residual: [text segments | small numeric context + base] -> MLP -> y - base; final = base + r
  T   text-only: [text segments] -> MLP -> y (no numbers, no base; shared by A and B)

Commands
  grid     A and B x encoders x w_changed x lam x seeds; writes data/results/text_cv.csv and
           src/patch2meta/models/text/selection.json (the best by (all + changed)/2 over folds and seeds)
  ablate   one-change variants of the selected model (same folds and seeds): text-only, no rationale (also
           scored on rows with a rationale), no ability text, no system context, system retrieval, aux head
  final    the selected model (or a variant) fit on train -> dev rows and on train+dev -> test and
           split-none rows, per seed; writes data/predictions/text_<name>.csv (mean over seeds), per-seed
           files in data/predictions/seeds/, and text_<name>_oof.csv (2021-2025 out-of-fold + test/none)

The test labels are never read (data.load_frame asserts it).
Usage: uv run python -m patch2meta.models.text.cv grid [--encoders deberta,modernbert] [--seeds 3]
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from patch2meta.eval.load import PATCH_MAP, PREDICTIONS, RESULTS
from patch2meta.eval.metrics import patch_spearman
from patch2meta.models.lgbm.train import write_predictions
from patch2meta.models.text import data as D
from patch2meta.models.text.heads import HeadConfig, fit

FOLD_YEARS = (2021, 2022, 2023, 2024, 2025)
FROM_YEAR = 2020
SELECTION = Path(__file__).with_name("selection.json")  # committed, like lgbm/best_params.json
TIERA = Path("data/tiera")  # saved Tier-A fits (heads and input transforms), for attribution
SEGMENTS = ["own", "ability", "system"]
VARIANTS = {
    "full": {},
    "textonly": {"design": "T"},
    "no_rationale": {"swap": ("own", "own_no_rat")},
    "no_ability": {"drop": "ability"},
    "no_system": {"drop": "system"},
    "retrieval": {"swap": ("system", "system_retrieved")},
    "aux": {"aux": True},
}


class Inputs:
    """Builds X for a design / encoder / variant with standardization fit on the given rows."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.vectors: dict[str, D.TextVectors] = {}
        self.seg_cache: dict[tuple[str, str], np.ndarray] = {}
        self.a_cols = D.a_columns(df)
        self.b_cols = [*D.CONTEXT, "base"]

    def segment(self, enc: str, name: str) -> np.ndarray:
        if (enc, name) not in self.seg_cache:
            if enc not in self.vectors:
                self.vectors[enc] = D.TextVectors(self.df, enc)
            self.seg_cache[(enc, name)] = self.vectors[enc].segment(name)
        return self.seg_cache[(enc, name)]

    def X(self, design: str, enc: str, variant: dict, fit_rows: np.ndarray) -> tuple[np.ndarray, dict]:
        """The input matrix and the transform that made it (segments, text mean/sd, numeric scaler)."""
        segs = [s for s in SEGMENTS if s != variant.get("drop")]
        if "swap" in variant:
            a, b = variant["swap"]
            segs = [b if s == a else s for s in segs]
        text = np.hstack([self.segment(enc, s) for s in segs]).astype(np.float32)
        mu, sd = text[fit_rows].mean(0), text[fit_rows].std(0)
        sd[sd == 0] = 1
        parts = [(text - mu) / sd]
        cols = self.a_cols if design == "A" else self.b_cols if design == "B" else []
        scaler = D.fit_numeric(self.df, cols, fit_rows) if cols else None
        if scaler:
            parts.append(D.apply_numeric(self.df, scaler))
        stats = {"segments": segs, "text_mu": mu, "text_sd": sd, "numeric": scaler, "encoder": enc}
        return np.hstack(parts).astype(np.float32), stats


def patch_order() -> dict[str, int]:
    pm = pd.read_csv(PATCH_MAP, dtype={"patch": str})
    return {p: i for i, p in enumerate(pm["patch"])}


def config_name(design: str, enc: str) -> str:
    return f"text_{design}_{enc}"


def train_mask(df, years_lt: int | None, from_year: int, splits=("train", "dev")) -> np.ndarray:
    m = df["delta_presence"].notna() & ~df["new_champion"] & df["split"].isin(splits)
    m &= df["year"] >= from_year
    if years_lt is not None:
        m &= df["year"] < years_lt
    return m.to_numpy()


def fit_predict(
    inp: Inputs,
    design: str,
    enc: str,
    variant: dict,
    cfg: HeadConfig,
    train: np.ndarray,
    predict: np.ndarray,
    order: dict,
) -> tuple[np.ndarray, int, tuple]:
    """Fit on `train`, predict `predict`; also returns (fitted head, input transform) for saving."""
    df = inp.df
    residual = design == "B"
    X, stats = inp.X(design, enc, variant, train)
    base = df["base"].to_numpy(dtype=float)
    if residual and np.isnan(base[train | predict]).any():
        raise ValueError("design B needs a LightGBM base for every training and predicted row")
    aux_t = df["aux_type"].fillna(-1).to_numpy(dtype=np.int64)
    aux_i = df["aux_intent"].fillna(-1).to_numpy(dtype=np.int64)
    cfg.residual = residual
    f = fit(
        X[train],
        df["delta_presence"].to_numpy(dtype=float)[train],
        np.nan_to_num(base[train]),
        df["weight"].to_numpy(dtype=float)[train],
        df["changed"].fillna(False).to_numpy(bool)[train],
        aux_t[train],
        aux_i[train],
        df["patch"].to_numpy()[train],
        order,
        cfg,
    )
    return f.predict(X[predict], base[predict] if residual else None), f.epochs, (f, stats)


def fold_scores(df: pd.DataFrame, rows: np.ndarray, pred: np.ndarray) -> dict:
    d = df.loc[
        rows, ["patch", "delta_presence", "changed", "new_champion", "has_rationale", "heavy_system"]
    ].assign(pred_delta_presence=pred)
    d = d[~d["new_champion"]]
    ch = d[d["changed"].astype(bool)]
    return {
        "all": float(patch_spearman(d)[0].mean()),
        "changed": float(patch_spearman(ch)[0].mean()),
        "unchanged": float(patch_spearman(d[~d["changed"].astype(bool)])[0].mean()),
        "changed_with_rationale": float(patch_spearman(ch[ch["has_rationale"]])[0].mean()),
        # large system-change patches (top quartile of item/rune/system blocks): the retrieval stratum
        "heavy_system_all": float(patch_spearman(d[d["heavy_system"]])[0].mean()),
        "heavy_system_unchanged": float(
            patch_spearman(d[d["heavy_system"] & ~d["changed"].astype(bool)])[0].mean()
        ),
    }


def run_cv(
    inp: Inputs, design, enc, variant, w_c, lam, aux, seeds, from_year, order, tag, keep_preds=False
) -> tuple[list[dict], pd.DataFrame | None]:
    df = inp.df
    rows, preds = [], []
    for seed in range(seeds):
        for year in FOLD_YEARS:
            t0 = time.time()
            train = train_mask(df, year, from_year)
            val = (df["year"] == year).to_numpy() & df["delta_presence"].notna().to_numpy()
            cfg = HeadConfig(residual=design == "B", w_changed=w_c, lam=lam, aux=aux, seed=seed)
            pred, epochs, _ = fit_predict(inp, design, enc, variant, cfg, train, val, order)
            s = fold_scores(df, val, pred)
            rows.append(
                {
                    "run": tag,
                    "design": design,
                    "encoder": enc,
                    "w_changed": w_c,
                    "lam": lam,
                    "aux": aux,
                    "from_year": from_year,
                    "seed": seed,
                    "year": year,
                    "epochs": epochs,
                    "secs": round(time.time() - t0, 1),
                    **s,
                }
            )
            print(
                f"  {tag} seed {seed} {year}: all {s['all']:.3f} changed {s['changed']:.3f} "
                f"({epochs} ep, {rows[-1]['secs']}s)",
                flush=True,
            )
            if keep_preds:
                preds.append(df.loc[val, ["patch", "champion"]].assign(seed=seed, pred=pred))
    return rows, (pd.concat(preds) if keep_preds else None)


def summarise(res: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = res.groupby(by)
    cols = [
        "all",
        "changed",
        "unchanged",
        "changed_with_rationale",
        "heavy_system_all",
        "heavy_system_unchanged",
    ]
    out = g[[c for c in cols if c in res.columns]].mean()
    out["score"] = (out["all"] + out["changed"]) / 2
    per_seed = res.groupby([*by, "seed"])[["all", "changed"]].mean()
    out["score_sd_over_seeds"] = ((per_seed["all"] + per_seed["changed"]) / 2).groupby(level=by).std()
    return out.reset_index().sort_values("score", ascending=False)


def grid_path(tag: str | None) -> Path:
    return RESULTS / (f"text_cv_{tag}.csv" if tag else "text_cv.csv")


def cmd_grid(args, inp, order):
    """Run the grid; with --resume, keep complete settings already in the file and run the rest.

    Several processes can split the grid (e.g. --designs A and --designs B --tag B); `select` merges them.
    """
    path = grid_path(args.tag)
    needed = args.seeds * len(FOLD_YEARS)
    rows = pd.read_csv(path).to_dict("records") if args.resume and path.exists() else []
    count = pd.Series([r["run"] for r in rows]).value_counts().to_dict() if rows else {}
    rows = [r for r in rows if count[r["run"]] == needed]  # drop a setting that was cut off midway
    for design, enc, w_c, lam in itertools.product(args.designs, args.encoders, args.w_changed, args.lam):
        tag = f"{design}_{enc}_w{w_c}_l{lam}"
        if count.get(tag) == needed:
            print(f"  {tag}: already done", flush=True)
            continue
        r, _ = run_cv(inp, design, enc, {}, w_c, lam, False, args.seeds, FROM_YEAR, order, tag)
        rows += r
        pd.DataFrame(rows).to_csv(path, index=False)
    print(f"grid done: {path}")


def cmd_select(args, inp, order):
    """Merge every grid file, pick the best setting, run A from 2019 with the best A settings."""
    files = [p for p in RESULTS.glob("text_cv*.csv") if "summary" not in p.name]
    res = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    res = res[res["run"] != "A_from2019"].drop_duplicates(["run", "seed", "year"])
    seeds = int(res["seed"].nunique())
    summary = summarise(res, ["design", "encoder", "w_changed", "lam"])
    summary.to_csv(RESULTS / "text_cv_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    best_by_design = {
        d: summary[summary["design"] == d].iloc[0].to_dict() for d in summary["design"].unique()
    }
    best = summary.iloc[0].to_dict()
    a = best_by_design.get("A")
    from2019 = None
    if a is not None and not args.skip_from2019:
        r, _ = run_cv(
            inp, "A", a["encoder"], {}, a["w_changed"], a["lam"], False, seeds, 2019, order, "A_from2019"
        )
        f = pd.DataFrame(r)
        f.to_csv(grid_path("A_from2019"), index=False)
        from2019 = summarise(f, ["design", "encoder", "w_changed", "lam"]).iloc[0].to_dict()
    lgbm = RESULTS / "lightgbm_oof_folds.csv"
    sel = {
        "design": best["design"],
        "encoder": best["encoder"],
        "w_changed": float(best["w_changed"]),
        "lam": float(best["lam"]),
        "seeds": seeds,
        "folds": list(FOLD_YEARS),
        "from_year": FROM_YEAR,
        "cv": {k: best[k] for k in ("all", "changed", "unchanged", "score", "score_sd_over_seeds")},
        "best_by_design": best_by_design,
        "A_from2019": from2019,
        "lightgbm_oof_same_folds": pd.read_csv(lgbm).mean().drop("year").to_dict() if lgbm.exists() else None,
        "kind": "rolling_origin_cv",
    }
    D.write_json(SELECTION, sel)
    print("selected:", {k: sel[k] for k in ("design", "encoder", "w_changed", "lam")}, "->", SELECTION)


def cmd_ablate(args, inp, order):
    sel = json.loads(SELECTION.read_text())
    rows = []
    for name in args.variants:
        v = VARIANTS[name]
        design = v.get("design", sel["design"])
        r, _ = run_cv(
            inp,
            design,
            sel["encoder"],
            v,
            sel["w_changed"],
            sel["lam"],
            v.get("aux", False),
            args.seeds,
            FROM_YEAR,
            order,
            name,
        )
        rows += r
        pd.DataFrame(rows).to_csv(RESULTS / "text_ablations.csv", index=False)
    res = pd.DataFrame(rows)
    summary = summarise(res, ["run"])
    summary.to_csv(RESULTS / "text_ablations_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


def save_tiera(path: Path, design: str, fitted, stats: dict) -> None:
    """A Tier-A fit: head weights and the input transform, enough to re-predict from new text vectors."""
    path.mkdir(parents=True, exist_ok=True)
    n_in = fitted.model.shared[0].in_features
    torch.save(
        {
            "head": fitted.model.state_dict(),
            "y_scale": fitted.y_scale,
            "residual": fitted.residual,
            "aux": fitted.model.aux is not None,
            "n_in": n_in,
        },
        path / "head.pt",
    )
    np.savez(path / "text_scaler.npz", mu=stats["text_mu"], sd=stats["text_sd"])
    meta = {k: stats[k] for k in ("segments", "numeric", "encoder")} | {"design": design}
    (path / "transform.json").write_text(json.dumps(meta))


def cmd_final(args, inp, order):
    sel = json.loads(SELECTION.read_text())
    v = VARIANTS[args.variant]
    design = v.get("design", sel["design"])
    name = config_name(design, sel["encoder"]) + ("" if args.variant == "full" else f"_{args.variant}")
    df = inp.df
    dev = (df["split"] == "dev").to_numpy()
    later = df["split"].isin(["test", "none"]).to_numpy()
    seed_preds, seed_rows = [], []
    (PREDICTIONS / "seeds").mkdir(parents=True, exist_ok=True)
    for seed in range(sel["seeds"]):
        cfg = {"w_changed": sel["w_changed"], "lam": sel["lam"], "aux": v.get("aux", False), "seed": seed}
        p_dev, _, art = fit_predict(
            inp,
            design,
            sel["encoder"],
            v,
            HeadConfig(design == "B", **cfg),
            train_mask(df, 2025, FROM_YEAR, ("train",)),
            dev,
            order,
        )
        save_tiera(TIERA / name / "train" / f"seed{seed}", design, *art)
        parts = [df.loc[dev, ["patch", "champion"]].assign(pred=p_dev)]
        if not args.dev_only:
            p_later, _, art = fit_predict(
                inp,
                design,
                sel["encoder"],
                v,
                HeadConfig(design == "B", **cfg),
                train_mask(df, None, FROM_YEAR),
                later,
                order,
            )
            save_tiera(TIERA / name / "trainval" / f"seed{seed}", design, *art)
            parts.append(df.loc[later, ["patch", "champion"]].assign(pred=p_later))
        out = pd.concat(parts)
        write_predictions(f"{name}_seed{seed}", out, out["pred"].to_numpy())
        Path(PREDICTIONS / f"{name}_seed{seed}.csv").rename(PREDICTIONS / "seeds" / f"{name}_seed{seed}.csv")
        seed_preds.append(out.set_index(["patch", "champion"])["pred"])
        seed_rows.append({"seed": seed, **fold_scores(df, dev, p_dev)})
        print(f"seed {seed}: dev {seed_rows[-1]}", flush=True)
    mean = pd.concat(seed_preds, axis=1).mean(axis=1).reset_index()
    print("wrote", write_predictions(name, mean, mean[0].to_numpy()))
    D.write_json(
        RESULTS / f"{name}_seeds.json",
        {
            "model": name,
            "kind": "dev (train fit, 2020-2024)",
            "tier": "A (frozen encoder)",
            "seeds": seed_rows,
        },
    )
    if args.variant == "full" and not args.dev_only:
        _, oof = run_cv(
            inp,
            design,
            sel["encoder"],
            v,
            sel["w_changed"],
            sel["lam"],
            False,
            sel["seeds"],
            FROM_YEAR,
            order,
            "oof",
            keep_preds=True,
        )
        oof = oof.groupby(["patch", "champion"])["pred"].mean().reset_index()
        later_rows = mean[mean["patch"].isin(set(df.loc[later, "patch"]))].rename(columns={0: "pred"})
        both = pd.concat([oof, later_rows], ignore_index=True)
        print(
            "wrote",
            write_predictions(f"{name}_oof", both, both["pred"].to_numpy()),
            "(out-of-fold 2021-2025 + test/none from the train+dev fit)",
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--designs", default="A,B", type=lambda s: s.split(","))
    g.add_argument("--encoders", default="deberta,modernbert", type=lambda s: s.split(","))
    g.add_argument("--w-changed", default="1,2,4", type=lambda s: [float(x) for x in s.split(",")])
    g.add_argument("--lam", default="0,0.5", type=lambda s: [float(x) for x in s.split(",")])
    g.add_argument("--seeds", type=int, default=3)
    g.add_argument("--tag", help="results file suffix, for splitting the grid across processes")
    g.add_argument("--resume", action="store_true")
    sl = sub.add_parser("select")
    sl.add_argument("--skip-from2019", action="store_true")
    a = sub.add_parser("ablate")
    a.add_argument(
        "--variants", default=",".join(k for k in VARIANTS if k != "full"), type=lambda s: s.split(",")
    )
    a.add_argument("--seeds", type=int, default=3)
    f = sub.add_parser("final")
    f.add_argument("--variant", default="full", choices=list(VARIANTS))
    f.add_argument("--dev-only", action="store_true")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    df = D.load_frame()
    print(f"frame: {len(df)} rows, {int(df['delta_presence'].notna().sum())} labelled", flush=True)
    inp, order = Inputs(df), patch_order()
    {"grid": cmd_grid, "select": cmd_select, "ablate": cmd_ablate, "final": cmd_final}[args.command](
        args, inp, order
    )


if __name__ == "__main__":
    main()
