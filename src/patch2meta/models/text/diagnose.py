"""Is the design-B null a real "text adds nothing" or an under-trained residual head?

The selected Tier-A model (design B) early-stops with epoch 0 as a candidate: the zero-initialised head is
exactly the LightGBM base, so on most folds the text correction stays at zero. This forces training for a
fixed number of epochs (no early stopping) and compares three inputs under the same folds and seeds:

  real      the model's text segment vectors (own, ability, system)
  shuffled  the same vectors with rows permuted across the training/scoring frame (destroys the link
            between a champion-patch and its text, keeps the distribution): the "text is noise" control
  notext    text columns zeroed: numeric context + base only

If forced training with real text scores no better than shuffled text, the text carries no usable signal
beyond the numbers (a real null). If real beats shuffled and LightGBM, the head was under-trained.

Writes data/results/text_diagnostic.csv (per fold and seed) and text_diagnostic_summary.csv.
Usage: uv run python -m patch2meta.models.text.diagnose [--epochs 3,10,30] [--seeds 3]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from patch2meta.eval.load import RESULTS
from patch2meta.models.text import data as D
from patch2meta.models.text.cv import (
    FOLD_YEARS,
    FROM_YEAR,
    SELECTION,
    Inputs,
    fold_scores,
    patch_order,
    train_mask,
)
from patch2meta.models.text.heads import Fitted, HeadConfig, _train

ARMS = ("real", "shuffled", "notext")


def fit_fixed(X, y, base, w, changed, cfg: HeadConfig, epochs: int) -> Fitted:
    """heads.fit without early stopping: train exactly `epochs` epochs on all training rows."""
    w = w / w.mean() * np.where(changed, cfg.w_changed, 1.0)
    y_scale = float(np.std(y - base)) or 1.0
    no_aux = np.full(len(y), -1, dtype=np.int64)
    patches = cfg.extra["patches"]
    model, _ = _train(X, y, base, w, no_aux, no_aux, patches, cfg, epochs, y_scale)
    return Fitted(model, y_scale, epochs, True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", default="3,10,30", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--w-changed", type=float, default=4.0)
    args = ap.parse_args()

    sel = json.loads(SELECTION.read_text())
    enc = sel["encoder"]
    df = D.load_frame()
    inp, order = Inputs(df), patch_order()
    y_all = df["delta_presence"].to_numpy(dtype=float)
    base_all = df["base"].to_numpy(dtype=float)
    changed_all = df["changed"].fillna(False).to_numpy(bool)
    w_all = df["weight"].to_numpy(dtype=float)
    patch_all = df["patch"].to_numpy()
    n_text = sum(inp.segment(enc, s).shape[1] for s in ("own", "ability", "system"))
    print(f"design B, encoder {enc}, w_changed {args.w_changed}, lam 0; {n_text} text columns", flush=True)

    rows = []
    for seed in range(args.seeds):
        perm = np.random.default_rng(1000 + seed).permutation(len(df))
        for year in FOLD_YEARS:
            train = train_mask(df, year, FROM_YEAR)
            val = (df["year"] == year).to_numpy() & df["delta_presence"].notna().to_numpy()
            X, _ = inp.X("B", enc, {}, train)
            arms = {
                "real": X,
                "shuffled": np.hstack([X[perm, :n_text], X[:, n_text:]]),
                "notext": np.hstack([np.zeros_like(X[:, :n_text]), X[:, n_text:]]),
            }
            for arm, Xa in arms.items():
                for ep in args.epochs:
                    t0 = time.time()
                    cfg = HeadConfig(residual=True, w_changed=args.w_changed, lam=0.0, seed=seed)
                    cfg.extra["patches"] = patch_all[train]
                    f = fit_fixed(
                        Xa[train], y_all[train], base_all[train], w_all[train], changed_all[train], cfg, ep
                    )
                    pred = f.predict(Xa[val], base_all[val])
                    corr = pred - base_all[val]
                    s = fold_scores(df, val, pred)
                    rows.append(
                        {
                            "arm": arm,
                            "epochs": ep,
                            "seed": seed,
                            "year": year,
                            **s,
                            "corr_abs_mean": float(np.abs(corr).mean()),
                            "corr_rel": float(np.abs(corr).mean() / base_all[val].std()),
                            "secs": round(time.time() - t0, 1),
                        }
                    )
                    print(
                        f"  {arm:8s} {ep:2d}ep seed {seed} {year}: all {s['all']:.3f} "
                        f"changed {s['changed']:.3f} |corr|/sd(base) {rows[-1]['corr_rel']:.3f} "
                        f"({rows[-1]['secs']}s)",
                        flush=True,
                    )

    res = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    res.to_csv(RESULTS / "text_diagnostic.csv", index=False)
    cols = ["all", "changed", "unchanged", "corr_rel"]
    summ = res.groupby(["arm", "epochs"])[cols].mean()
    summ["sd_all_over_seeds"] = res.groupby(["arm", "epochs", "seed"])["all"].mean().groupby(
        level=["arm", "epochs"]
    ).std()
    # paired real - shuffled, per fold and seed
    key = ["epochs", "seed", "year"]
    r = res[res["arm"] == "real"].set_index(key)
    for other in ("shuffled", "notext"):
        o = res[res["arm"] == other].set_index(key)
        d = (r[["all", "changed"]] - o[["all", "changed"]]).groupby(level="epochs").agg(["mean", "std"])
        print(f"\nreal - {other} (mean, sd over 5 folds x seeds):\n{d.round(4)}")
    summ.to_csv(RESULTS / "text_diagnostic_summary.csv")
    print(f"\n{summ.round(4)}")
    print("\nreference (same folds): LightGBM OOF all 0.261 changed 0.508; selected B (early-stopped)",
          f"all {sel['cv']['all']:.3f} changed {sel['cv']['changed']:.3f}")


if __name__ == "__main__":
    main()
