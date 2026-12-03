"""Collect the Tier-B (fine-tuned) outputs downloaded from Kaggle / Colab into the shared deliverables.

Input: <tierb>/pred_{train,trainval}_seed<k>.csv and <tierb>/checkpoints/{train,trainval}/seed<k>/
(finetune.py). Output:
  data/predictions/<name>.csv                 mean over seeds; dev rows from the train fits, test and
                                              split-none rows from the train+dev fits
  data/predictions/seeds/<name>_seed<k>.csv   per seed
  data/results/<name>_seeds.json              per-seed dev scores (kind "dev": no CV for Tier B)
  checkpoints/final/                          release folder: seed<k>/ (train+dev fits), lgbm/ (the 5
                                              train+dev LightGBM boosters for the residual base), config.json

Usage: uv run python -m patch2meta.models.text.collect [--tierb data/tierb] [--name text_B_modernbert_ft]
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from patch2meta.eval.load import PREDICTIONS, RESULTS
from patch2meta.models.lgbm.train import write_predictions
from patch2meta.models.text import data as D
from patch2meta.models.text.cv import SELECTION, fold_scores
from patch2meta.models.text.lgbm_base import BOOSTERS

FINAL = Path("checkpoints/final")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tierb", type=Path, default=Path("data/tierb"))
    ap.add_argument("--name", default=None, help="default: text_<design>_<encoder>_ft")
    ap.add_argument(
        "--no-release", action="store_true", help="skip checkpoints/final (e.g. for the QLoRA run)"
    )
    args = ap.parse_args()
    sel = json.loads(SELECTION.read_text())
    name = args.name or f"text_{sel['design']}_{sel['encoder']}_ft"

    df = D.load_frame()
    seeds = sorted({int(p.stem.rsplit("seed", 1)[1]) for p in args.tierb.glob("pred_train_seed*.csv")})
    if not seeds:
        raise SystemExit(f"no pred_train_seed*.csv in {args.tierb}")
    (PREDICTIONS / "seeds").mkdir(parents=True, exist_ok=True)
    per_seed, rows = [], []
    for s in seeds:
        parts = [
            pd.read_csv(args.tierb / f"pred_{fit}_seed{s}.csv", dtype={"patch": str})
            for fit in ("train", "trainval")
            if (args.tierb / f"pred_{fit}_seed{s}.csv").exists()
        ]
        out = pd.concat(parts, ignore_index=True)
        path = write_predictions(f"{name}_seed{s}", out, out["pred"].to_numpy())
        path.rename(PREDICTIONS / "seeds" / path.name)
        per_seed.append(out.set_index(["patch", "champion"])["pred"])
        dev = df.merge(out[out["fit"] == "train"][["patch", "champion", "pred"]], on=["patch", "champion"])
        dev_rows = (dev["split"] == "dev").to_numpy()
        rows.append({"seed": s, **fold_scores(dev, dev_rows, dev.loc[dev_rows, "pred"].to_numpy())})
        print(f"seed {s}: dev {rows[-1]}")
    mean = pd.concat(per_seed, axis=1).mean(axis=1).rename("pred").reset_index()
    print("wrote", write_predictions(name, mean, mean["pred"].to_numpy()))
    D.write_json(
        RESULTS / f"{name}_seeds.json",
        {
            "model": name,
            "tier": "B (fine-tuned encoder)",
            "kind": "dev (train fit, 2020-2024; no CV)",
            "seeds": rows,
            "selection": {k: sel[k] for k in ("design", "encoder", "w_changed", "lam")},
        },
    )

    trainval = args.tierb / "checkpoints" / "trainval"
    if trainval.exists() and not args.no_release:
        if FINAL.exists():
            shutil.rmtree(FINAL)
        FINAL.mkdir(parents=True)
        for d in sorted(trainval.glob("seed*")):
            shutil.copytree(d, FINAL / d.name)
        if sel["design"] == "B":
            shutil.copytree(BOOSTERS, FINAL / "lgbm")
        (FINAL / "config.json").write_text(
            json.dumps(
                {
                    "model": name,
                    "design": sel["design"],
                    "encoder": sel["encoder"],
                    "seeds": seeds,
                    "averaging": "mean over seed*/ for the text model; mean over lgbm/booster_seed*.txt for the base",
                    "cv_selection": sel["cv"],
                    "data": "changes.jsonl v5, pro data v2, ability_text (parquet), Fearless leak fix",
                },
                indent=2,
            )
        )
        print("release folder:", FINAL, sorted(p.name for p in FINAL.iterdir()))


if __name__ == "__main__":
    main()
