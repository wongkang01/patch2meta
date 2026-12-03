"""Contamination study (RQ4/H4, docs/analysis-plan.md §6): does an LLM forecast better on patches it may have
seen in training?

For one model it reads three arms, all over every kept pro patch:
  notes   data/predictions/zs_<name>_notes.csv     zero-shot with the patch notes
  anon    data/predictions/zs_<name>_anon.csv      the same with champion and ability names scrubbed
  recall  data/contamination/recall_<name>.csv     closed-book presence recall, no notes
and compares patches whose cut is on or before --cutoff (the model may have seen their outcomes) with patches
after it. Every arm is scored per patch with the eval code (Spearman over all champions):
  notes gap   Spearman(notes) - Spearman(reference), reference = a non-LLM baseline (--reference); taking
              the difference per patch removes the Standard -> Fearless era change, which moves both
  anon drop   Spearman(notes) - Spearman(anon): how much the score relies on knowing who the champions are
  recall      Spearman(recalled presence, actual presence on P), against Spearman(presence on P', presence
              on P), what knowing only the previous patch gives
Contamination shows as a larger value before the cutoff than after it; each is reported with a 95% interval
from resampling patches in both groups. Only train and dev patches are scored: test waits for the single run.

Usage: uv run python -m patch2meta.baselines.contamination --name qwen3-32b --cutoff 2025-04-29
       [--reference mean_reversion]
Writes data/contamination/report_<name>.md and per_patch_<name>.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from patch2meta.eval.load import PATCH_MAP, PREDICTIONS, join, load_labels, load_predictions
from patch2meta.eval.metrics import patch_spearman

OUT_DIR = Path("data/contamination")
N_BOOT, SEED = 2000, 0


def per_patch(labels: pd.DataFrame, file: Path) -> pd.Series:
    merged, _ = join(labels, load_predictions(file))
    merged = merged.dropna(subset=["pred_delta_presence"])
    return patch_spearman(merged)[0]


def recall_per_patch(labels: pd.DataFrame, file: Path) -> pd.DataFrame:
    rec = pd.read_csv(file, dtype={"patch": str, "champion": str})
    m = labels.merge(rec, on=["patch", "champion"], how="inner")
    rows = {}
    for patch, d in m.groupby("patch"):
        if len(d) < 3 or d.recalled_presence.nunique() < 2:
            continue
        rows[patch] = {
            "recall": float(spearmanr(d.recalled_presence, d.presence).statistic),
            "persistence": float(spearmanr(d.prev_presence, d.presence).statistic),
            "recall_coverage": len(d) / int((labels.patch == patch).sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def pre_post(values: pd.Series, post: pd.Series) -> dict:
    """Mean before and after the cutoff and the difference (pre - post), each with a 95% interval from
    resampling patches within each group."""
    v = values.dropna()
    a, b = v[~post.reindex(v.index)].to_numpy(), v[post.reindex(v.index)].to_numpy()
    rng = np.random.default_rng(SEED)

    def boot(x):
        return x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(axis=1)

    out = {"pre": a.mean() if len(a) else np.nan, "post": b.mean() if len(b) else np.nan}
    out.update(n_pre=len(a), n_post=len(b), diff=out["pre"] - out["post"])
    if len(a) > 1 and len(b) > 1:
        ba, bb = boot(a), boot(b)
        out.update(
            pre_ci=np.percentile(ba, [2.5, 97.5]),
            post_ci=np.percentile(bb, [2.5, 97.5]),
            diff_ci=np.percentile(ba - bb, [2.5, 97.5]),
        )
    return out


def fmt(r: dict) -> str:
    def ci(k):
        return f" [{r[k][0]:+.3f}, {r[k][1]:+.3f}]" if k in r else ""

    return (
        f"| {r['pre']:+.3f}{ci('pre_ci')} (n={r['n_pre']}) | {r['post']:+.3f}{ci('post_ci')} (n={r['n_post']}) "
        f"| {r['diff']:+.3f}{ci('diff_ci')} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="model run name, e.g. qwen3-32b")
    ap.add_argument(
        "--cutoff", required=True, help="the model's training cutoff (or release date), YYYY-MM-DD"
    )
    ap.add_argument("--reference", default="mean_reversion", help="non-LLM baseline in data/predictions/")
    args = ap.parse_args()

    labels = load_labels(["train", "dev"])
    pm = pd.read_csv(PATCH_MAP, dtype={"patch": str}).set_index("patch")
    post = pd.to_datetime(pm["cut"]) > pd.Timestamp(args.cutoff)

    table = pd.DataFrame(
        {
            "notes": per_patch(labels, PREDICTIONS / f"zs_{args.name}_notes.csv"),
            "reference": per_patch(labels, PREDICTIONS / f"{args.reference}.csv"),
        }
    )
    anon = PREDICTIONS / f"zs_{args.name}_anon.csv"
    if anon.exists():
        table["anon"] = per_patch(labels, anon)
    recall = OUT_DIR / f"recall_{args.name}.csv"
    if recall.exists():
        table = table.join(recall_per_patch(labels, recall))
    table["notes_gap"] = table["notes"] - table["reference"]
    if "anon" in table:
        table["anon_gap"] = table["anon"] - table["reference"]
        table["anon_drop"] = table["notes"] - table["anon"]
    if "recall" in table:
        table["recall_excess"] = table["recall"] - table["persistence"]
    table["split"] = pm["split"].reindex(table.index)
    table["post_cutoff"] = post.reindex(table.index)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / f"per_patch_{args.name}.csv", index_label="patch")

    rows = [
        ("notes: Spearman", "notes"),
        (f"reference ({args.reference}): Spearman", "reference"),
        ("**notes gap** (notes - reference)", "notes_gap"),
        ("anon: Spearman", "anon"),
        ("anon gap (anon - reference)", "anon_gap"),
        ("**anon drop** (notes - anon)", "anon_drop"),
        ("recall: Spearman(recalled, actual presence)", "recall"),
        ("persistence: Spearman(presence on P', on P)", "persistence"),
        ("**recall excess** (recall - persistence)", "recall_excess"),
    ]
    lines = [
        f"# Contamination study: {args.name}",
        "",
        (
            f"Cutoff {args.cutoff}; train and dev patches only (test is scored once, after the freeze). "
            "Per-patch Spearman over all champions, averaged over patches; 95% intervals from resampling patches."
        ),
        "Contamination shows as a bold row larger before the cutoff than after it.",
        "",
        "| measure | before cutoff | after cutoff | before - after |",
        "|---|---|---|---|",
    ]
    for label, col in rows:
        if col in table:
            lines.append(f"| {label} " + fmt(pre_post(table[col], table["post_cutoff"])))
    if "recall_coverage" in table:
        lines += [
            "",
            f"Recall probe: the model named {table.recall_coverage.mean():.0%} of champions on average.",
        ]
    report = OUT_DIR / f"report_{args.name}.md"
    report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {report} and per_patch_{args.name}.csv")


if __name__ == "__main__":
    main()
