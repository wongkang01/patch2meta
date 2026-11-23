"""Agreement between the human labels and one LLM run: accuracy, Cohen's kappa, per-label precision,
recall and F1 (human as reference), and confusion matrices. Rule-labelled blocks are left out, since the
LLM never saw them.

Usage: uv run python -m patch2meta.labels.agree --run claude-opus-5-5-v1
Writes data/labels/agreement_<run>.md and prints it.
"""

import argparse

import pandas as pd

from patch2meta.labels.blocks import LABELS, read_labels
from patch2meta.labels.human import HUMAN


def kappa(a: pd.Series, b: pd.Series) -> float:
    po = (a == b).mean()
    cats = set(a) | set(b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def per_label(h: pd.Series, m: pd.Series) -> pd.DataFrame:
    rows = []
    for c in sorted(set(h) | set(m)):
        tp = ((h == c) & (m == c)).sum()
        p = tp / (m == c).sum() if (m == c).any() else float("nan")
        r = tp / (h == c).sum() if (h == c).any() else float("nan")
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        rows.append(
            {
                "label": c,
                "human_n": int((h == c).sum()),
                "llm_n": int((m == c).sum()),
                "precision": p,
                "recall": r,
                "f1": f1,
            }
        )
    return pd.DataFrame(rows).set_index("label")


def report(df: pd.DataFrame, run: str) -> str:
    out = [f"# Block label agreement: human vs {run}", "", f"{len(df)} blocks labelled by both.", ""]
    for field in ("change_type", "intent"):
        h, m = df[f"{field}_h"], df[f"{field}_m"]
        out += [f"## {field}", "", f"Accuracy {(h == m).mean():.3f}, Cohen's kappa {kappa(h, m):.3f}.", ""]
        out += [per_label(h, m).to_markdown(floatfmt=("", ".0f", ".0f", ".2f", ".2f", ".2f")), ""]
        cm = pd.crosstab(h.rename("human"), m.rename("llm"))
        out += ["Confusion matrix (rows human, columns LLM):", "", cm.to_markdown(), ""]
    both = (df.change_type_h == df.change_type_m) & (df.intent_h == df.intent_m)
    out += [f"Both labels agree on {both.mean():.3f} of blocks.", ""]
    if df.confidence_m.notna().any():
        conf = (
            df.assign(both=both)
            .groupby(pd.cut(df.confidence_m, [0, 0.5, 0.7, 0.9, 1.0001]), observed=True)["both"]
            .agg(["mean", "size"])
        )
        out += ["Agreement by LLM confidence:", "", conf.to_markdown(floatfmt=".2f"), ""]
    dis = df[~both]
    if len(dis):
        out += ["## Disagreements", ""]
        out += [
            f"- `{r.block_id}`: human {r.change_type_h}/{r.intent_h}, LLM {r.change_type_m}/{r.intent_m}"
            for r in dis.itertuples()
        ]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="file stem in data/labels/, e.g. claude-opus-5-5-v1")
    args = ap.parse_args()

    human = pd.DataFrame([lab.model_dump(mode="json") for lab in read_labels(HUMAN)])
    model = pd.DataFrame([lab.model_dump(mode="json") for lab in read_labels(LABELS / f"{args.run}.jsonl")])
    if human.empty or model.empty:
        raise SystemExit("need both data/labels/human.jsonl and the run's labels")
    model = model[model.labeller != "rule"]
    df = human.merge(model, on="block_id", suffixes=("_h", "_m"))
    if df.empty:
        raise SystemExit("no block is labelled by both; run labels.llm --scope sample first")
    text = report(df, args.run)
    path = LABELS / f"agreement_{args.run}.md"
    path.write_text(text)
    print(text)
    print(f"written to {path}")


if __name__ == "__main__":
    main()
