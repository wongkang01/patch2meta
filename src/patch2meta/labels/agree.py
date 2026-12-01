"""Agreement between two sets of block labels (human vs LLM, or human vs human): accuracy, Cohen's kappa,
per-label precision, recall and F1 (reference as rows), and confusion matrices. Rule-labelled blocks are
left out.

Usage:
  uv run python -m patch2meta.labels.agree --run claude-opus-5-5-v1
  uv run python -m patch2meta.labels.agree --ref data/processed/human_labels.jsonl --other data/labels/human_p1.jsonl
Writes data/labels/agreement_<name>.md and prints it.
"""

import argparse
from pathlib import Path

import pandas as pd

from patch2meta.labels.blocks import LABELS, read_labels
from patch2meta.labels.human import HUMAN

DEFAULT_REF = Path("data/processed/human_labels.jsonl")


def kappa(a: pd.Series, b: pd.Series) -> float:
    po = (a == b).mean()
    cats = set(a) | set(b)
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def per_label(h: pd.Series, m: pd.Series, ref_name: str = "ref", other_name: str = "other") -> pd.DataFrame:
    rows = []
    for c in sorted(set(h) | set(m)):
        tp = ((h == c) & (m == c)).sum()
        p = tp / (m == c).sum() if (m == c).any() else float("nan")
        r = tp / (h == c).sum() if (h == c).any() else float("nan")
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        rows.append(
            {
                "label": c,
                f"{ref_name}_n": int((h == c).sum()),
                f"{other_name}_n": int((m == c).sum()),
                "precision": p,
                "recall": r,
                "f1": f1,
            }
        )
    return pd.DataFrame(rows).set_index("label")


def report(df: pd.DataFrame, ref_name: str, other_name: str) -> str:
    out = [
        f"# Block label agreement: {ref_name} vs {other_name}",
        "",
        f"{len(df)} blocks labelled by both.",
        "",
    ]
    for field in ("change_type", "intent"):
        h, m = df[f"{field}_h"], df[f"{field}_m"]
        out += [f"## {field}", "", f"Accuracy {(h == m).mean():.3f}, Cohen's kappa {kappa(h, m):.3f}.", ""]
        out += [
            per_label(h, m, ref_name, other_name).to_markdown(
                floatfmt=("", ".0f", ".0f", ".2f", ".2f", ".2f")
            ),
            "",
        ]
        cm = pd.crosstab(h.rename(ref_name), m.rename(other_name))
        out += [f"Confusion matrix (rows {ref_name}, columns {other_name}):", "", cm.to_markdown(), ""]
    both = (df.change_type_h == df.change_type_m) & (df.intent_h == df.intent_m)
    out += [f"Both labels agree on {both.mean():.3f} of blocks.", ""]
    if df.confidence_m.notna().any():
        conf = (
            df.assign(both=both)
            .groupby(pd.cut(df.confidence_m, [0, 0.5, 0.7, 0.9, 1.0001]), observed=True)["both"]
            .agg(["mean", "size"])
        )
        out += [f"Agreement by {other_name} confidence:", "", conf.to_markdown(floatfmt=".2f"), ""]
    dis = df[~both]
    if len(dis):
        out += ["## Disagreements", ""]
        out += [
            f"- `{r.block_id}`: {ref_name} {r.change_type_h}/{r.intent_h}, "
            f"{other_name} {r.change_type_m}/{r.intent_m}"
            for r in dis.itertuples()
        ]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="LLM file stem in data/labels/, e.g. claude-opus-5-5-v1")
    ap.add_argument(
        "--ref", type=Path, help="reference JSONL (default: data/labels/human.jsonl or human_labels.jsonl)"
    )
    ap.add_argument(
        "--other", type=Path, help="second JSONL to compare against --ref (e.g. second human annotator)"
    )
    args = ap.parse_args()

    if not args.run and not args.other:
        ap.error("pass either --run <stem> or --other <path>")
    ref_path = args.ref or (HUMAN if HUMAN.exists() else DEFAULT_REF)
    other_path = args.other or (LABELS / f"{args.run}.jsonl")
    ref_name = ref_path.stem
    other_name = args.run or other_path.stem

    human = pd.DataFrame([lab.model_dump(mode="json") for lab in read_labels(ref_path)])
    model = pd.DataFrame([lab.model_dump(mode="json") for lab in read_labels(other_path)])
    if human.empty or model.empty:
        raise SystemExit(f"need both {ref_path} and {other_path}")
    human = human[human.labeller != "rule"]
    model = model[model.labeller != "rule"]
    df = human.merge(model, on="block_id", suffixes=("_h", "_m"))
    if df.empty:
        raise SystemExit("no block is labelled by both files")
    text = report(df, ref_name, other_name)
    LABELS.mkdir(parents=True, exist_ok=True)
    path = LABELS / f"agreement_{ref_name}_vs_{other_name}.md"
    path.write_text(text)
    print(text)
    print(f"written to {path}")


if __name__ == "__main__":
    main()
