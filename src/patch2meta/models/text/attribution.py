"""Leave-one-out attribution for changed champions (person 4 -> person 5's demo contract).

For each changed row, every gameplay line of its own change text is removed in turn and the model
re-predicts; weight = prediction(full) - prediction(without the line). A positive weight means the line
pushed the forecast up. Rationale sentences are removed the same way and reported separately (the demo
contract keys only on lines).

Removing a line changes the text, so the encoder runs again on every variant (MPS on a Mac, or a GPU).
Attribution uses one seed (`--seed`, default 0), not the seed average, to keep the cost down; say so when
reporting it.

Dev rows use the model fit on train (2020-2024); test and split-none rows (26.22, prospective) use the
train+dev fit. Model folders: <model-dir>/train/seed<k>/ and <model-dir>/trainval/seed<k>/.

Writes data/attribution/<name>.jsonl  {patch, champion, block_id, line, weight}   (demo.build --attribution)
   and data/attribution/<name>_sentences.jsonl  {patch, champion, block_id, sentence, text, weight}
Usage: uv run python -m patch2meta.models.text.attribution --model-dir data/tiera/text_B_deberta \
       --name text_B_deberta [--splits dev,test,none] [--seed 0]
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from patch2meta.models.text import data as D
from patch2meta.models.text.inputs import blocks_by_id, render_own, sentences
from patch2meta.models.text.load import load

OUT = Path("data/attribution")


def variants(row: pd.Series, blocks: dict) -> list[tuple[str, tuple, str]]:
    """(kind, key, own text) for the full text and every one-line / one-sentence removal."""
    own = [blocks[b] for b in json.loads(row["own_blocks"])]
    out = [("full", (), render_own(own))]
    for block_id, i in json.loads(row["own_lines"]):
        out.append(("line", (block_id, i), render_own(own, drop_lines=frozenset({(block_id, i)}))))
    for b in own:
        for k, _ in enumerate(sentences(b["rationale"])):
            out.append(
                (
                    "sentence",
                    (b["block_id"], k),
                    render_own(own, drop_sentences=frozenset({(b["block_id"], k)})),
                )
            )
    return out


def attribute(model, rows: pd.DataFrame, blocks: dict, seed: int) -> tuple[list[dict], list[dict]]:
    lines, sents = [], []
    t0 = time.time()
    for n, (_, row) in enumerate(rows.iterrows()):
        vs = variants(row, blocks)
        frame = pd.DataFrame([row] * len(vs)).reset_index(drop=True)
        frame["own"] = [v[2] for v in vs]
        pred = model.predict(frame, seed=seed)
        full = pred[0]
        for (kind, key, _), p in zip(vs[1:], pred[1:]):
            w = float(full - p)
            if kind == "line":
                lines.append(
                    {
                        "patch": row["patch"],
                        "champion": row["champion"],
                        "block_id": key[0],
                        "line": key[1],
                        "weight": w,
                    }
                )
            else:
                text = sentences(blocks[key[0]]["rationale"])[key[1]]
                sents.append(
                    {
                        "patch": row["patch"],
                        "champion": row["champion"],
                        "block_id": key[0],
                        "sentence": key[1],
                        "text": text,
                        "weight": w,
                    }
                )
        if n % 50 == 0:
            print(f"  {n}/{len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    return lines, sents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", default="dev,test,none", type=lambda s: s.split(","))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", help="only these keys, e.g. 26.22:Caitlyn,25.3:Jax (a case study)")
    args = ap.parse_args()

    df = D.load_frame()
    blocks = blocks_by_id()
    rows = df[df["has_own"] & df["split"].isin(args.splits)]
    if args.rows:
        keys = {tuple(k.split(":", 1)) for k in args.rows.split(",")}
        rows = rows[[(p, c) in keys for p, c in zip(rows["patch"], rows["champion"])]]
    all_lines, all_sents = [], []
    for fit, splits in (("train", {"dev"}), ("trainval", {"test", "none"})):
        part = rows[rows["split"].isin(splits)]
        if part.empty:
            continue
        model = load(args.model_dir / fit)
        print(f"{fit} model: {len(part)} changed rows", flush=True)
        lines, sents = attribute(model, part, blocks, args.seed)
        all_lines += lines
        all_sents += sents
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "_case" if args.rows else ""
    for path, recs in (
        (OUT / f"{args.name}{suffix}.jsonl", all_lines),
        (OUT / f"{args.name}{suffix}_sentences.jsonl", all_sents),
    ):
        path.write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(f"wrote {path}: {len(recs)} rows")


if __name__ == "__main__":
    main()
