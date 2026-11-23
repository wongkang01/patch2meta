"""Build the patch-day demo: one self-contained HTML page that replays any pro patch from 2019 on.

For each kept pro patch: champions expected to rise and fall (with intervals when the predictions file has
pred_lo / pred_hi columns), the note lines behind each call, and what teams actually drafted.

Predictions: --predictions data/predictions/<model>.csv (Prediction rows, optional pred_lo, pred_hi).
Without it the page uses FAKE predictions made from the notes and pre-patch statistics, clearly marked,
so the page can be built before the model freeze.
Attribution (optional, from person 4): --attribution a JSONL with rows
  {"patch": "14.2", "champion": "Jax", "block_id": "14.2:champion:Jax", "line": 3, "weight": 0.41}
where `line` indexes ChangeBlock.lines; the page highlights the lines with the largest weights.
Actual Δpresence comes from labels.parquet; 2026 test patches show actuals only with --show-test (after the
freeze), read from data/private/labels_test.parquet.

Usage: uv run python -m patch2meta.demo.build [--predictions ...] [--pro-dir data/processed]
       [--out data/demo/index.html]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from patch2meta.labels.blocks import load_blocks

TEMPLATE = Path(__file__).with_name("template.html")


def fake_predictions(stats: pd.DataFrame, blocks_by_patch: dict, pm: pd.DataFrame) -> pd.DataFrame:
    """Placeholder forecasts: the mean direction of a champion's numeric changes, scaled by its presence,
    plus regression of last patch's change. Deterministic, and not a model: only for laying out the page."""
    rng = np.random.default_rng(0)
    riot_of = {
        r.patch: (
            r.riot_patches_since_prev.split(";") if isinstance(r.riot_patches_since_prev, str) else [r.patch]
        )
        for r in pm.itertuples()
    }
    direction = {}
    for patch, riot in riot_of.items():
        for rp in riot:
            for b in blocks_by_patch.get(rp, []):
                if b.kind == "champion" and b.gameplay:
                    rc = [x.rel_change for x in b.lines if x.rel_change is not None and x.gameplay]
                    direction[(patch, b.name)] = float(np.tanh(np.mean(rc) * 5)) if rc else 0.0
    out = stats[["patch", "champion", "prev_presence", "prev_delta_1"]].copy()
    d = np.array([direction.get((p, c), 0.0) for p, c in zip(out.patch, out.champion, strict=True)])
    base = -0.3 * out.prev_delta_1.fillna(0).to_numpy()
    out["pred_delta_presence"] = (
        base + d * (0.04 + 0.15 * out.prev_presence.to_numpy()) + rng.normal(0, 0.01, len(out))
    )
    width = 0.03 + 0.1 * out.prev_presence.to_numpy() + 0.03 * np.abs(d)
    out["pred_lo"] = out.pred_delta_presence - width
    out["pred_hi"] = out.pred_delta_presence + width
    return out[["patch", "champion", "pred_delta_presence", "pred_lo", "pred_hi"]]


def notes(blocks: list, weights: dict) -> list[dict]:
    """A champion's gameplay lines per block, with attribution weights where given."""
    out = []
    for b in blocks:
        lines = [
            {"t": (f"{x.ability}: " if x.ability else "") + x.raw, "w": weights.get((b.block_id, i))}
            for i, x in enumerate(b.lines)
            if x.gameplay
        ]
        out.append({"patch": b.patch, "rationale": b.rationale, "lines": lines})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--attribution", type=Path)
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--show-test", action="store_true", help="show 2026 test actuals (only after the freeze)")
    ap.add_argument("--out", type=Path, default=Path("data/demo/index.html"))
    args = ap.parse_args()

    read = {"dtype": {"patch": str, "prev_patch": str}}
    pm = pd.read_csv(args.pro_dir / "patch_map.csv", **read)
    pm = pm[pm.kept & pm.prev_patch.notna()]
    stats = pd.read_parquet(args.pro_dir / "prepatch_stats.parquet")
    labels = pd.read_parquet(args.pro_dir / "labels.parquet")
    test_path = Path("data/private/labels_test.parquet")
    if args.show_test and test_path.exists():
        labels = pd.concat([labels, pd.read_parquet(test_path)])
    actual = {(r.patch, r.champion): r.delta_presence for r in labels.itertuples()}
    actual_patches = set(labels.patch)

    blocks = load_blocks()
    by_patch: dict[str, list] = {}
    for b in blocks:
        by_patch.setdefault(b.patch, []).append(b)

    if args.predictions:
        preds = pd.read_csv(args.predictions, dtype={"patch": str})
        model = str(preds.model.iloc[0])
    else:
        preds = fake_predictions(stats, by_patch, pm)
        model = "FAKE"
    for col in ("pred_lo", "pred_hi"):
        if col not in preds:
            preds[col] = np.nan
    preds = preds.merge(
        stats[["patch", "champion", "prev_presence", "prev_main_role"]], on=["patch", "champion"], how="left"
    )

    attr: dict[tuple[str, str], dict[tuple[str, int], float]] = {}
    if args.attribution:
        for row in map(json.loads, args.attribution.read_text().splitlines()):
            attr.setdefault((row["patch"], row["champion"]), {})[(row["block_id"], row["line"])] = row[
                "weight"
            ]

    patches = []
    for p in pm.sort_values("release_date").itertuples():
        pp = preds[preds.patch == p.patch]
        if pp.empty:
            continue
        riot = (
            p.riot_patches_since_prev.split(";") if isinstance(p.riot_patches_since_prev, str) else [p.patch]
        )
        champ_blocks: dict[str, list] = {}
        other = []
        for rp in riot:
            for b in by_patch.get(rp, []):
                if not b.gameplay:
                    continue
                if b.kind == "champion":
                    champ_blocks.setdefault(b.name, []).append(b)
                else:
                    other.append({"kind": b.kind, "name": b.name, "patch": b.patch})

        has_actual = p.patch in actual_patches
        champs = []
        for r in pp.itertuples():
            a = actual.get((p.patch, r.champion)) if has_actual else None
            champs.append(
                {
                    "c": r.champion,
                    "role": r.prev_main_role if isinstance(r.prev_main_role, str) else "",
                    "prev": round(float(r.prev_presence), 4) if pd.notna(r.prev_presence) else None,
                    "pred": round(float(r.pred_delta_presence), 4),
                    "lo": round(float(r.pred_lo), 4) if pd.notna(r.pred_lo) else None,
                    "hi": round(float(r.pred_hi), 4) if pd.notna(r.pred_hi) else None,
                    "act": round(float(a), 4) if a is not None and pd.notna(a) else None,
                    "notes": notes(champ_blocks.get(r.champion, []), attr.get((p.patch, r.champion), {})),
                }
            )
        patches.append(
            {
                "patch": p.patch,
                "prev": p.prev_patch,
                "riot": riot,
                "split": p.split,
                "date": str(p.release_date),
                "games": int(p.n_pro_games),
                "champs": champs,
                "other": other,
            }
        )

    data = {"model": model, "patches": patches}
    html = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html)
    print(f"wrote {args.out} ({len(patches)} patches, {len(html) / 1e6:.1f} MB, predictions: {model})")


if __name__ == "__main__":
    main()
