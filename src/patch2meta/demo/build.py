"""Build the patch-day demo: one self-contained HTML page that replays any pro patch from 2019 on, served on
GitHub Pages (.github/workflows/pages.yml).

For each pro patch with predictions: champions expected to rise and fall (with intervals when a predictions
file has pred_lo / pred_hi columns), the note lines behind each call, and what teams actually drafted.
Several prediction files can be loaded; the page picks one model to rank by and can show a second one beside
it (e.g. the text model against LightGBM). Patches with pre-patch statistics but no pro games yet are shown
as forecasts; 2026 test patches show actuals only with --show-test (after the freeze).

Look-up: a patch number (pro patch, or any Riot patch it covers) or a Riot patch-notes URL. A Riot patch that
pro play skipped maps to the pro patch whose notes include it.

Predictions: --predictions [label=]path, repeatable (Prediction rows, optional pred_lo, pred_hi); the label
defaults to the file's model column. At least one is required: placeholder forecasts made from the notes need
--fake, and such a build is marked on the page and must never be shared.
Attribution (optional, from person 4): --attribution a JSONL with rows
  {"patch": "14.2", "champion": "Jax", "block_id": "14.2:champion:Jax", "line": 3, "weight": 0.41}
where `line` indexes ChangeBlock.lines; the page highlights the lines with the largest weights for the model
named by --attribution-model (default: the first predictions file).

Usage: uv run python -m patch2meta.demo.build --predictions data/processed/llm_zeroshot.csv
       [--predictions ...] [--attribution ...] [--pro-dir data/processed] [--out data/demo/index.html]
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from patch2meta.labels.blocks import load_blocks

TEMPLATE = Path(__file__).with_name("template.html")

# Shown under the model picker; any other model is listed by its name only.
DESCRIPTIONS = {
    "llm_zeroshot": "Zero-shot LLM (Qwen3-32B) given the notes and last patch's stats; only patches after its "
    "training cutoff",
    "crowd": "Reddit preview-thread calls (winners minus losers); the scale is arbitrary, only the order counts",
    "lightgbm_oof": "LightGBM on parsed numbers and pre-patch stats, no prose (out-of-fold)",
    "lightgbm": "LightGBM on parsed numbers and pre-patch stats, no prose",
    "FAKE": "Placeholder numbers built from the notes, not a model",
}
# Scores that only rank champions within a patch; the page scales them to the axis instead of reading them as
# a change in presence.
RANK_ONLY = {"crowd"}


def fake_predictions(stats: pd.DataFrame, blocks_by_patch: dict, pm: pd.DataFrame) -> pd.DataFrame:
    """Placeholder forecasts: the mean direction of a champion's numeric changes, scaled by its presence,
    plus regression of last patch's change. Deterministic, and not a model: only for laying out the page."""
    rng = np.random.default_rng(0)
    direction = {}
    for r in pm.itertuples():
        for rp in riot_patches(r):
            for b in blocks_by_patch.get(rp, []):
                if b.kind == "champion" and b.gameplay:
                    rc = [x.rel_change for x in b.lines if x.rel_change is not None and x.gameplay]
                    direction[(r.patch, b.name)] = float(np.tanh(np.mean(rc) * 5)) if rc else 0.0
    out = stats[["patch", "champion", "prev_presence", "prev_delta_1"]].copy()
    d = np.array([direction.get((p, c), 0.0) for p, c in zip(out.patch, out.champion, strict=True)])
    base = -0.3 * out.prev_delta_1.fillna(0).to_numpy()
    out["pred_delta_presence"] = (
        base + d * (0.04 + 0.15 * out.prev_presence.to_numpy()) + rng.normal(0, 0.01, len(out))
    )
    width = 0.03 + 0.1 * out.prev_presence.to_numpy() + 0.03 * np.abs(d)
    out["pred_lo"] = out.pred_delta_presence - width
    out["pred_hi"] = out.pred_delta_presence + width
    out["model"] = "FAKE"
    return out[["model", "patch", "champion", "pred_delta_presence", "pred_lo", "pred_hi"]]


def riot_patches(row) -> list[str]:
    s = row.riot_patches_since_prev
    return s.split(";") if isinstance(s, str) else [row.patch]


def url_key(url: str) -> str:
    """The last path segment of a Riot patch-notes URL, so locale, host and trailing slashes don't matter."""
    return re.sub(r"[?#].*$", "", url.strip().lower()).rstrip("/").rsplit("/", 1)[-1]


def lookup_table(pm_all: pd.DataFrame, pro: pd.DataFrame) -> dict[str, list[str]]:
    """Maps patch numbers, client versions and Riot URL slugs to [pro_patch, riot_patch]."""
    covers = {}
    for r in pro.itertuples():
        for rp in riot_patches(r):
            covers[rp] = r.patch
    out: dict[str, list[str]] = {}
    for r in pm_all.itertuples():
        target = covers.get(r.patch)
        if target is None:
            continue
        pair = [target, r.patch]
        out[r.patch.lower()] = pair
        if isinstance(r.client_version, str):
            out.setdefault(r.client_version.lower(), pair)
        if isinstance(r.riot_url, str):
            out[url_key(r.riot_url)] = pair
    return out


def candidate_patches(pm_all: pd.DataFrame, predicted: set[str]) -> pd.DataFrame:
    """Kept pro patches with a previous patch, plus prospective unkept patches present in predictions."""
    ordered = pm_all.sort_values("release_date").reset_index(drop=True)
    rows = []
    last_kept: str | None = None
    since_kept: list[str] = []
    for r in ordered.itertuples():
        if r.kept:
            if pd.notna(r.prev_patch):
                rows.append(r._asdict())
            last_kept = r.patch
            since_kept = []
        else:
            since_kept.append(r.patch)
            if last_kept is not None and r.patch in predicted:
                d = r._asdict()
                d["prev_patch"] = last_kept
                d["riot_patches_since_prev"] = ";".join(since_kept)
                rows.append(d)
    if not rows:
        return ordered.iloc[0:0].copy()
    return pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")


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


def load_predictions(specs: list[str]) -> dict[str, dict[tuple[str, str], list]]:
    out = {}
    for spec in specs:
        label, _, path = spec.rpartition("=")
        df = pd.read_csv(path, dtype={"patch": str, "champion": str})
        label = label or str(df.model.iloc[0])
        if label in out:
            raise SystemExit(f"two prediction files are called {label}; name one with label=path")
        for col in ("pred_lo", "pred_hi"):
            if col not in df:
                df[col] = np.nan
        df = df.dropna(subset=["pred_delta_presence"])
        out[label] = {
            (r.patch, r.champion): [r4(r.pred_delta_presence), r4(r.pred_lo), r4(r.pred_hi)]
            for r in df.itertuples()
        }
    return out


def r4(x) -> float | None:
    return round(float(x), 4) if x is not None and pd.notna(x) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", action="append", default=[], metavar="[LABEL=]PATH")
    ap.add_argument(
        "--fake", action="store_true", help="add placeholder predictions (never share this build)"
    )
    ap.add_argument("--attribution", type=Path)
    ap.add_argument(
        "--attribution-model", help="model the attribution weights belong to (default: the first)"
    )
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--show-test", action="store_true", help="show 2026 test actuals (only after the freeze)")
    ap.add_argument("--out", type=Path, default=Path("data/demo/index.html"))
    args = ap.parse_args()
    if not args.predictions and not args.fake:
        ap.error("give at least one --predictions file (or --fake for a layout-only build)")

    read = {"dtype": {"patch": str, "prev_patch": str, "client_version": str}}
    pm_all = pd.read_csv(args.pro_dir / "patch_map.csv", **read)
    kept_pro = pm_all[pm_all.kept & pm_all.prev_patch.notna()]
    stats = pd.read_parquet(args.pro_dir / "prepatch_stats.parquet")
    labels = pd.read_parquet(args.pro_dir / "labels.parquet")
    test_path = Path("data/private/labels_test.parquet")
    if args.show_test and test_path.exists():
        labels = pd.concat([labels, pd.read_parquet(test_path)])
    actual = {(r.patch, r.champion): r.delta_presence for r in labels.itertuples()}
    actual_patches = set(labels.patch)

    by_patch: dict[str, list] = {}
    for b in load_blocks():
        by_patch.setdefault(b.patch, []).append(b)

    models = load_predictions(args.predictions)
    if args.fake:
        fake = fake_predictions(stats, by_patch, kept_pro)
        models["FAKE"] = {
            (r.patch, r.champion): [r4(r.pred_delta_presence), r4(r.pred_lo), r4(r.pred_hi)]
            for r in fake.itertuples()
        }
    attr_model = args.attribution_model or next(iter(models))
    attr: dict[tuple[str, str], dict[tuple[str, int], float]] = {}
    if args.attribution:
        for row in map(json.loads, args.attribution.read_text().splitlines()):
            key = (row["patch"], row["champion"])
            attr.setdefault(key, {})[(row["block_id"], row["line"])] = row["weight"]

    covered = {name: {p for p, _ in preds} for name, preds in models.items()}
    all_predicted = set().union(*covered.values()) if covered else set()
    pro = candidate_patches(pm_all, all_predicted)
    stats_by_patch = dict(tuple(stats.groupby("patch")))
    patches = []
    for p in pro.sort_values("release_date").itertuples():
        have = [m for m in models if p.patch in covered[m]]
        if not have:
            continue
        riot = riot_patches(p)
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
        if p.patch in stats_by_patch:
            stat_rows = [
                (s.champion, s.prev_main_role if isinstance(s.prev_main_role, str) else "", s.prev_presence)
                for s in stats_by_patch[p.patch].itertuples()
            ]
        else:
            pred_champs = sorted({c for m in have for pp, c in models[m] if pp == p.patch})
            stat_rows = [(c, "", None) for c in pred_champs]
        for champ, role, prev_pres in stat_rows:
            key = (p.patch, champ)
            preds = {m: models[m][key] for m in have if key in models[m]}
            if not preds:
                continue
            a = actual.get(key) if has_actual else None
            weights = attr.get(key, {})
            champs.append(
                {
                    "c": champ,
                    "role": role,
                    "prev": r4(prev_pres),
                    "act": r4(a),
                    "p": preds,
                    "notes": notes(champ_blocks.get(champ, []), weights),
                }
            )
        status = "test" if p.split == "test" and not has_actual else "scored" if has_actual else "forecast"
        patches.append(
            {
                "patch": p.patch,
                "prev": p.prev_patch,
                "riot": riot,
                "url": p.riot_url if isinstance(p.riot_url, str) else None,
                "split": p.split,
                "status": status,
                "date": str(p.release_date),
                "games": int(p.n_pro_games),
                "models": have,
                "champs": champs,
                "other": other,
            }
        )

    shown = {p["patch"] for p in patches}
    data = {
        "models": [{"name": m, "desc": DESCRIPTIONS.get(m, ""), "rank": m in RANK_ONLY} for m in models],
        "attribution": attr_model if attr else None,
        "fake": args.fake,
        "patches": patches,
        "lookup": {k: v for k, v in lookup_table(pm_all, pro).items() if v[0] in shown},
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*DATA*/null", payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html)
    print(
        f"wrote {args.out} ({len(patches)} patches, {len(html) / 1e6:.1f} MB, models: {', '.join(models)})"
        + ("  [FAKE predictions: do not share]" if args.fake else "")
    )


if __name__ == "__main__":
    main()
