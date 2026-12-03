"""Export the demo site's data (web/public/data/): the JSON described in demo/contract.py.

Ships every 2025 dev and 2026 test pro patch with forecasts and actuals, plus later kept patches that have
forecasts but no label rows (26.22) as forecasts without actuals. Per-patch scores come from
patch2meta.eval.metrics and must reproduce the season means in data/results/ exactly, or the export stops.
Season scores, intervals and paired comparisons are copied from data/results/, never recomputed.

The 2026 test labels are read straight from data/private/labels_test.parquet, as demo/build.py --show-test
does: the single test run is done, and showing its rows is not another scoring run.

Usage: uv run python -m patch2meta.demo.export [--out web/public/data] [--check]
       --check writes nothing and fails when the committed files differ from a fresh export.
"""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from patch2meta.demo import contract as C
from patch2meta.demo.build import candidate_patches, lookup_table, riot_patches
from patch2meta.eval.load import LABELS, LABELS_TEST, PATCH_MAP, PREDICTIONS, RESULTS
from patch2meta.eval.metrics import PRED, label_variance, patch_spearman, patch_topk_precision
from patch2meta.eval.strata import BLOCK_LABELS, CHANGES, pick_labeller, read_jsonl
from patch2meta.models.lgbm.features import polarity
from patch2meta.pro.names import ALIASES

OUT = Path("web/public/data")
ICONS = Path("web/public/champions/index.json")
STATS = Path("data/processed/prepatch_stats.parquet")
SCORED_SPLITS = ("dev", "test")
KEYS = ["patch", "champion"]
SUBSETS = ("all", "changed", "unchanged")

MODELS = [
    C.ModelInfo(
        id="lightgbm_oof",
        label="LightGBM",
        inputs="parsed numbers and pre-patch stats, no prose",
        scale="delta",
        sparse=False,
        stage=True,
    ),
    C.ModelInfo(
        id="text_B_modernbert_ft",
        label="ModernBERT + numbers",
        inputs="fine-tuned on note prose, correcting LightGBM",
        scale="delta",
        sparse=False,
        stage=True,
    ),
    C.ModelInfo(
        id="text_qlora_qwen3_8b",
        label="Qwen3-8B QLoRA + numbers",
        inputs="QLoRA on note prose, correcting LightGBM",
        scale="delta",
        sparse=False,
        stage=True,
    ),
    C.ModelInfo(
        id="graph",
        label="LightGBM + graph",
        inputs="LightGBM spread over partners, counters and substitutes",
        scale="delta",
        sparse=False,
        stage=True,
    ),
    C.ModelInfo(
        id="llm_zeroshot",
        label="Zero-shot Qwen3-32B",
        inputs="notes and last patch's stats, no training",
        scale="delta",
        sparse=True,
        stage=True,
    ),
    C.ModelInfo(
        id="crowd",
        label="Reddit crowd",
        inputs="winner and loser calls in patch preview threads",
        scale="rank",
        sparse=True,
        stage=True,
    ),
    C.ModelInfo(
        id="mean_reversion",
        label="Mean reversion",
        inputs="minus last patch's presence",
        scale="rank",
        sparse=False,
        stage=True,
    ),
    C.ModelInfo(
        id="graph_text",
        label="LightGBM + graph + text edges",
        inputs="the graph stage with ability-text similarity edges",
        scale="delta",
        sparse=False,
        stage=False,
    ),
    C.ModelInfo(
        id="graph_only",
        label="Graph only",
        inputs="neighbours' LightGBM forecasts, no forecast of its own",
        scale="delta",
        sparse=False,
        stage=False,
    ),
    C.ModelInfo(
        id="last_delta",
        label="Last change continues",
        inputs="last patch's change in presence",
        scale="delta",
        sparse=False,
        stage=False,
    ),
    C.ModelInfo(
        id="no_change",
        label="No change",
        inputs="zero for every champion",
        scale="delta",
        sparse=True,
        stage=False,
    ),
]


def shown_prediction(value: float, sparse: bool) -> float | None:
    """The forecast as the site shows it: an exact 0 from a sparse model is no call, not 'no change'.

    Six decimals: at four, near-ties swap places and the site's top-10 lists drift from the models' own.
    """
    return None if sparse and value == 0 else round(float(value), 6)


def line_direction(attribute: str, rel_change: float | None) -> int:
    """1 when a number moved in the champion's favour, -1 against, 0 when there is no number.

    Uses LightGBM's own sign rule, so a shorter cooldown or a lower cost is a buff.
    """
    if rel_change is None or rel_change == 0 or not np.isfinite(rel_change):
        return 0
    return int(np.sign(rel_change)) * polarity(attribute)


def row_intent(intents: list[str | None]) -> str | None:
    """The shared intent of a champion's blocks, 'mixed' when they disagree (eval/strata.py's rule)."""
    stated = {i for i in intents if i}
    return stated.pop() if len(stated) == 1 else ("mixed" if stated else None)


def patch_scores(merged: pd.DataFrame) -> pd.DataFrame:
    """Per-patch scores of one model, on the rows eval.score_model scores: a finite prediction and not a
    newly drafted champion. Index: patch; a patch too small for a metric has NaN there."""
    df = merged[np.isfinite(merged[PRED].astype(float))]
    base = df[~df["new_champion"]]
    rise, fall = patch_topk_precision(base)
    return pd.DataFrame(
        {
            "rho_all": patch_spearman(base)[0],
            "rho_changed": patch_spearman(base[base["changed"]])[0],
            "rho_unchanged": patch_spearman(base[~base["changed"]])[0],
            "top10_rise": rise,
            "top10_fall": fall,
        }
    )


def check_parity(scores: pd.DataFrame, model: str, split: str) -> None:
    """The mean of the exported per-patch scores must equal the committed result for that split."""
    path = RESULTS / f"{model}_{split}.json"
    if not path.exists():
        return
    want = json.loads(path.read_text())["spearman"]
    for subset in SUBSETS:
        got = scores[f"rho_{subset}"].dropna()
        if len(got) != want[subset]["n_patches"] or abs(got.mean() - want[subset]["mean"]) > 1e-9:
            raise SystemExit(
                f"{model} {split} {subset}: export scores {got.mean():.6f} over {len(got)} patches, "
                f"{path} has {want[subset]['mean']:.6f} over {want[subset]['n_patches']}"
            )


def load_predictions() -> dict[str, pd.DataFrame]:
    return {m.id: pd.read_csv(PREDICTIONS / f"{m.id}.csv", dtype={"patch": str}) for m in MODELS}


def load_labels(pm: pd.DataFrame) -> pd.DataFrame:
    """Dev and test label rows with the sampling standard error of delta_presence."""
    labels = pd.concat([pd.read_parquet(LABELS), pd.read_parquet(LABELS_TEST)], ignore_index=True)
    info = pm.set_index("patch")
    labels["split"] = labels["patch"].map(info["split"])
    labels = labels[labels["split"].isin(SCORED_SPLITS)].reset_index(drop=True)
    prev_n = labels["prev_patch"].map(info["n_pro_games"])
    labels["se"] = np.sqrt(label_variance(labels, prev_n))
    return labels


def champion_blocks(riot: set[str], known: frozenset[str]) -> tuple[dict, dict]:
    """Gameplay blocks of the given Riot patches: champion blocks by (riot patch, canonical name), and
    the rest (items, runes, systems) by riot patch."""
    champs: dict[tuple[str, str], dict] = {}
    other: dict[str, list[dict]] = {}
    for line in CHANGES.read_text().splitlines():
        if not line.strip():
            continue
        b = json.loads(line)
        if b["patch"] not in riot or not b["gameplay"]:
            continue
        if b["kind"] != "champion":
            other.setdefault(b["patch"], []).append(b)
            continue
        name = b["name"] if b["name"] in known else ALIASES.get(b["name"])
        if name not in known:
            raise SystemExit(f"{b['block_id']}: {b['name']!r} is not a champion; add it to pro/names.py")
        champs[(b["patch"], name)] = b
    return champs, other


def summary() -> C.Summary:
    scores = []
    for m in MODELS:
        for split in SCORED_SPLITS:
            path = RESULTS / f"{m.id}_{split}.json"
            if not path.exists():
                continue
            r = json.loads(path.read_text())

            def stat(d: dict) -> C.Stat:
                ci = tuple(round(x, 5) for x in d["ci"]) if d["ci"] else None
                mean = None if d["mean"] is None else round(d["mean"], 5)
                return C.Stat(mean=mean, ci=ci, n_patches=d["n_patches"])

            scores.append(
                C.ModelScore(
                    model=m.id,
                    split=split,
                    rho_all=stat(r["spearman"]["all"]),
                    rho_changed=stat(r["spearman"]["changed"]),
                    rho_unchanged=stat(r["spearman"]["unchanged"]),
                    top10_rise=stat(r["top10_riser_precision"]),
                    top10_fall=stat(r["top10_faller_precision"]),
                    mae=stat(r["mae"]),
                    missing_rows=r["missing_rows"],
                )
            )
    known = {m.id for m in MODELS}
    comparisons = []
    for path in sorted(RESULTS.glob("compare_*.json")):
        hit = re.fullmatch(r"compare_(.+)_vs_(.+)_(all|changed|unchanged)_(dev|test)", path.stem)
        if not hit or not {hit[1], hit[2]} <= known:
            continue
        r = json.loads(path.read_text())
        comparisons.append(
            C.Comparison(
                a=hit[1],
                b=hit[2],
                subset=hit[3],
                split=hit[4],
                mean_difference=round(r["mean_difference"], 5),
                ci=tuple(round(x, 5) for x in r["ci"]),
                n_patches=r["n_patches"],
                share_a_better=round(r["share_patches_a_better"], 4),
            )
        )
    ceiling = json.loads((RESULTS / "noise_ceiling_dev.json").read_text())["mean"]
    return C.Summary(
        scores=scores,
        comparisons=comparisons,
        noise_ceiling_dev={s: round(ceiling[s], 4) for s in SUBSETS},
    )


def export(out: Path) -> None:
    read = {"dtype": {"patch": str, "prev_patch": str, "client_version": str}}
    pm_all = pd.read_csv(PATCH_MAP, **read)
    stats = pd.read_parquet(STATS)
    labels = load_labels(pm_all)
    preds = load_predictions()
    stage = [m for m in MODELS if m.stage]
    sparse = {m.id: m.sparse for m in MODELS}

    scores = {}
    for m in MODELS:
        merged = labels.merge(preds[m.id][[*KEYS, PRED]], on=KEYS, how="left")
        scores[m.id] = patch_scores(merged)
        for split in SCORED_SPLITS:
            in_split = scores[m.id].index.map(pm_all.set_index("patch")["split"]) == split
            check_parity(scores[m.id][in_split], m.id, split)

    covered = {m.id: set(preds[m.id]["patch"]) for m in stage}
    pro = candidate_patches(pm_all, set().union(*covered.values()))
    scored = set(labels["patch"])
    pro = pro[pro["patch"].isin(scored) | ((pro["split"] == "none") & pro["patch"].isin(set(stats["patch"])))]
    pro = pro.sort_values("release_date").reset_index(drop=True)

    known = frozenset(stats["champion"])
    blocks, other = champion_blocks({rp for r in pro.itertuples() for rp in riot_patches(r)}, known)
    block_labels = pick_labeller(read_jsonl(BLOCK_LABELS), None).set_index("block_id")["intent"].to_dict()
    icons = {c["name"]: C.ChampionInfo(**c) for c in json.loads(ICONS.read_text())}
    by_pred = {m.id: preds[m.id].set_index(KEYS)[PRED].to_dict() for m in stage}
    labels_by_patch = dict(tuple(labels.groupby("patch")))
    stats_by_patch = dict(tuple(stats.groupby("patch")))

    index, files, shown = [], {}, set()
    for p in pro.itertuples():
        riot = riot_patches(p)
        have = [m.id for m in stage if p.patch in covered[m.id]]
        is_scored = p.patch in scored
        st = stats_by_patch[p.patch].set_index("champion")
        frame = labels_by_patch[p.patch] if is_scored else stats_by_patch[p.patch]
        rows = []
        for r in frame.sort_values("champion").itertuples():
            own = [blocks[(rp, r.champion)] for rp in riot if (rp, r.champion) in blocks]
            if is_scored and bool(own) != bool(r.changed):
                raise SystemExit(f"{p.patch} {r.champion}: `changed` in the labels disagrees with the notes")
            notes = [
                C.NoteBlock(
                    riot=b["patch"],
                    rationale=b["rationale"],
                    intent=block_labels.get(b["block_id"]),
                    lines=[
                        C.NoteLine(
                            text=(f"{x['ability']}: " if x["ability"] else "") + x["raw"],
                            direction=line_direction(x["attribute"], x["rel_change"]),
                        )
                        for x in b["lines"]
                        if x["gameplay"]
                    ],
                )
                for b in own
            ]
            role = st["prev_main_role"].get(r.champion)
            rows.append(
                C.ChampionRow(
                    name=r.champion,
                    role=role if isinstance(role, str) else None,
                    changed=bool(own),
                    is_new=bool(is_scored and r.new_champion),
                    intent=row_intent([n.intent for n in notes]),
                    before=round(float(r.prev_presence), 4),
                    actual=(
                        C.Actual(
                            presence=round(float(r.presence), 4),
                            delta=round(float(r.delta_presence), 4),
                            se=round(float(r.se), 4),
                        )
                        if is_scored
                        else None
                    ),
                    pred={
                        m: shown_prediction(by_pred[m][(p.patch, r.champion)], sparse[m])
                        for m in have
                        if np.isfinite(by_pred[m].get((p.patch, r.champion), np.nan))
                    },
                    notes=notes,
                )
            )
        shown |= {r.name for r in rows}
        files[p.patch] = C.PatchFile(
            id=p.patch,
            status="scored" if is_scored else "forecast",
            champions=rows,
            system=[
                C.SystemChange(kind=b["kind"], name=b["name"], riot=rp)
                for rp in riot
                for b in other.get(rp, [])
            ],
        )
        index.append(
            C.PatchIndex(
                id=p.patch,
                prev=p.prev_patch,
                riot=riot,
                url=p.riot_url if isinstance(p.riot_url, str) else None,
                date=str(p.release_date),
                split=p.split,
                status=files[p.patch].status,
                games=int(p.n_pro_games),
                n_champions=len(rows),
                n_changed=sum(r.changed for r in rows),
                models=have,
                metrics={
                    m: C.PatchMetrics(
                        **{
                            k: None if pd.isna(v) else round(float(v), 4)
                            for k, v in scores[m].loc[p.patch].items()
                        }
                    )
                    for m in have
                    if p.patch in scores[m].index
                },
            )
        )

    missing = sorted(shown - set(icons))
    if missing:
        raise SystemExit(f"no portrait for {missing}: run python -m patch2meta.demo.icons")
    ids = {p.id for p in index}
    manifest = C.Manifest(
        default_patch=[p.id for p in index if p.status == "scored"][-1],
        models=MODELS,
        champions=[icons[name] for name in sorted(shown)],
        patches=index,
        lookup={k: tuple(v) for k, v in sorted(lookup_table(pm_all, pro).items()) if v[0] in ids},
    )

    (out / "patches").mkdir(parents=True, exist_ok=True)
    for stale in (out / "patches").glob("*.json"):
        stale.unlink()
    (out / "manifest.json").write_text(C.dump(manifest))
    (out / "summary.json").write_text(C.dump(summary()))
    for patch, f in files.items():
        (out / "patches" / f"{patch}.json").write_text(C.dump(f))
    size = sum(f.stat().st_size for f in out.rglob("*.json"))
    print(f"wrote {out}: {len(index)} patches, {len(shown)} champions, {size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="fail when the committed files are stale")
    args = ap.parse_args()
    if not args.check:
        export(args.out)
        return
    with tempfile.TemporaryDirectory() as tmp:
        export(Path(tmp))
        fresh = {p.relative_to(tmp): p.read_text() for p in Path(tmp).rglob("*.json")}
    committed = {p.relative_to(args.out): p.read_text() for p in args.out.rglob("*.json")}
    if fresh != committed:
        stale = sorted(str(k) for k in fresh.keys() | committed.keys() if fresh.get(k) != committed.get(k))
        sys.exit(f"{args.out} is stale ({', '.join(stale[:5])}): rerun python -m patch2meta.demo.export")
    print(f"{args.out} is current")


if __name__ == "__main__":
    main()
