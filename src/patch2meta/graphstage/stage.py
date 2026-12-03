"""Stage 2 graph for unchanged champions (RQ2, H2). The method is fixed in docs/graph-stage.md.

For a champion c on forecast patch P and a relation r (partner, counter, substitute, and text in the
`_text` models), the neighbour signal is built from the base model's predicted shifts of c's neighbours:

  sum  (main model, as in the proposal)   S_r(c) = Σ_n share(c, n) · pred(n)
  mean (secondary model)                  S_r(c) = Σ_n share(c, n) · pred(n) / Σ_n share(c, n)

One weight β_r per relation is fitted by least squares on unchanged, non-new champions of the fit
patches, after subtracting each patch's mean (the metrics rank within a patch). Models:

  graph_only   Σ β_r S_r(c) + a                     neighbours alone, for every row
  graph        base(c) + Σ β_r S_r(c) + a           unchanged rows; changed rows keep base(c)
  graph_text   as graph, plus the text relation

This module reads labels.parquet (train and dev) only. It never reads the 2026 test labels.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from patch2meta.pro.patches import patch_key

PROCESSED = Path("data/processed")
PREDICTIONS = Path("data/predictions")
LABELS = PROCESSED / "labels.parquet"
PREPATCH = PROCESSED / "prepatch_stats.parquet"
PATCH_MAP = PROCESSED / "patch_map.csv"
GRAPH = PROCESSED / "relation_graph.parquet"
ABILITY_TEXT = PROCESSED / "ability_text.parquet"

BASE_MODEL = "lightgbm_oof"
GAME_RELATIONS = ("partner", "counter", "substitute")
TEXT_RELATION = "text"
TEXT_K = 10
SLOTS = ("P", "Q", "W", "E", "R")
KEYS = ["patch", "champion"]
HOWS = {"sum": "", "mean": "_mean"}  # main model and secondary model, by file-name suffix


def load_keys() -> pd.DataFrame:
    """Every forecast row (patch, prev_patch, champion) with its split."""
    keys = pd.read_parquet(PREPATCH, columns=["patch", "prev_patch", "champion"])
    pm = pd.read_csv(PATCH_MAP, dtype={"patch": str})
    keys["split"] = keys["patch"].map(pm.set_index("patch")["split"])
    return keys


def load_base(name: str = BASE_MODEL) -> pd.Series:
    p = pd.read_csv(PREDICTIONS / f"{name}.csv", dtype={"patch": str, "champion": str})
    return p.set_index(KEYS)["pred_delta_presence"].rename("base")


def signals(edges: pd.DataFrame, pred: pd.Series, how: str, relations: tuple[str, ...]) -> pd.DataFrame:
    """Neighbour signal per (patch, champion) and relation. Neighbours without a prediction are left
    out of both the sum and the mean's denominator; a champion with no scored neighbour gets 0."""
    if how not in HOWS:
        raise ValueError(f"how must be one of {sorted(HOWS)}")
    e = edges[edges["relation"].isin(relations)][["patch", "champion", "neighbour", "relation", "share"]]
    nb = pred.rename("pred_n").rename_axis(["patch", "neighbour"]).reset_index()
    e = e.merge(nb, on=["patch", "neighbour"], how="inner")
    e["num"] = e["share"] * e["pred_n"]
    g = e.groupby(["patch", "champion", "relation"])
    s = g["num"].sum()
    if how == "mean":
        s = s / g["share"].sum()
    out = s.unstack("relation").reindex(columns=list(relations))
    return out.fillna(0.0)


def _tokens(text: str, stop: set[str]) -> list[str]:
    return [t for t in re.findall(r"[a-z]+", text.lower()) if len(t) > 2 and t not in stop]


def text_edges(ability: pd.DataFrame, keys: pd.DataFrame, k: int = TEXT_K) -> pd.DataFrame:
    """Top-k TF-IDF cosine neighbours per champion and forecast patch, from the ability text of the
    latest patch with ability text at or before P' (pre-patch text, so the notes are not in it)."""
    ab = ability[ability["slot"].isin(SLOTS)]
    docs_by_patch = {
        p: (d["name"].fillna("") + " " + d["text"].fillna("")).groupby(d["champion"]).agg(" ".join)
        for p, d in ab.groupby("patch")
    }
    text_patches = sorted(docs_by_patch, key=patch_key)
    stop = {w for name in ab["champion"].unique() for w in re.findall(r"[a-z]+", name.lower())}
    rows = []
    for (patch, prev), d in keys.groupby(["patch", "prev_patch"]):
        usable = [p for p in text_patches if patch_key(p) <= patch_key(prev)]
        if not usable:
            continue
        docs = docs_by_patch[usable[-1]]
        champs = [c for c in sorted(d["champion"].unique()) if c in docs.index]
        if len(champs) < 2:
            continue
        toks = [_tokens(docs[c], stop) for c in champs]
        vocab = {w: i for i, w in enumerate(sorted({w for t in toks for w in t}))}
        tf = np.zeros((len(champs), len(vocab)))
        for i, t in enumerate(toks):
            for w in t:
                tf[i, vocab[w]] += 1
        df = (tf > 0).sum(axis=0)
        idf = np.log((1 + len(champs)) / (1 + df)) + 1
        x = tf * idf
        x /= np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
        sim = x @ x.T
        np.fill_diagonal(sim, -np.inf)
        top = np.argsort(-sim, axis=1)[:, :k]
        for i, c in enumerate(champs):
            for j in top[i]:
                if sim[i, j] > 0:
                    rows.append((patch, c, champs[j], TEXT_RELATION, float(sim[i, j])))
    return pd.DataFrame(rows, columns=["patch", "champion", "neighbour", "relation", "share"])


def fit(x: pd.DataFrame, y: pd.Series, patch: pd.Series) -> tuple[pd.Series, float]:
    """β by least squares on within-patch demeaned values; the intercept makes the fitted mean match."""
    xd = x - x.groupby(patch.values).transform("mean").values
    yd = y - y.groupby(patch.values).transform("mean").values
    beta, *_ = np.linalg.lstsq(xd.to_numpy(float), yd.to_numpy(float), rcond=None)
    beta = pd.Series(beta, index=x.columns)
    intercept = float((y - x.to_numpy(float) @ beta.to_numpy()).mean())
    return beta, intercept


def frame(
    how: str,
    with_text: bool,
    base: pd.Series,
    keys: pd.DataFrame,
    edges: pd.DataFrame,
    text: pd.DataFrame | None,
) -> pd.DataFrame:
    """One row per forecast key with base, `changed` and the neighbour signals."""
    rel = GAME_RELATIONS + ((TEXT_RELATION,) if with_text else ())
    all_edges = pd.concat([edges, text]) if with_text else edges
    s = signals(all_edges, base, how, rel)
    df = keys.merge(base.reset_index(), on=KEYS, how="left")
    df = df.merge(s.reset_index(), on=KEYS, how="left")
    df[list(rel)] = df[list(rel)].fillna(0.0)
    return df


def fit_rows(df: pd.DataFrame, labels: pd.DataFrame, splits: tuple[str, ...]) -> pd.DataFrame:
    """Unchanged, non-new rows of the fit splits that have a base prediction and a label.
    `changed` is the frame's own column (from changes.jsonl), checked against the labels in diagnose."""
    lab = labels[KEYS + ["delta_presence", "new_champion"]]
    d = df[df["split"].isin(splits)].merge(lab, on=KEYS, how="inner")
    return d[~d["changed"] & ~d["new_champion"] & d["base"].notna()]


def predict(
    df: pd.DataFrame, beta: pd.Series, intercept: float, residual: bool, changed: pd.Series
) -> pd.Series:
    adj = df[list(beta.index)].to_numpy(float) @ beta.to_numpy() + intercept
    if not residual:
        return pd.Series(adj, index=df.index)
    return df["base"].where(changed.values, df["base"] + adj)
