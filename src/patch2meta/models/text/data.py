"""Design matrices for the Tier-A heads: frozen text vectors plus numbers, one row per prepatch_stats key.

Frame (`load_frame`): every prepatch_stats key with
  - labels for train and dev rows only (delta_presence, changed, new_champion, presence, ...); the test
    labels are never read, so test and split-`none` rows carry NaN targets and are only predicted
  - weight: the eval code's inverse-variance weight, 1 / max(p(1-p)/n + p'(1-p')/n', VAR_FLOOR)
  - year (release year), split, has_own / has_rationale from text_rows.parquet
  - base: the LightGBM base for design B (data/features/lgbm_base.csv; NaN for 2019)
  - person 3's numbers-only feature table (lgbm_features.parquet)
  - aux targets for the multi-task head: change_type and intent per changed row (eval/strata.py rule) from
    block labels v2 (training targets only, never inputs)

Text blocks (`text_blocks`): per segment a (rows x hidden) array looked up from embed.py's cache.
  own / own_no_rat / ability  the row's own string
  system / system_retrieved  mean of the top-k item/rune/system block vectors of the row's patch, ranked by
                             block size, or by cosine similarity to the row's ability vector (retrieval)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from patch2meta.eval.load import LABELS, PATCH_MAP
from patch2meta.eval.metrics import VAR_FLOOR, label_variance
from patch2meta.eval.strata import build_strata, pick_labeller, read_jsonl
from patch2meta.models.lgbm.features import OUT as LGBM_FEATURES
from patch2meta.models.lgbm.features import feature_columns
from patch2meta.models.text.embed import load_vectors
from patch2meta.models.text.inputs import NO_ABILITY, ROWS_OUT, SYSTEM_OUT

PROCESSED = Path("data/processed")
BASE = Path("data/features/lgbm_base.csv")
BLOCK_LABELS = PROCESSED / "block_labels.jsonl"  # v2: qwen/qwen3-32b on changes.jsonl v5
AUX_LABELLER = "qwen/qwen3-32b"
KEYS = ["patch", "champion"]
SYSTEM_TOPK = 4
CHANGE_TYPES = ["rework", "mechanic", "number_tweak", "bug_fix"]
INTENTS = ["buff", "nerf", "shift", "fix_qol", "unclear"]
# Numeric context for design B. Only pre-cut values: P's realised Fearless share uses games after cut(P)
# and was removed from person 3's features as a leak, so the P' share (pre_fearless_share) is used.
CONTEXT = ["pre_presence", "pre_n_games", "pre_delta_1", "pre_ban_rate", "pre_fearless_share", "own_changed"]


def aux_targets(keys: pd.DataFrame) -> pd.DataFrame:
    labels = read_jsonl(BLOCK_LABELS)
    if AUX_LABELLER not in set(labels["labeller"]):
        raise SystemExit(f"{BLOCK_LABELS} has no {AUX_LABELLER} labels: it should be block_labels v2")
    blocks = read_jsonl(PROCESSED / "changes.jsonl")
    pm = pd.read_csv(PATCH_MAP, dtype={"patch": str})
    rows, _ = build_strata(blocks, pick_labeller(labels, AUX_LABELLER), pm, frozenset(keys["champion"]))
    rows["aux_type"] = rows["change_type"].map({t: i for i, t in enumerate(CHANGE_TYPES)})
    rows["aux_intent"] = rows["intent"].map({t: i for i, t in enumerate(INTENTS)})
    return rows[KEYS + ["aux_type", "aux_intent"]]


def load_frame() -> pd.DataFrame:
    feats = pd.read_parquet(LGBM_FEATURES)
    text = pd.read_parquet(ROWS_OUT).drop(columns=["split"])
    df = feats.merge(text, on=KEYS, how="left", validate="one_to_one")
    # train and dev only. P's realised fearless_share is dropped: it uses games after cut(P), so it must
    # never reach a model input (prev_patch comes from the feature table)
    labels = pd.read_parquet(LABELS).drop(columns=["prev_patch", "fearless_share"])
    df = df.merge(labels, on=KEYS, how="left", validate="one_to_one")
    pm = pd.read_csv(PATCH_MAP, dtype={"patch": str}).set_index("patch")
    df["year"] = pd.to_datetime(df["patch"].map(pm["release_date"])).dt.year
    labelled = df["delta_presence"].notna()
    prev_n = df["prev_patch"].map(pm["n_pro_games"])
    df["weight"] = np.where(labelled, 1.0 / np.maximum(label_variance(df, prev_n), VAR_FLOOR), np.nan)
    df["new_champion"] = df["new_champion"].fillna(False).astype(bool)
    base = pd.read_csv(BASE, dtype={"patch": str})
    df = df.merge(base[KEYS + ["base", "source"]], on=KEYS, how="left", validate="one_to_one")
    df = df.merge(aux_targets(df[KEYS]), on=KEYS, how="left")
    # Patch-level system context: number of item/rune/system gameplay blocks in (P', P]. "Heavy" patches
    # (top quartile over train/dev patches) are the large system-change stratum for the retrieval ablation.
    n_sys = pd.read_parquet(SYSTEM_OUT, columns=["patch"]).groupby("patch").size()
    df["n_sys_blocks"] = df["patch"].map(n_sys).fillna(0).astype(int)
    per_patch = df[df["split"].isin(["train", "dev"])].groupby("patch")["n_sys_blocks"].first()
    df["heavy_system"] = df["n_sys_blocks"] >= per_patch.quantile(0.75)
    assert df.loc[df["split"] == "test", "delta_presence"].isna().all(), "test labels must never be read"
    assert "fearless_share" not in df.columns, (
        "P's realised Fearless share is a leak and must not be an input"
    )
    return df.reset_index(drop=True)


def _levels(s: pd.Series) -> np.ndarray:
    return np.array(["none" if pd.isna(x) else str(x) for x in s], dtype=object)


def fit_numeric(df: pd.DataFrame, cols: list[str], fit_rows: np.ndarray) -> dict:
    """Scaler for `numeric_matrix`: medians, means, sds, missing flags and role levels, from `fit_rows`.

    JSON-serialisable, so a checkpoint can apply the same transform (checkpoints/final/feature_scaler.json).
    """
    cat = [c for c in cols if df[c].dtype.name in ("category", "object")]
    num = [c for c in cols if c not in cat]
    vals = df.loc[fit_rows, num].astype(float)
    med = vals.median()
    filled = vals.fillna(med)
    sd = filled.std().replace(0, 1).fillna(1)
    return {
        "num": num,
        "median": med.fillna(0).tolist(),
        "mean": filled.mean().fillna(0).tolist(),
        "sd": sd.tolist(),
        "flags": [c for c in num if vals[c].isna().any()],
        "cat": {c: sorted(set(_levels(df.loc[fit_rows, c]))) for c in cat},
    }


def apply_numeric(df: pd.DataFrame, s: dict) -> np.ndarray:
    vals = df[s["num"]].astype(float)
    parts = [((vals.fillna(dict(zip(s["num"], s["median"]))) - s["mean"]) / s["sd"]).to_numpy()]
    if s["flags"]:
        parts.append(df[s["flags"]].isna().to_numpy(dtype=float))
    for c, levels in s["cat"].items():
        v = _levels(df[c])
        parts.append(np.stack([v == lv for lv in levels], axis=1).astype(float))
    return np.hstack(parts).astype(np.float32)


def numeric_matrix(df: pd.DataFrame, cols: list[str], fit_rows: np.ndarray) -> np.ndarray:
    """Standardized numbers (median-imputed, with missing indicators; role one-hot), fit on `fit_rows`."""
    return apply_numeric(df, fit_numeric(df, cols, fit_rows))


def a_columns(df: pd.DataFrame) -> list[str]:
    """Person 3's numeric feature columns, taken from the LightGBM table itself: the text columns
    (own, own_no_rat, own_lines, ...) share the own_ prefix that feature_columns() selects on."""
    lgbm = feature_columns(pd.read_parquet(LGBM_FEATURES))
    return [c for c in lgbm if c in df.columns]


class TextVectors:
    """Segment vectors for the frame's rows from one encoder's cache."""

    def __init__(self, df: pd.DataFrame, encoder_tag: str):
        self.index, self.vectors = load_vectors(encoder_tag)
        self.df = df
        sys_blocks = pd.read_parquet(SYSTEM_OUT)
        self.sys = {p: g.reset_index(drop=True) for p, g in sys_blocks.groupby("patch")}

    def lookup(self, texts: pd.Series) -> np.ndarray:
        return self.vectors[[self.index[t] for t in texts]]

    def segment(self, name: str) -> np.ndarray:
        if name in ("own", "own_no_rat", "ability"):
            return self.lookup(self.df[name])
        if name in ("system", "system_retrieved"):
            return self.system(retrieval=name == "system_retrieved")
        raise KeyError(name)

    def system(self, retrieval: bool, k: int = SYSTEM_TOPK) -> np.ndarray:
        out = np.zeros((len(self.df), self.vectors.shape[1]), dtype=np.float32)
        ability = self.lookup(self.df["ability"]) if retrieval else None
        for p, rows in self.df.groupby("patch").indices.items():
            blocks = self.sys.get(p)
            if blocks is None or blocks.empty:
                continue
            bv = self.lookup(blocks["text"])
            by_size = np.argsort(-blocks["n_lines"].to_numpy(), kind="stable")[:k]
            if not retrieval:
                out[rows] = bv[by_size].mean(0)
                continue
            bn = bv / np.linalg.norm(bv, axis=1, keepdims=True)
            for r in rows:
                if self.df["ability"].iat[r] == NO_ABILITY:
                    out[r] = bv[by_size].mean(0)
                    continue
                a = ability[r] / np.linalg.norm(ability[r])
                out[r] = bv[np.argsort(-(bn @ a))[:k]].mean(0)
        return out


def standardize(blocks: list[np.ndarray], fit_rows: np.ndarray) -> np.ndarray:
    X = np.hstack(blocks).astype(np.float32)
    mu = X[fit_rows].mean(0)
    sd = X[fit_rows].std(0)
    sd[sd == 0] = 1
    return (X - mu) / sd


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
