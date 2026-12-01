"""Feature table for the numbers-only baseline: one row per (patch, champion) key of prepatch_stats.

Every feature is known at forecast time cut(P): the notes of the Riot patches in (P', P] and the pre-cut
statistics in prepatch_stats.parquet, plus `fearless_share`, the draft format of P's tournaments
(announced in advance), from games.parquet. No label file is read here.
No prose and no LLM labels: block_labels.jsonl is forbidden as an input (docs/analysis-plan.md, 2.2).

Feature groups (prefix):
  pre_   pre-patch statistics from prepatch_stats.parquet
  own_   the champion's own gameplay changes in (P', P]: counts, signed relative change per slot, tags
  sys_   patch context: system blocks by name, item and rune block counts
  nb_    own_ features averaged over the champion's partners, counters and substitutes (relation graph)

Sign convention: `rel_change` is the direction a number moved. For lower-is-better attributes (cooldown,
cost, cast time, recharge, channel) the sign is flipped, so a positive `signed` value is a buff.

Usage: uv run python -m patch2meta.models.lgbm.features   (writes data/features/lgbm_features.parquet)
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from patch2meta.pro.names import ALIASES

PROCESSED = Path("data/processed")
OUT = Path("data/features/lgbm_features.parquet")
KEYS = ["patch", "champion"]
SLOTS = ("P", "Q", "W", "E", "R", "base", "other")
REL_CLIP = 2.0  # |rel_change| above this (e.g. 5 -> 30) is mostly a unit change; clip it
LOWER_IS_BETTER = re.compile(
    r"cooldown|cost|cast time|recharge|recast time|channel|windup|winddown|travel time|delay", re.IGNORECASE
)
NOT_LOWER = re.compile(r"reduction|refund|refunded", re.IGNORECASE)  # "cooldown reduction" is higher-better
TAGS = {"new effect": "new_effect", "removed": "removed", "undocumented": "undocumented"}
NB_COLS = ["own_changed", "own_n_lines", "own_signed_sum", "own_n_up", "own_n_down", "own_n_nonnumeric"]
RELATIONS = ("partner", "counter", "substitute")


def polarity(attribute: str) -> int:
    """-1 when a lower value is better for the champion, else +1."""
    return -1 if LOWER_IS_BETTER.search(attribute) and not NOT_LOWER.search(attribute) else 1


def slot(ability: str | None) -> str:
    if not ability:
        return "base"  # lines without an ability are base stats
    head = ability.split(" - ", 1)[0].strip()
    if head in ("Q", "W", "E", "R"):
        return head
    if head.lower() == "passive":
        return "P"
    return "other"


def canonical(name: str) -> str:
    return ALIASES.get(name, name)


def load_blocks() -> list[dict]:
    with (PROCESSED / "changes.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def riot_to_pro(pm: pd.DataFrame) -> dict[str, list[str]]:
    """Riot patch -> the pro patches whose (P', P] window contains it (normally exactly one)."""
    out: dict[str, list[str]] = {}
    for p, riot in zip(pm["patch"], pm["riot_patches_since_prev"]):
        if isinstance(riot, str):
            for r in riot.split(";"):
                out.setdefault(r, []).append(p)
    return out


def line_rows(blocks: list[dict], r2p: dict[str, list[str]]) -> pd.DataFrame:
    """One row per gameplay line of a champion block, keyed by the pro patch it feeds."""
    rows = []
    for b in blocks:
        if b["kind"] != "champion" or not b["gameplay"]:
            continue
        for pro in r2p.get(b["patch"], []):
            for ln in b["lines"]:
                if not ln["gameplay"]:
                    continue
                rel = ln["rel_change"]
                signed = None
                if rel is not None:
                    signed = float(np.clip(rel, -REL_CLIP, REL_CLIP)) * polarity(ln["attribute"])
                tag = (ln["tag"] or "").lower()
                rows.append(
                    {
                        "patch": pro,
                        "champion": canonical(b["name"]),
                        "block_id": b["block_id"],
                        "slot": slot(ln["ability"]),
                        "signed": signed,
                        **{f"tag_{v}": int(k in tag) for k, v in TAGS.items()},
                    }
                )
    return pd.DataFrame(rows)


def own_features(lines: pd.DataFrame) -> pd.DataFrame:
    g = lines.assign(
        numeric=lines["signed"].notna(),
        up=lines["signed"] > 0,
        down=lines["signed"] < 0,
        signed0=lines["signed"].fillna(0.0),
    ).groupby(KEYS)
    out = pd.DataFrame(
        {
            "own_changed": 1,
            "own_n_blocks": g["block_id"].nunique(),
            "own_n_lines": g.size(),
            "own_n_numeric": g["numeric"].sum(),
            "own_n_nonnumeric": g.size() - g["numeric"].sum(),
            "own_n_up": g["up"].sum(),
            "own_n_down": g["down"].sum(),
            "own_signed_sum": g["signed0"].sum(),
            "own_signed_mean": g["signed"].mean(),
            **{f"own_tag_{v}": g[f"tag_{v}"].sum() for v in TAGS.values()},
        }
    )
    out["own_net_dir"] = out["own_n_up"] - out["own_n_down"]
    per_slot = lines.assign(signed0=lines["signed"].fillna(0.0)).pivot_table(
        index=KEYS, columns="slot", values="signed0", aggfunc=["sum", "size"], fill_value=0
    )
    for s in SLOTS:
        out[f"own_{s}_signed"] = per_slot.get(("sum", s), 0.0)
        out[f"own_{s}_n"] = per_slot.get(("size", s), 0)
    return out.reset_index()


def system_features(blocks: list[dict], r2p: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for b in blocks:
        if b["kind"] == "champion" or not b["gameplay"]:
            continue
        col = (
            f"sys_{re.sub(r'[^a-z0-9]+', '_', b['name'].lower()).strip('_')}"
            if b["kind"] == "system"
            else f"sys_n_{b['kind']}s"
        )
        for pro in r2p.get(b["patch"], []):
            rows.append({"patch": pro, "col": col})
    df = pd.DataFrame(rows)
    out = df.pivot_table(index="patch", columns="col", aggfunc="size", fill_value=0)
    out["sys_n_system"] = out.filter(regex=r"^sys_(?!n_)").sum(axis=1)
    return out.reset_index()


def neighbour_features(keys: pd.DataFrame, own: pd.DataFrame) -> pd.DataFrame:
    """Own-change features averaged over each relation's neighbours, weighted by the edge's share."""
    edges = pd.read_parquet(
        PROCESSED / "relation_graph.parquet", columns=["patch", "champion", "neighbour", "relation", "share"]
    )
    edges = edges[edges["patch"].isin(set(keys["patch"])) & (edges["share"] > 0)]
    edges = edges.merge(
        own[KEYS + NB_COLS].rename(columns={"champion": "neighbour"}), on=["patch", "neighbour"], how="left"
    )
    edges[NB_COLS] = edges[NB_COLS].fillna(0.0)
    out = keys[KEYS].copy()
    for r in RELATIONS:
        e = edges[edges["relation"] == r]
        w = e["share"] / e.groupby(KEYS)["share"].transform("sum")
        agg = e[NB_COLS].mul(w, axis=0).groupby([e["patch"], e["champion"]]).sum()
        agg.columns = [f"nb_{r}_{c.removeprefix('own_')}" for c in agg.columns]
        out = out.merge(agg.reset_index(), on=KEYS, how="left")
    nb = [c for c in out.columns if c.startswith("nb_")]
    out[nb] = out[nb].fillna(0.0)
    return out


def build() -> pd.DataFrame:
    pm = pd.read_csv(PROCESSED / "patch_map.csv", dtype=str)
    pre = pd.read_parquet(PROCESSED / "prepatch_stats.parquet")
    blocks = load_blocks()
    r2p = riot_to_pro(pm)

    keys = pre[KEYS + ["prev_patch"]].copy()
    feats = keys.copy()
    pre_cols = [c for c in pre.columns if c not in KEYS + ["prev_patch"]]
    feats = feats.merge(
        pre[KEYS + pre_cols].rename(columns={c: f"pre_{c.removeprefix('prev_')}" for c in pre_cols}), on=KEYS
    )
    feats["pre_main_role"] = feats["pre_main_role"].astype("category")

    lines = line_rows(blocks, r2p)
    own = own_features(lines)
    feats = feats.merge(own, on=KEYS, how="left")
    own_cols = [c for c in own.columns if c.startswith("own_") and c != "own_signed_mean"]
    feats[own_cols] = feats[own_cols].fillna(0)

    feats = feats.merge(system_features(blocks, r2p), on="patch", how="left")
    sys_cols = [c for c in feats.columns if c.startswith("sys_")]
    feats[sys_cols] = feats[sys_cols].fillna(0)

    feats = feats.merge(neighbour_features(keys, own), on=KEYS, how="left")

    # Fearless share of P's games: the tournament format, fixed before the patch is played. Read from the
    # games table (format flag only), never from the label files, so the test labels stay unread.
    games = pd.read_parquet(PROCESSED / "games.parquet", columns=["patch", "fearless"])
    feats["fearless_share"] = feats["patch"].map(games.groupby("patch")["fearless"].mean())

    feats["split"] = feats["patch"].map(pm.set_index("patch")["split"])
    assert not feats.duplicated(KEYS).any()
    assert len(feats) == len(pre)
    return feats


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [
        c for c in feats.columns if c.split("_", 1)[0] in ("pre", "own", "sys", "nb") or c == "fearless_share"
    ]


def main() -> None:
    feats = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(OUT, index=False)
    cols = feature_columns(feats)
    print(f"wrote {len(feats)} rows x {len(cols)} features to {OUT}")
    print(feats.groupby("split").size().to_dict())


if __name__ == "__main__":
    main()
