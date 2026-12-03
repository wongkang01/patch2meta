"""Text inputs for every (patch, champion) key of prepatch_stats.parquet (docs/analysis-plan.md, C1).

A pro patch P covers the Riot patches in (P', P] (patch_map.csv `riot_patches_since_prev`). For each key:

  own         the champion's gameplay blocks from every Riot patch in the window, in order, each under a
              "[Patch X]" header with Riot's rationale and its gameplay lines; "[No direct changes]" if none
  own_no_rat  the same without rationales (the drop-rationale ablation)
  ability     P/Q/W/E/R names and plain descriptions from ability_text.parquet (10.1 on)

Item, rune and system blocks are shared by every champion of a patch, so they are written once per pro patch
to a second table (one row per block, capped at SYSTEM_LINES lines and BLOCK_CHARS characters). A champion's
system context is a top-k selection of those blocks, made later: by block size, or by retrieval
against its ability text. The cap keeps system-heavy patches (10.23, 26.01) bounded.

Prospective patches (e.g. 26.23) have no `prev_patch` or window in patch_map.csv yet. Their window is every
Riot patch after the last kept patch before P, up to P (`riot_window`).

Mid-patch updates are already stripped from changes.jsonl (C2). Block labels are never read here.

Writes data/features/text_rows.parquet and data/features/text_system_blocks.parquet.
Usage: uv run python -m patch2meta.models.text.inputs
"""

import json
import re
from functools import cache
from pathlib import Path

import pandas as pd

from patch2meta.pro.names import ALIASES

PROCESSED = Path("data/processed")
FEATURES = Path("data/features")
ROWS_OUT = FEATURES / "text_rows.parquet"
SYSTEM_OUT = FEATURES / "text_system_blocks.parquet"

NO_CHANGE = "[No direct changes]"
NO_ABILITY = "[No ability text]"
SLOTS = ("P", "Q", "W", "E", "R")
SYSTEM_LINES = 3  # gameplay lines kept per item/rune/system block
SYSTEM_RATIONALE_CHARS = 200
BLOCK_CHARS = 500  # hard cap on one rendered system block
SENTENCE = re.compile(r"(?<=[.!?])\s+")


def canonical(name: str) -> str:
    return ALIASES.get(name, name)


@cache
def patch_map() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "patch_map.csv", dtype=str, keep_default_na=False)


def riot_window(patch: str, pm: pd.DataFrame | None = None) -> list[str]:
    """Riot patches in (P', P] in release order.

    Kept patches use `riot_patches_since_prev`. A patch without one (a prospective patch such as 26.23,
    not kept yet) falls back to every Riot patch after the last kept patch before it, up to P.
    """
    pm = patch_map() if pm is None else pm
    order = list(pm["patch"])
    row = pm[pm["patch"] == patch]
    if row.empty:
        raise KeyError(f"patch {patch!r} is not in patch_map.csv")
    since = row["riot_patches_since_prev"].iloc[0]
    if since:
        return since.split(";")
    i = order.index(patch)
    kept_before = [j for j in range(i) if pm["kept"].iloc[j] == "True"]
    if not kept_before:
        return [patch]
    return order[kept_before[-1] + 1 : i + 1]


def previous_patch(patch: str, pm: pd.DataFrame | None = None) -> str | None:
    """P' from patch_map.csv, or the last kept patch before P for a prospective patch."""
    pm = patch_map() if pm is None else pm
    row = pm[pm["patch"] == patch]
    prev = row["prev_patch"].iloc[0]
    if prev:
        return prev
    i = list(pm["patch"]).index(patch)
    kept_before = [pm["patch"].iloc[j] for j in range(i) if pm["kept"].iloc[j] == "True"]
    return kept_before[-1] if kept_before else None


def load_blocks() -> list[dict]:
    with (PROCESSED / "changes.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sentences(text: str | None) -> list[str]:
    return [s for s in SENTENCE.split(text.strip()) if s] if text else []


def line_text(line: dict) -> str:
    where = f"{line['ability']}: " if line["ability"] else "Base stats: "
    return f"- {where}{line['raw']}"


def render_own(
    blocks: list[dict],
    rationale: bool = True,
    drop_lines: frozenset[tuple[str, int]] = frozenset(),
    drop_sentences: frozenset[tuple[str, int]] = frozenset(),
) -> str:
    """The champion's own change text. `blocks` are its gameplay blocks in window order.

    `drop_lines` holds (block_id, index into ChangeBlock.lines) and `drop_sentences` holds (block_id,
    sentence index into the rationale); attribution removes one at a time.
    """
    if not blocks:
        return NO_CHANGE
    parts = []
    for b in blocks:
        out = [f"[Patch {b['patch']}] {b['name']}"]
        if rationale and b["rationale"]:
            kept = [
                s for k, s in enumerate(sentences(b["rationale"])) if (b["block_id"], k) not in drop_sentences
            ]
            if kept:
                out.append("Why: " + " ".join(kept))
        for i, ln in enumerate(b["lines"]):
            if ln["gameplay"] and (b["block_id"], i) not in drop_lines:
                out.append(line_text(ln))
        parts.append("\n".join(out))
    return "\n\n".join(parts)


def own_line_keys(blocks: list[dict]) -> list[tuple[str, int]]:
    """(block_id, line index) of every gameplay line in `blocks`, the units of line attribution."""
    return [(b["block_id"], i) for b in blocks for i, ln in enumerate(b["lines"]) if ln["gameplay"]]


def render_system_block(b: dict) -> str:
    out = [f"[Patch {b['patch']}] {b['kind']}: {b['name']}"]
    if b["rationale"]:
        out.append("Why: " + b["rationale"].strip()[:SYSTEM_RATIONALE_CHARS])
    lines = [ln for ln in b["lines"] if ln["gameplay"]]
    out += [line_text(ln) for ln in lines[:SYSTEM_LINES]]
    if len(lines) > SYSTEM_LINES:
        out.append(f"- ... {len(lines) - SYSTEM_LINES} more changes")
    return "\n".join(out)[:BLOCK_CHARS]


def render_ability(rows: pd.DataFrame | None) -> str:
    if rows is None or rows.empty:
        return NO_ABILITY
    by_slot = {r.slot: r for r in rows.itertuples()}
    return "\n".join(f"{s} {by_slot[s].name}: {by_slot[s].text}" for s in SLOTS if s in by_slot)


def load_ability() -> dict[tuple[str, str], pd.DataFrame]:
    path = PROCESSED / "ability_text.parquet"
    if not path.exists():  # fail loudly: a silent fallback would give every row "[No ability text]"
        raise FileNotFoundError(f"{path} is missing (person 3's ability text, PR #5)")
    df = pd.read_parquet(path)
    df["patch"] = df["patch"].astype(str)
    return {k: g for k, g in df.groupby(["patch", "champion"])}


def build(keys: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows for `keys` (patch, champion; default every prepatch_stats key) and the system-block table."""
    pm = patch_map()
    if keys is None:
        keys = pd.read_parquet(PROCESSED / "prepatch_stats.parquet", columns=["patch", "champion"])
    blocks = [b for b in load_blocks() if b["gameplay"]]
    champ_blocks: dict[tuple[str, str], list[dict]] = {}
    sys_by_riot: dict[str, list[dict]] = {}
    for b in blocks:
        if b["kind"] == "champion":
            champ_blocks.setdefault((b["patch"], canonical(b["name"])), []).append(b)
        else:
            sys_by_riot.setdefault(b["patch"], []).append(b)
    ability = load_ability()
    split = pm.set_index("patch")["split"]

    windows = {p: riot_window(p, pm) for p in keys["patch"].unique()}
    rows = []
    for p, c in zip(keys["patch"], keys["champion"]):
        own = [b for r in windows[p] for b in champ_blocks.get((r, c), [])]
        rows.append(
            {
                "patch": p,
                "champion": c,
                "split": split.get(p, "none"),
                "window": ";".join(windows[p]),
                "has_own": bool(own),
                "has_rationale": any(b["rationale"] for b in own),
                "own": render_own(own),
                "own_no_rat": render_own(own, rationale=False),
                "ability": render_ability(ability.get((p, c))),
                "own_blocks": json.dumps([b["block_id"] for b in own]),
                "own_lines": json.dumps(own_line_keys(own)),
            }
        )
    sys_rows = []
    for p, window in windows.items():
        for r in window:
            for b in sys_by_riot.get(r, []):
                sys_rows.append(
                    {
                        "patch": p,
                        "block_id": b["block_id"],
                        "kind": b["kind"],
                        "name": b["name"],
                        "n_lines": sum(ln["gameplay"] for ln in b["lines"]),
                        "text": render_system_block(b),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(sys_rows)


def blocks_by_id() -> dict[str, dict]:
    """Every block keyed by block_id, for re-rendering a row's own text (attribution, fine-tuning)."""
    return {b["block_id"]: b for b in load_blocks()}


def main() -> None:
    rows, sys_blocks = build()
    FEATURES.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(ROWS_OUT, index=False)
    sys_blocks.to_parquet(SYSTEM_OUT, index=False)
    print(f"wrote {len(rows)} rows to {ROWS_OUT} ({rows['has_own'].sum()} with own changes)")
    print(
        f"wrote {len(sys_blocks)} system blocks over {sys_blocks['patch'].nunique()} patches to {SYSTEM_OUT}"
    )
    print(rows.groupby("split")[["has_own", "has_rationale"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
