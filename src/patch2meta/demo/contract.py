"""The JSON the demo site reads (web/public/data/), written by demo/export.py.

  manifest.json            models, champions, one index row per patch with its scores, patch look-up
  summary.json             season scores and paired comparisons copied from data/results/
  patches/<patch>.json     every champion on one pro patch: forecasts, actuals, note lines

Keys are camelCase in the files. web/schema.json is the JSON Schema of these models and
web/src/data/types.gen.ts is generated from it, so the site's types follow this file.

Usage: uv run python -m patch2meta.demo.contract   (rewrites web/schema.json)
"""

import json
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator
from pydantic.alias_generators import to_camel

SCHEMA = Path("web/schema.json")

Status = Literal["scored", "forecast"]
Split = Literal["train", "dev", "test", "none"]
Subset = Literal["all", "changed", "unchanged"]


class Row(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class ModelInfo(Row):
    id: str  # the predictions file stem, e.g. "lightgbm_oof"
    label: str
    inputs: str  # what the model reads, one short phrase
    # delta: predictions are a change in presence. rank: only the order within a patch means anything.
    scale: Literal["delta", "rank"]
    sparse: bool  # an exact 0 means the model made no call for that champion
    stage: bool  # selectable on the patch page; the rest appear only on the findings page


class ChampionInfo(Row):
    name: str
    slug: str  # web/public/champions/<slug>.webp
    cdragon_id: int


class PatchMetrics(Row):
    """Within-patch scores from patch2meta.eval.metrics; None when a subset is too small to score."""

    rho_all: float | None
    rho_changed: float | None
    rho_unchanged: float | None
    top10_rise: float | None
    top10_fall: float | None


class PatchIndex(Row):
    id: str
    prev: str
    riot: list[str]  # Riot patches whose notes this pro patch covers
    url: str | None
    date: str
    split: Split
    status: Status
    games: int
    n_champions: int
    n_changed: int
    models: list[str]
    metrics: dict[str, PatchMetrics]  # by model id; empty for a forecast


class Manifest(Row):
    default_patch: str  # the latest scored patch
    models: list[ModelInfo]
    champions: list[ChampionInfo]
    patches: list[PatchIndex]
    lookup: dict[str, tuple[str, str]]  # patch number, client version or Riot URL slug -> [pro, riot]


class Stat(Row):
    mean: float | None
    ci: tuple[float, float] | None
    n_patches: int


class ModelScore(Row):
    model: str
    split: Literal["dev", "test"]
    rho_all: Stat
    rho_changed: Stat
    rho_unchanged: Stat
    top10_rise: Stat
    top10_fall: Stat
    mae: Stat
    missing_rows: int


class Comparison(Row):
    """Paired difference a - b in mean within-patch Spearman, resampling patches."""

    a: str
    b: str
    subset: Subset
    split: Literal["dev", "test"]
    mean_difference: float
    ci: tuple[float, float]
    n_patches: int
    share_a_better: float


class Summary(Row):
    scores: list[ModelScore]
    comparisons: list[Comparison]
    noise_ceiling_dev: dict[Subset, float]


class Actual(Row):
    presence: float
    delta: float
    se: float  # sampling standard error of delta


class NoteLine(Row):
    text: str
    direction: Literal[-1, 0, 1]  # 1: the number moved in the champion's favour; 0: not a number


class NoteBlock(Row):
    riot: str
    rationale: str | None
    intent: str | None  # Riot's stated intent, LLM-labelled
    lines: list[NoteLine]


class ChampionRow(Row):
    name: str
    role: str | None
    changed: bool
    is_new: bool  # newly drafted: left out of every score
    intent: str | None  # shared intent of its blocks, "mixed" when they disagree
    before: float  # presence on the previous pro patch
    actual: Actual | None
    pred: dict[str, float | None]  # by model id; None: the model made no call
    notes: list[NoteBlock]


class SystemChange(Row):
    kind: Literal["item", "rune", "system"]
    name: str
    riot: str


class PatchFile(Row):
    id: str
    status: Status
    champions: list[ChampionRow]
    system: list[SystemChange]

    @model_validator(mode="after")
    def actuals_follow_status(self) -> Self:
        with_actual = sum(c.actual is not None for c in self.champions)
        if with_actual != (len(self.champions) if self.status == "scored" else 0):
            raise ValueError(f"patch {self.id} is {self.status} but {with_actual} rows have actuals")
        return self


class Files(Row):
    """Root of web/schema.json: one property per file shape."""

    manifest: Manifest
    summary: Summary
    patch: PatchFile


def for_typescript(node):
    """Reshape pydantic's schema for json-schema-to-typescript: tuples as draft-07 `items` lists, and no
    per-field titles (each would become its own exported type alias)."""
    if isinstance(node, list):
        return [for_typescript(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {k: for_typescript(v) for k, v in node.items() if k != "title" or "properties" in node}
    if "prefixItems" in out:
        out["items"] = out.pop("prefixItems")
    if "properties" in out:
        out["properties"] = {k: for_typescript(v) for k, v in node["properties"].items()}
    return out


def json_schema() -> dict:
    return for_typescript(TypeAdapter(Files).json_schema(by_alias=True))


def dump(model: Row) -> str:
    return json.dumps(model.model_dump(by_alias=True, mode="json"), separators=(",", ":"), ensure_ascii=False)


if __name__ == "__main__":
    SCHEMA.write_text(json.dumps(json_schema(), indent=2) + "\n")
    print(f"wrote {SCHEMA}")
