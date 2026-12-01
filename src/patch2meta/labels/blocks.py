"""Load change blocks and render them as plain text, the same way for human labellers and the LLM."""

import json
from pathlib import Path

from patch2meta.schema import BlockLabel, ChangeBlock, ChangeType

CHANGES = Path("data/processed/changes.jsonl")
SAMPLE = Path("data/processed/changes_sample.csv")
LABELS = Path("data/labels")  # working files: human.jsonl, rules.jsonl, <model>.jsonl (local, not in git)
OUT = Path("data/processed/block_labels.jsonl")
GUIDELINE = Path("docs/labelling-guideline.md")

# change types the guideline allows for each block kind
ALLOWED = {
    "champion": {ChangeType.NUMBER_TWEAK, ChangeType.MECHANIC, ChangeType.REWORK, ChangeType.BUG_FIX},
    "item": {ChangeType.ITEM, ChangeType.BUG_FIX},
    "rune": {ChangeType.RUNE, ChangeType.BUG_FIX},
    "system": {ChangeType.MAP_OBJECTIVE, ChangeType.BUG_FIX},
}


def load_blocks(path: Path = CHANGES) -> list[ChangeBlock]:
    return [ChangeBlock.model_validate_json(x) for x in path.read_text().splitlines() if x.strip()]


def render(b: ChangeBlock, max_lines: int = 60) -> str:
    """Header, rationale and one line per change. Line tags (Bug Fix, New Effect, ...) stay in `raw`."""
    out = [f"[{b.block_id}] {b.kind}: {b.name} (patch {b.patch})"]
    out.append(f"Rationale: {b.rationale.strip()}" if b.rationale else "Rationale: (none)")
    for line in b.lines[:max_lines]:
        where = f"{line.ability}: " if line.ability else ""
        flag = "" if line.gameplay else " [non-gameplay]"
        out.append(f"- {where}{line.raw}{flag}")
    if len(b.lines) > max_lines:
        out.append(f"- ... and {len(b.lines) - max_lines} more lines")
    return "\n".join(out)


def read_labels(path: Path) -> list[BlockLabel]:
    if not path.exists():
        return []
    return [BlockLabel.model_validate_json(x) for x in path.read_text().splitlines() if x.strip()]


def write_labels(path: Path, labels: list[BlockLabel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(lab.model_dump(mode="json")) + "\n" for lab in labels))


def model_file(model: str) -> Path:
    return LABELS / f"{model}.jsonl"
