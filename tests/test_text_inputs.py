"""Text inputs (person 4): windows, prospective fallback, line map, caps. Uses the committed processed data."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from patch2meta.models.text import inputs

pytestmark = pytest.mark.skipif(
    not Path("data/processed/changes.jsonl").exists(), reason="needs data/processed (run from the repo root)"
)


def test_multi_patch_window_in_order():
    assert inputs.riot_window("9.10") == ["9.9", "9.10"]
    assert inputs.riot_window("26.22") == ["26.21", "26.22"]


def test_prospective_fallback():
    assert inputs.riot_window("26.23") == ["26.23"]
    assert inputs.previous_patch("26.23") == "26.22"
    assert inputs.previous_patch("26.22") == "26.20"


@pytest.fixture(scope="module")
def built():
    keys = pd.DataFrame(
        {"patch": ["26.22", "26.22", "9.10", "10.24"], "champion": ["Caitlyn", "Ahri", "Ahri", "Ahri"]}
    )
    return inputs.build(keys)


def test_unchanged_row_gets_empty_block(built):
    rows, _ = built
    by = rows.set_index(["patch", "champion"])
    for key in by.index:
        if not by.loc[key, "has_own"]:
            assert by.loc[key, "own"] == inputs.NO_CHANGE


def test_line_map_indexes_change_lines(built):
    rows, _ = built
    blocks = inputs.blocks_by_id()
    row = rows[(rows["patch"] == "26.22") & (rows["champion"] == "Caitlyn")].iloc[0]
    keys = json.loads(row["own_lines"])
    assert keys, "Caitlyn changed on 26.21"
    for block_id, i in keys:
        line = blocks[block_id]["lines"][i]
        assert line["gameplay"] and line["raw"] in row["own"]
    # dropping one line removes exactly that line
    block_id, i = keys[0]
    own = [blocks[b] for b in json.loads(row["own_blocks"])]
    dropped = inputs.render_own(own, drop_lines=frozenset({(block_id, i)}))
    assert blocks[block_id]["lines"][i]["raw"] not in dropped


def test_no_text_after_patch(built):
    rows, sys_blocks = built
    for r in rows.itertuples():
        window = r.window.split(";")
        assert set(re.findall(r"\[Patch ([^\]]+)\]", r.own)) <= set(window)
    for r in sys_blocks.itertuples():
        assert r.block_id.split(":")[0] in inputs.riot_window(r.patch)


def test_system_blocks_capped(built):
    _, sys_blocks = built
    assert (sys_blocks["text"].str.len() <= inputs.BLOCK_CHARS).all()
