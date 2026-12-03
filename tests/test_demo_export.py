"""Demo v2 export (demo/contract.py, demo/export.py).

Ways the export could go wrong, each covered below:
  - per-patch scores drift from the shared eval code (new-champion rows or NaN predictions scored)
  - a sparse model's "no call" zeros are shown as a forecast of exactly no change
  - a cooldown cut is shown as a nerf because its number went down
  - blocks that disagree on intent are tagged with one of the intents
  - a scored patch ships rows without actuals, or a forecast patch ships actuals
  - the exported season mean no longer equals the committed test result
  - web/public/data or web/schema.json is stale against the code and data in git
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from patch2meta.demo import contract as C
from patch2meta.demo import export as E

WEB_DATA = Path("web/public/data")


def toy_rows() -> pd.DataFrame:
    """One patch, 24 old champions with a perfect forecast, one new champion with a wild one."""
    n = 24
    df = pd.DataFrame(
        {
            "patch": "1.1",
            "champion": [f"c{i:02d}" for i in range(n)],
            "delta_presence": np.linspace(-0.2, 0.2, n),
            "changed": [i % 2 == 0 for i in range(n)],
            "new_champion": False,
        }
    )
    df["pred_delta_presence"] = df["delta_presence"] / 3
    new = {
        "patch": "1.1",
        "champion": "new",
        "delta_presence": 0.6,
        "changed": False,
        "new_champion": True,
        "pred_delta_presence": -1.0,
    }
    return pd.concat([df, pd.DataFrame([new])], ignore_index=True)


def test_patch_scores_leave_out_new_champions_and_missing_predictions():
    rows = toy_rows()
    rows.loc[3, "pred_delta_presence"] = np.nan
    s = E.patch_scores(rows).loc["1.1"]
    assert s["rho_all"] == pytest.approx(1.0)
    assert s["rho_changed"] == pytest.approx(1.0)
    assert s["top10_fall"] == pytest.approx(1.0)  # the row without a prediction is left out, as in eval
    assert s["top10_rise"] == pytest.approx(1.0)


def test_sparse_model_zero_is_no_call_but_dense_zero_is_a_forecast():
    assert E.shown_prediction(0.0, sparse=True) is None
    assert E.shown_prediction(0.0, sparse=False) == 0.0
    assert E.shown_prediction(-0.01234567, sparse=True) == -0.012346


@pytest.mark.parametrize(
    ("attribute", "rel_change", "want"),
    [
        ("Cooldown", -0.2, 1),
        ("Base damage", -0.2, -1),
        ("Cooldown reduction", -0.2, -1),
        ("Base damage", None, 0),
        ("Mana cost", 0.0, 0),
    ],
)
def test_line_direction_reads_lower_is_better_attributes_as_buffs(attribute, rel_change, want):
    assert E.line_direction(attribute, rel_change) == want


def test_row_intent_is_mixed_when_blocks_disagree():
    assert E.row_intent(["nerf", "nerf"]) == "nerf"
    assert E.row_intent(["buff", "nerf"]) == "mixed"
    assert E.row_intent([None, "buff"]) == "buff"
    assert E.row_intent([]) is None


def champion_row(actual: C.Actual | None) -> C.ChampionRow:
    return C.ChampionRow(
        name="Jax",
        role="top",
        changed=False,
        is_new=False,
        intent=None,
        before=0.1,
        actual=actual,
        pred={},
        notes=[],
    )


def test_contract_ties_actuals_to_the_patch_status():
    act = C.Actual(presence=0.2, delta=0.1, se=0.02)
    C.PatchFile(id="1.1", status="scored", champions=[champion_row(act)], system=[])
    C.PatchFile(id="1.1", status="forecast", champions=[champion_row(None)], system=[])
    with pytest.raises(ValidationError):
        C.PatchFile(id="1.1", status="scored", champions=[champion_row(None)], system=[])
    with pytest.raises(ValidationError):
        C.PatchFile(id="1.1", status="forecast", champions=[champion_row(act)], system=[])


@pytest.fixture(scope="module")
def exported(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("demo")
    E.export(out)
    return out


def test_export_matches_the_committed_test_result(exported):
    manifest = C.Manifest.model_validate_json((exported / "manifest.json").read_text())
    test = [p for p in manifest.patches if p.split == "test"]
    assert len(test) == 19
    mean = np.mean([p.metrics["lightgbm_oof"].rho_all for p in test])
    want = json.loads(Path("data/results/lightgbm_oof_test.json").read_text())["spearman"]["all"]["mean"]
    assert mean == pytest.approx(want, abs=1e-4)
    assert round(want, 4) == 0.2608
    assert manifest.default_patch == "26.20"


def test_every_exported_patch_validates_and_has_icons(exported):
    manifest = C.Manifest.model_validate_json((exported / "manifest.json").read_text())
    icons = {c.name for c in manifest.champions}
    for p in manifest.patches:
        patch = C.PatchFile.model_validate_json((exported / "patches" / f"{p.id}.json").read_text())
        assert patch.status == p.status
        assert {c.name for c in patch.champions} <= icons
        assert all(set(c.pred) <= set(p.models) for c in patch.champions)


def test_committed_web_data_and_schema_are_current(exported):
    fresh = sorted(p.relative_to(exported) for p in exported.rglob("*.json"))
    committed = sorted(p.relative_to(WEB_DATA) for p in WEB_DATA.rglob("*.json"))
    assert fresh == committed
    for rel in fresh:
        assert (exported / rel).read_text() == (WEB_DATA / rel).read_text(), (
            f"{rel} is stale: rerun the export"
        )
    assert json.loads(Path("web/schema.json").read_text()) == C.json_schema()
