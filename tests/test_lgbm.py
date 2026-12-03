import pandas as pd

from patch2meta.models.lgbm.features import (
    feature_columns,
    future_rows,
    line_rows,
    own_features,
    polarity,
    slot,
)


def test_polarity_flips_lower_is_better_and_keeps_reductions():
    for attr in ("Cooldown", "Mana Cost", "Cast Time", "Recharge Time", "Channel Duration", "Delay"):
        assert polarity(attr) == -1
    for attr in ("Base Damage", "Cooldown Reduction", "Mana Refund", "Attack Speed", "Armor"):
        assert polarity(attr) == 1


def test_slot_extracts_ability_key_or_base():
    assert slot(None) == "base"
    assert slot("Q - Orb of Deception") == "Q"
    assert slot("W") == "W"
    assert slot("Passive - Vastayan Grace") == "P"
    assert slot("Something Custom") == "other"


def test_feature_columns_excludes_post_cut_fearless_share():
    df = pd.DataFrame(
        {
            "patch": ["25.10"],
            "champion": ["Ahri"],
            "prev_patch": ["25.09"],
            "split": ["dev"],
            "pre_presence": [0.4],
            "pre_fearless_share": [0.9],
            "own_changed": [1],
            "sys_n_items": [2],
            "nb_partner_changed": [0.2],
            "fearless_share": [0.95],  # must never be included as a feature
        }
    )
    cols = feature_columns(df)
    assert "pre_fearless_share" in cols
    assert "fearless_share" not in cols
    assert set(cols) == {
        "pre_presence",
        "pre_fearless_share",
        "own_changed",
        "sys_n_items",
        "nb_partner_changed",
    }


def test_own_features_applies_polarity_and_clipping():
    blocks = [
        {
            "block_id": "25.10:champion:Ahri",
            "patch": "25.10",
            "kind": "champion",
            "name": "Ahri",
            "gameplay": True,
            "lines": [
                {
                    "ability": "Q - Orb of Deception",
                    "attribute": "Cooldown",
                    "rel_change": -0.2,  # lower cooldown -> buff (+0.2)
                    "tag": None,
                    "gameplay": True,
                },
                {
                    "ability": "W - Fox-Fire",
                    "attribute": "Base Damage",
                    "rel_change": 5.0,  # clipped to +2.0
                    "tag": "New Effect",
                    "gameplay": True,
                },
            ],
        }
    ]
    lines = line_rows(blocks, {"25.10": ["25.10"]})
    own = own_features(lines)
    row = own.iloc[0]
    assert row["own_n_up"] == 2
    assert row["own_n_down"] == 0
    assert row["own_net_dir"] == 2
    assert abs(row["own_signed_sum"] - 2.2) < 1e-6
    assert row["own_tag_new_effect"] == 1


def test_future_rows_includes_test_and_prospective_forecast_splits(tmp_path):
    p = tmp_path / "feats.parquet"
    pd.DataFrame(
        {
            "patch": ["24.10", "25.10", "26.10", "26.22"],
            "champion": ["Ahri"] * 4,
            "split": ["train", "dev", "test", "none"],
        }
    ).to_parquet(p, index=False)
    fut = future_rows(p)
    assert list(fut["patch"]) == ["26.10", "26.22"]
