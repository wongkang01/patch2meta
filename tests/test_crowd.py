from patch2meta.crowd.extract import calls, drop_padding


def test_drop_padding_removes_alphabetical_single_call_runs():
    rows = [
        {"champion": "Zed", "winner": 5, "loser": 1},
        {"champion": "Ahri", "winner": 1, "loser": 0},
        {"champion": "Akali", "winner": 0, "loser": 1},
        {"champion": "Alistar", "winner": 1, "loser": 0},
        {"champion": "Amumu", "winner": 1, "loser": 0},
        {"champion": "Anivia", "winner": 0, "loser": 1},
        {"champion": "Jax", "winner": 3, "loser": 0},
    ]
    assert [r["champion"] for r in drop_padding(rows)] == ["Zed", "Jax"]


def test_drop_padding_keeps_short_runs_and_multi_call_entries():
    rows = [
        {"champion": "Ahri", "winner": 1, "loser": 0},
        {"champion": "Akali", "winner": 1, "loser": 0},
        {"champion": "Alistar", "winner": 2, "loser": 0},  # >1 call breaks padding run
        {"champion": "Amumu", "winner": 1, "loser": 0},
        {"champion": "Anivia", "winner": 1, "loser": 0},
    ]
    assert [r["champion"] for r in drop_padding(rows)] == [
        "Ahri",
        "Akali",
        "Alistar",
        "Amumu",
        "Anivia",
    ]


def test_calls_dedupes_keeps_first_and_preserves_keyed_dicts():
    list_out = {
        "calls": [
            {"champion": "Jax", "winner": 4, "loser": 1},
            {"champion": "Jax", "winner": 1, "loser": 0},
            {"champion": "Ahri", "winner": 0, "loser": 0},
        ]
    }
    assert calls(list_out) == [{"champion": "Jax", "winner": 4, "loser": 1}]

    # Keyed dict is alphabetical by construction and must not be stripped by drop_padding.
    keyed_out = {
        "calls": {
            "Ahri": {"winner": 1, "loser": 0},
            "Akali": {"winner": 1, "loser": 0},
            "Alistar": {"winner": 1, "loser": 0},
            "Amumu": {"winner": 1, "loser": 0},
            "Anivia": {"winner": 1, "loser": 0},
            "Annie": {"winner": 0, "loser": 0},
        }
    }
    assert [r["champion"] for r in calls(keyed_out)] == [
        "Ahri",
        "Akali",
        "Alistar",
        "Amumu",
        "Anivia",
    ]
