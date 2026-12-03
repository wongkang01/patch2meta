"""Stage 2 graph on toy data: sum and mean signals, missing neighbours, the fit, changed rows keeping
the base prediction, pre-patch ability text, and no read of the 2026 test labels."""

import inspect

import numpy as np
import pandas as pd
import pytest

from patch2meta.graphstage import __main__ as cli
from patch2meta.graphstage import stage


def edges():
    return pd.DataFrame({
        "patch": "25.10", "champion": "A",
        "neighbour": ["B", "C", "D", "E"],
        "relation": ["partner", "partner", "substitute", "partner"],
        "share": [0.5, 0.25, 1.0, 0.25],
    })  # fmt: skip


def base():
    idx = pd.MultiIndex.from_tuples([("25.10", c) for c in "ABCD"], names=["patch", "champion"])
    return pd.Series([0.0, 0.2, -0.4, 0.1], index=idx)  # E has no prediction


def test_sum_and_mean_signals_leave_out_neighbours_without_a_prediction():
    s = stage.signals(edges(), base(), "sum", ("partner", "counter", "substitute")).loc[("25.10", "A")]
    assert s["partner"] == pytest.approx(0.5 * 0.2 + 0.25 * -0.4)
    assert s["substitute"] == pytest.approx(0.1)
    assert s["counter"] == 0.0
    m = stage.signals(edges(), base(), "mean", ("partner", "counter", "substitute")).loc[("25.10", "A")]
    assert m["partner"] == pytest.approx((0.5 * 0.2 + 0.25 * -0.4) / 0.75)


def test_unknown_aggregation_is_refused():
    with pytest.raises(ValueError):
        stage.signals(edges(), base(), "max", ("partner",))


def test_fit_recovers_known_weights_and_ignores_patch_shifts():
    rng = np.random.default_rng(0)
    n = 400
    x = pd.DataFrame({"partner": rng.normal(size=n), "substitute": rng.normal(size=n)})
    patch = pd.Series(np.repeat([f"p{i}" for i in range(8)], n // 8))
    shift = patch.map({f"p{i}": i * 10.0 for i in range(8)})
    y = 0.3 * x["partner"] - 0.7 * x["substitute"] + shift
    beta, _ = stage.fit(x, y, patch)
    assert beta["partner"] == pytest.approx(0.3)
    assert beta["substitute"] == pytest.approx(-0.7)


def test_changed_rows_keep_the_base_and_zero_weights_reproduce_it():
    df = pd.DataFrame({"base": [0.1, -0.2], "partner": [1.0, 1.0]})
    changed = pd.Series([True, False])
    p = stage.predict(df, pd.Series({"partner": 0.5}), 0.0, True, changed)
    assert p.tolist() == pytest.approx([0.1, 0.3])
    assert stage.predict(df, pd.Series({"partner": 0.0}), 0.0, True, changed).tolist() == [0.1, -0.2]


def test_text_edges_use_pre_patch_text_only():
    ability = pd.DataFrame({
        "patch": ["25.09"] * 3 + ["25.10"] * 3, "champion": list("ABC") * 2, "slot": "Q", "name": "",
        "text": ["dash slash", "dash slash", "heal shield", "heal shield", "dash slash", "dash slash"],
    })  # fmt: skip
    keys = pd.DataFrame({"patch": "25.10", "prev_patch": "25.09", "champion": list("ABC")})
    e = stage.text_edges(ability, keys, k=1)
    top = e.set_index("champion")["neighbour"]
    assert top["A"] == "B" and top["B"] == "A"  # 25.09 text, not the 25.10 text where A matches C


def test_graph_stage_never_reads_the_test_labels():
    for module in (stage, cli):
        assert "labels_test" not in inspect.getsource(module)
        assert "private" not in inspect.getsource(module)
