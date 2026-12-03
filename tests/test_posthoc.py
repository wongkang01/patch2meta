"""Tests for post-hoc and eval-only sensitivity helpers (never reads labels_test.parquet)."""

import json
from pathlib import Path

import pandas as pd

from patch2meta.eval.posthoc import multi_seed_variance


def test_multi_seed_variance_groups_and_computes_sd(tmp_path: Path) -> None:
    def _rec(model: str, split: str, all_v: float, chg_v: float, unc_v: float) -> dict:
        return {
            "model": model,
            "split": split,
            "spearman": {
                "all": {"mean": all_v, "ci": [all_v - 0.05, all_v + 0.05], "n_patches": 10},
                "changed": {"mean": chg_v, "ci": [chg_v - 0.05, chg_v + 0.05], "n_patches": 10},
                "unchanged": {"mean": unc_v, "ci": [unc_v - 0.05, unc_v + 0.05], "n_patches": 10},
            },
        }

    for seed, val in enumerate([0.20, 0.22, 0.24]):
        (tmp_path / f"demo_model_seed{seed}_dev.json").write_text(
            json.dumps(_rec(f"demo_model_seed{seed}", "dev", val, val + 0.2, val - 0.05))
        )
    (tmp_path / "demo_model_dev.json").write_text(json.dumps(_rec("demo_model", "dev", 0.23, 0.43, 0.18)))

    rows = multi_seed_variance(tmp_path)
    assert len(rows) == 1
    r = rows[0]
    assert r["family"] == "demo_model"
    assert r["split"] == "dev"
    assert r["n_seeds"] == 3
    assert abs(r["all"]["seed_mean"] - 0.22) < 1e-9
    assert abs(r["all"]["seed_sd"] - 0.02) < 1e-9
    assert r["all"]["ensemble_mean"] == 0.23


def test_posthoc_artifact_reproduces_primary_dev_and_has_no_test_reads() -> None:
    out_json = Path("data/results/posthoc_analysis.json")
    if not out_json.exists():
        return
    data = json.loads(out_json.read_text())
    prim = data["sensitivity_dev"]["primary_all_games"]["models"]["lightgbm_oof"]
    lgb_dev = json.loads(Path("data/results/lightgbm_oof_dev.json").read_text())
    assert abs(prim["all"]["mean"] - lgb_dev["spearman"]["all"]["mean"]) < 1e-9
    assert abs(prim["changed"]["mean"] - lgb_dev["spearman"]["changed"]["mean"]) < 1e-9

    # Ensure intent patch-mean sits inside its own patch-bootstrap CI for buff and nerf
    td = data["intent_adoption"]["train+dev"]["by_intent"]
    for intent in ("buff", "nerf"):
        lo, hi = td[intent]["resid_patch_mean_ci"]
        assert lo <= td[intent]["resid_mean_delta"] <= hi
    assert td["buff"]["resid_mean_delta"] > 0
    assert td["nerf"]["resid_mean_delta"] < 0

    # Sanity check patch count on A4 and D1
    assert data["sensitivity_dev"]["A4_fearless_game1"]["meta"]["n_patches_scored"] == 24
    assert data["sensitivity_dev"]["D1_major_leagues"]["meta"]["n_patches_scored"] >= 15

    # Ensure test_runs.log was not modified by posthoc
    log_lines = [line for line in Path("data/results/test_runs.log").read_text().splitlines() if line.strip()]
    assert len(log_lines) == 2
    assert pd.notna(data["rationale_ablation_dev"]["share_with_rationale"])
