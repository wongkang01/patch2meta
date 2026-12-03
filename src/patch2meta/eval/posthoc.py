"""Post-hoc and eval-only sensitivity analyses on dev/train and committed result JSONs.

Never reads `data/private/labels_test.parquet` (zero additional test reads):
  1. Multi-seed variance summary across committed `data/results/text_*_seed*.json` files.
  2. Conditioned-on-rationale (`rationale is not None`) dev ablation scoring.
  3. Residualized Riot intent vs. pro adoption (controlling for unchanged-row mean reversion).
  4. A4 (Fearless Game-1-only) and D1 (Major-league-only) eval-only sensitivity rescoring on 2025 dev.

Writes:
  data/results/posthoc_analysis.json
  docs/posthoc-analysis.md

Usage: uv run python -m patch2meta.eval.posthoc
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from patch2meta.eval.bootstrap import paired_difference, patch_ci
from patch2meta.eval.load import PATCH_MAP, PREDICTIONS, RESULTS, load_predictions
from patch2meta.eval.metrics import patch_spearman
from patch2meta.eval.strata import BLOCK_LABELS, CHANGES, build_strata, pick_labeller, read_jsonl
from patch2meta.pro.counts import build as build_game_table
from patch2meta.pro.counts import count as count_games
from patch2meta.pro.games import apply_choices
from patch2meta.pro.names import canonical, canonical_names

LABELS_DEV = Path("data/processed/labels.parquet")
GAMES = Path("data/processed/games.parquet")
ATTRIBUTION = Path("data/attribution/text_B_modernbert_ft.jsonl")
DIAGNOSTIC_SUMMARY = RESULTS / "text_diagnostic_summary.csv"
OUT_JSON = RESULTS / "posthoc_analysis.json"
OUT_MD = Path("docs/posthoc-analysis.md")

SENSITIVITY_MODELS = [
    "lightgbm_oof",
    "text_B_modernbert_ft",
    "text_qlora_qwen3_8b",
    "graph",
    "graph_only",
    "llm_zeroshot",
    "crowd",
    "mean_reversion",
]


def _summary(s: pd.Series, constant: int | None = None) -> dict:
    out: dict = {
        "mean": float(s.mean()) if len(s) else None,
        "ci": patch_ci(s),
        "n_patches": len(s),
    }
    if constant is not None:
        out["n_constant_patches"] = int(constant)
    return out


def multi_seed_variance(results_dir: Path = RESULTS) -> list[dict]:
    """Aggregate 3-seed mean/sd/min/max from committed per-seed result JSONs."""
    pat = re.compile(r"^(?P<family>.+)_seed(?P<seed>\d+)_(?P<split>dev|test)\.json$")
    grouped: dict[tuple[str, str], list[dict]] = {}
    for p in sorted(results_dir.glob("*_seed*_*json")):
        m = pat.match(p.name)
        if not m:
            continue
        grouped.setdefault((m.group("family"), m.group("split")), []).append(json.loads(p.read_text()))

    rows = []
    for (family, split), items in sorted(grouped.items()):
        rec: dict = {"family": family, "split": split, "n_seeds": len(items)}
        ens_path = results_dir / f"{family}_{split}.json"
        ens = json.loads(ens_path.read_text()) if ens_path.exists() else None
        for subset in ("all", "changed", "unchanged"):
            vals = [x["spearman"][subset]["mean"] for x in items if x["spearman"][subset]["mean"] is not None]
            arr = np.array(vals, dtype=float)
            rec[subset] = {
                "seed_mean": float(arr.mean()) if len(arr) else None,
                "seed_sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "seed_min": float(arr.min()) if len(arr) else None,
                "seed_max": float(arr.max()) if len(arr) else None,
                "ensemble_mean": ens["spearman"][subset]["mean"] if ens else None,
                "ensemble_ci": ens["spearman"][subset]["ci"] if ens else None,
            }
        rows.append(rec)
    return rows


def rationale_flags(pm: pd.DataFrame, changes_path: Path = CHANGES) -> pd.DataFrame:
    """Per (patch, champion) boolean indicating any non-null rationale in gameplay champion blocks over (P', P]."""
    known = canonical_names()
    blocks = read_jsonl(changes_path)
    champ = blocks[(blocks["kind"] == "champion") & (blocks["gameplay"])].copy()
    champ["champion"] = [canonical(n, known) for n in champ["name"]]
    champ["has_rat"] = champ["rationale"].notna() & champ["rationale"].astype(str).str.strip().ne("")
    by_riot = champ.groupby(["patch", "champion"])["has_rat"].any().to_dict()

    since = {
        p: s.split(";") for p, s in zip(pm["patch"], pm["riot_patches_since_prev"]) if isinstance(s, str)
    }
    rows = []
    for p, riots in since.items():
        champs = {c for (rp, c) in by_riot if rp in riots}
        for c in champs:
            rows.append(
                {"patch": p, "champion": c, "has_rationale": any(by_riot.get((rp, c), False) for rp in riots)}
            )
    return pd.DataFrame(rows)


def rationale_ablation_dev(labels: pd.DataFrame, pm: pd.DataFrame) -> dict:
    """Dev-set changed-champion Spearman conditioned on `rationale is not None` vs `is None`."""
    dev_patches = set(pm.loc[pm["split"] == "dev", "patch"])
    dev = labels[labels["patch"].isin(dev_patches) & (~labels["new_champion"]) & labels["changed"]].copy()
    rflags = rationale_flags(pm)
    dev = dev.merge(rflags, on=["patch", "champion"], how="left")
    dev["has_rationale"] = dev["has_rationale"].fillna(False)

    models = [
        "lightgbm_oof",
        "text_B_modernbert_ft",
        "text_qlora_qwen3_8b",
        "text_B_modernbert_seed0",
        "text_B_modernbert_seed1",
        "text_B_modernbert_seed2",
        "text_B_modernbert_no_rationale_seed0",
        "text_B_modernbert_no_rationale_seed1",
        "text_B_modernbert_no_rationale_seed2",
    ]
    out_models = {}
    per_patch_rat: dict[str, pd.Series] = {}
    for name in models:
        path = PREDICTIONS / f"{name}.csv"
        if not path.exists():
            continue
        preds = load_predictions(path)
        m = dev.merge(preds, on=["patch", "champion"], how="inner")
        m = m[np.isfinite(m["pred_delta_presence"].astype(float))]
        entry = {}
        for key, sub in (
            ("changed_all", m),
            ("with_rationale", m[m["has_rationale"]]),
            ("without_rationale", m[~m["has_rationale"]]),
        ):
            sp, const = patch_spearman(sub)
            entry[key] = _summary(sp, const)
            if key == "with_rationale":
                per_patch_rat[name] = sp
        out_models[name] = entry

    # Seed averages for frozen full vs no_rationale
    comparisons = {}
    if "text_B_modernbert_ft" in per_patch_rat and "lightgbm_oof" in per_patch_rat:
        comparisons["modernbert_ft_vs_lightgbm_with_rationale"] = paired_difference(
            per_patch_rat["text_B_modernbert_ft"], per_patch_rat["lightgbm_oof"]
        )
    if "text_qlora_qwen3_8b" in per_patch_rat and "lightgbm_oof" in per_patch_rat:
        comparisons["qlora_vs_lightgbm_with_rationale"] = paired_difference(
            per_patch_rat["text_qlora_qwen3_8b"], per_patch_rat["lightgbm_oof"]
        )
    if "text_B_modernbert_seed0" in per_patch_rat and "text_B_modernbert_no_rationale_seed0" in per_patch_rat:
        comparisons["frozen_full_vs_no_rationale_seed0_with_rationale"] = paired_difference(
            per_patch_rat["text_B_modernbert_seed0"], per_patch_rat["text_B_modernbert_no_rationale_seed0"]
        )

    return {
        "n_changed_rows": len(dev),
        "n_with_rationale": int(dev["has_rationale"].sum()),
        "n_without_rationale": int((~dev["has_rationale"]).sum()),
        "share_with_rationale": float(dev["has_rationale"].mean()),
        "models": out_models,
        "comparisons": comparisons,
    }


def residualized_intent_adoption(labels: pd.DataFrame, pm: pd.DataFrame) -> dict:
    """Riot stated intent vs realised Δpresence, raw and residualized on unchanged-row mean reversion."""
    blocks = read_jsonl(CHANGES)
    bl = pick_labeller(read_jsonl(BLOCK_LABELS), None)
    row_strata, _ = build_strata(blocks, bl, pm)
    dev_patches = set(pm.loc[pm["split"] == "dev", "patch"])

    out = {}
    for split_name, sub_labels in (
        ("train+dev", labels[~labels["new_champion"]].copy()),
        ("dev", labels[labels["patch"].isin(dev_patches) & (~labels["new_champion"])].copy()),
    ):
        # Fit linear mean-reversion baseline strictly on unchanged champions: Δ ~ a + b * prev_presence
        unchg = sub_labels[~sub_labels["changed"]]
        x_u = unchg["prev_presence"].to_numpy(dtype=float)
        y_u = unchg["delta_presence"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x_u, y_u, 1)

        chg = sub_labels[sub_labels["changed"]].merge(row_strata, on=["patch", "champion"], how="left")
        chg["mr_expected"] = intercept + slope * chg["prev_presence"]
        chg["resid_delta"] = chg["delta_presence"] - chg["mr_expected"]

        by_intent = {}
        for intent in ("buff", "nerf", "shift", "fix_qol", "unclear", "mixed"):
            g = chg[chg["intent"] == intent]
            if g.empty:
                continue
            per_p_raw = g.groupby("patch")["delta_presence"].mean()
            per_p_res = g.groupby("patch")["resid_delta"].mean()
            by_intent[intent] = {
                "n_rows": len(g),
                "n_patches": int(g["patch"].nunique()),
                "mean_prev_presence": float(g["prev_presence"].mean()),
                "raw_row_mean_delta": float(g["delta_presence"].mean()),
                "raw_mean_delta": float(per_p_raw.mean()),
                "raw_patch_mean_ci": patch_ci(per_p_raw),
                "resid_row_mean_delta": float(g["resid_delta"].mean()),
                "resid_mean_delta": float(per_p_res.mean()),
                "resid_patch_mean_ci": patch_ci(per_p_res),
                "share_positive_raw": float((g["delta_presence"] > 0).mean()),
                "share_negative_raw": float((g["delta_presence"] < 0).mean()),
                "share_positive_resid": float((g["resid_delta"] > 0).mean()),
                "share_negative_resid": float((g["resid_delta"] < 0).mean()),
            }

        by_type_intent = {}
        for ctype in ("number_tweak", "mechanic", "rework"):
            for intent in ("buff", "nerf"):
                g = chg[(chg["change_type"] == ctype) & (chg["intent"] == intent)]
                if len(g) < 5:
                    continue
                per_p_raw = g.groupby("patch")["delta_presence"].mean()
                per_p_res = g.groupby("patch")["resid_delta"].mean()
                by_type_intent[f"{ctype}:{intent}"] = {
                    "n_rows": len(g),
                    "n_patches": int(g["patch"].nunique()),
                    "mean_prev_presence": float(g["prev_presence"].mean()),
                    "raw_mean_delta": float(per_p_raw.mean()),
                    "resid_mean_delta": float(per_p_res.mean()),
                    "resid_patch_mean_ci": patch_ci(per_p_res),
                }

        out[split_name] = {
            "unchanged_mr_fit": {
                "n_unchanged": len(unchg),
                "intercept": float(intercept),
                "slope": float(slope),
            },
            "by_intent": by_intent,
            "by_change_type_and_intent": by_type_intent,
        }
    return out


def _alt_dev_labels(
    base_dev: pd.DataFrame,
    games: pd.DataFrame,
    fearless_games: str = "all",
    leagues: str = "all",
    min_games: int = 20,
) -> tuple[pd.DataFrame, dict]:
    """Recompute dev `presence`, `prev_presence`, `delta_presence` under filtered games (A4 / D1)."""
    filtered, log = apply_choices(games, fearless_games=fearless_games, no_ban_games="keep", leagues=leagues)
    known = canonical_names()
    t = build_game_table(filtered, known)
    champ_code = {name: i for i, name in enumerate(t.champions)}

    needed_patches = set(base_dev["patch"]) | set(base_dev["prev_patch"])
    pres_by_patch: dict[str, tuple[int, np.ndarray]] = {}
    for p in needed_patches:
        mask = t.patch == p
        c = count_games(t, mask)
        pres_by_patch[p] = (c.n_games, c.presence())

    rows = []
    skipped_patches = []
    for (p, pp), grp in base_dev.groupby(["patch", "prev_patch"], sort=False):
        n_p, pres_p = pres_by_patch[p]
        n_pp, pres_pp = pres_by_patch[pp]
        if n_p < min_games or n_pp < min_games:
            skipped_patches.append({"patch": p, "n_games": int(n_p), "prev_n_games": int(n_pp)})
            continue
        out_g = grp.copy()
        codes = [champ_code[c] for c in out_g["champion"]]
        p_vals = pres_p[codes]
        pp_vals = pres_pp[codes]
        out_g["n_games"] = int(n_p)
        out_g["presence"] = p_vals
        out_g["prev_presence"] = pp_vals
        out_g["delta_presence"] = p_vals - pp_vals
        rows.append(out_g)

    alt = pd.concat(rows, ignore_index=True) if rows else base_dev.iloc[0:0].copy()
    meta = {
        "n_games_kept": len(filtered),
        "n_patches_scored": int(alt["patch"].nunique()),
        "skipped_patches": skipped_patches,
        "filter_log": log,
    }
    return alt, meta


def sensitivity_rescoring_dev(labels: pd.DataFrame, pm: pd.DataFrame, games: pd.DataFrame) -> dict:
    """Eval-only rescoring of frozen predictions on 2025 dev under Primary, A4 (Game-1 Fearless), D1 (Major)."""
    dev_patches = set(pm.loc[pm["split"] == "dev", "patch"])
    base_dev = labels[labels["patch"].isin(dev_patches) & (~labels["new_champion"])].copy()

    variants = {
        "primary_all_games": (
            base_dev,
            {"n_patches_scored": int(base_dev["patch"].nunique()), "skipped_patches": []},
        ),
        "A4_fearless_game1": _alt_dev_labels(
            base_dev, games, fearless_games="first", leagues="all", min_games=20
        ),
        "D1_major_leagues": _alt_dev_labels(
            base_dev, games, fearless_games="all", leagues="major", min_games=20
        ),
    }

    # Verify target rank correlation between primary and each sensitivity target
    out = {}
    for vname, (vdf, meta) in variants.items():
        # Target agreement with primary
        if vname != "primary_all_games":
            j = base_dev[["patch", "champion", "delta_presence"]].merge(
                vdf[["patch", "champion", "delta_presence"]],
                on=["patch", "champion"],
                suffixes=("_base", "_alt"),
            )
            j = j.rename(
                columns={"delta_presence_base": "pred_delta_presence", "delta_presence_alt": "delta_presence"}
            )
            tgt_sp, _ = patch_spearman(j)
            meta["target_spearman_vs_primary"] = _summary(tgt_sp)

        model_scores = {}
        per_patch_all: dict[str, pd.Series] = {}
        per_patch_chg: dict[str, pd.Series] = {}
        for mname in SENSITIVITY_MODELS:
            path = PREDICTIONS / f"{mname}.csv"
            if not path.exists():
                continue
            preds = load_predictions(path)
            m = vdf.merge(preds, on=["patch", "champion"], how="inner")
            m = m[np.isfinite(m["pred_delta_presence"].astype(float))]
            sp_all, c_all = patch_spearman(m)
            sp_chg, c_chg = patch_spearman(m[m["changed"]])
            sp_unc, c_unc = patch_spearman(m[~m["changed"]])
            per_patch_all[mname] = sp_all
            per_patch_chg[mname] = sp_chg
            model_scores[mname] = {
                "all": _summary(sp_all, c_all),
                "changed": _summary(sp_chg, c_chg),
                "unchanged": _summary(sp_unc, c_unc),
            }

        comps = {}
        if "lightgbm_oof" in per_patch_all and "mean_reversion" in per_patch_all:
            comps["lightgbm_vs_mean_reversion_all"] = paired_difference(
                per_patch_all["lightgbm_oof"], per_patch_all["mean_reversion"]
            )
            comps["lightgbm_vs_mean_reversion_changed"] = paired_difference(
                per_patch_chg["lightgbm_oof"], per_patch_chg["mean_reversion"]
            )
        if "text_B_modernbert_ft" in per_patch_chg and "lightgbm_oof" in per_patch_chg:
            comps["modernbert_ft_vs_lightgbm_changed"] = paired_difference(
                per_patch_chg["text_B_modernbert_ft"], per_patch_chg["lightgbm_oof"]
            )
        out[vname] = {"meta": meta, "models": model_scores, "comparisons": comps}
    return out


def diagnostic_summary(path: Path = DIAGNOSTIC_SUMMARY) -> list[dict] | None:
    """Load forced-training text diagnostic summary (real vs shuffled vs notext)."""
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return [
        {
            "arm": str(r.arm),
            "epochs": int(r.epochs),
            "all": float(r.all),
            "changed": float(r.changed),
            "unchanged": float(r.unchanged),
            "corr_rel": float(r.corr_rel),
            "sd_all_over_seeds": float(r.sd_all_over_seeds),
        }
        for r in df.itertuples()
    ]


def attribution_summary(path: Path = ATTRIBUTION) -> dict | None:
    """Summarize leave-one-line-out attribution magnitudes from fine-tuned ModernBERT."""
    if not path.exists():
        return None
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    abs_w = df["weight"].abs()
    cait = df[(df["champion"] == "Caitlyn") & (df["patch"] == "26.22")]
    return {
        "n_lines": len(df),
        "n_patches": int(df["patch"].nunique()),
        "n_champion_patches": len(df.groupby(["patch", "champion"])),
        "median_abs_weight": float(abs_w.median()),
        "p95_abs_weight": float(abs_w.quantile(0.95)),
        "max_abs_weight": float(abs_w.max()),
        "caitlyn_26_22": [
            {"block_id": r.block_id, "line": int(r.line), "weight": float(r.weight)}
            for r in cait.itertuples()
        ],
    }


def _fmt_ci(ci: list[float] | None, digits: int = 3) -> str:
    if not ci:
        return "n/a"
    return f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


def render_markdown(data: dict) -> str:
    lines = [
        "# Post-Hoc & Eval-Only Sensitivity Analyses",
        "",
        "Generated by `uv run python -m patch2meta.eval.posthoc` without reading `data/private/labels_test.parquet`.",
        "",
        "## 1. Multi-Seed Variance Summary (3 seeds)",
        "",
        "| Model Family | Split | All (seed mean ± sd) | Changed (seed mean ± sd) | Unchanged (seed mean ± sd) | Ensemble All [95% CI] |",
        "|---|---|---|---|---|---|",
    ]
    for r in data["seed_variance"]:
        a, c, u = r["all"], r["changed"], r["unchanged"]
        ens = (
            f"{a['ensemble_mean']:.3f} {_fmt_ci(a['ensemble_ci'])}" if a["ensemble_mean"] is not None else "—"
        )
        lines.append(
            f"| `{r['family']}` | {r['split']} | {a['seed_mean']:.4f} ± {a['seed_sd']:.4f} "
            f"| {c['seed_mean']:.4f} ± {c['seed_sd']:.4f} | {u['seed_mean']:.4f} ± {u['seed_sd']:.4f} | {ens} |"
        )

    ra = data["rationale_ablation_dev"]
    lines += [
        "",
        "## 2. Conditioned-on-Rationale Dev Ablation (`rationale is not None`)",
        "",
        (
            f"2025 dev changed rows: **{ra['n_changed_rows']}** total — **{ra['n_with_rationale']}** "
            f"({ra['share_with_rationale']:.1%}) with Riot rationale, **{ra['n_without_rationale']}** without."
        ),
        "",
        "| Model | Changed (all) | With rationale (`is not None`) | Without rationale (`is None`) |",
        "|---|---|---|---|",
    ]
    for name, vals in ra["models"].items():
        ca, wr, wo = vals["changed_all"], vals["with_rationale"], vals["without_rationale"]
        wo_str = f"{wo['mean']:.3f} (n={wo['n_patches']})" if wo["mean"] is not None else "n/a"
        lines.append(
            f"| `{name}` | {ca['mean']:.3f} {_fmt_ci(ca['ci'])} | "
            f"{wr['mean']:.3f} {_fmt_ci(wr['ci'])} | {wo_str} |"
        )

    lines += ["", "## 3. Residualized Riot Intent vs. Pro Adoption", ""]
    for split_name, block in data["intent_adoption"].items():
        fit = block["unchanged_mr_fit"]
        lines += [
            f"### {split_name} (unchanged mean-reversion fit: Δ = {fit['intercept']:+.4f} {fit['slope']:+.4f} × prev_presence, n={fit['n_unchanged']:,})",
            "",
            "| Intent | Rows | Mean prev pres. | Raw mean Δ [95% CI] | Residualized mean Δ [95% CI] | Raw >0 / <0 | Resid >0 / <0 |",
            "|---|---|---|---|---|---|---|",
        ]
        for intent, v in block["by_intent"].items():
            lines.append(
                f"| `{intent}` | {v['n_rows']} | {v['mean_prev_presence']:.1%} | "
                f"{v['raw_mean_delta']:+.3f} {_fmt_ci(v['raw_patch_mean_ci'])} | "
                f"{v['resid_mean_delta']:+.3f} {_fmt_ci(v['resid_patch_mean_ci'])} | "
                f"{v['share_positive_raw']:.0%} / {v['share_negative_raw']:.0%} | "
                f"{v['share_positive_resid']:.0%} / {v['share_negative_resid']:.0%} |"
            )
        lines.append("")

    lines += ["## 4. A4 (Fearless Game-1) & D1 (Major-League) Eval-Only Sensitivity (2025 Dev)", ""]
    for vname, vblock in data["sensitivity_dev"].items():
        meta = vblock["meta"]
        tgt = meta.get("target_spearman_vs_primary")
        tgt_note = f", target ρ vs primary = {tgt['mean']:.3f}" if tgt else ""
        lines += [
            f"### {vname} ({meta['n_patches_scored']} patches{tgt_note})",
            "",
            "| Model | All [95% CI] | Changed [95% CI] | Unchanged [95% CI] |",
            "|---|---|---|---|",
        ]
        for mname, sc in vblock["models"].items():
            a, c, u = sc["all"], sc["changed"], sc["unchanged"]
            lines.append(
                f"| `{mname}` | {a['mean']:.3f} {_fmt_ci(a['ci'])} | "
                f"{c['mean']:.3f} {_fmt_ci(c['ci'])} | {u['mean']:.3f} {_fmt_ci(u['ci'])} |"
            )
        comp = vblock["comparisons"].get("lightgbm_vs_mean_reversion_all")
        if comp:
            lines += [
                "",
                (
                    f"- Paired `lightgbm_oof − mean_reversion` (all): "
                    f"**{comp['mean_difference']:+.3f} {_fmt_ci(comp['ci'])}** "
                    f"({comp['share_patches_a_better']:.0%} of {comp['n_patches']} patches)."
                ),
                "",
            ]
    if data.get("text_diagnostic"):
        lines += [
            "## 5. Forced-Training Text Diagnostic (`text_diagnostic_summary.csv`)",
            "",
            "| Arm | Epochs | All (mean ± seed sd) | Changed | Unchanged | |corr|/sd(base) |",
            "|---|---|---|---|---|---|",
        ]
        for r in data["text_diagnostic"]:
            lines.append(
                f"| `{r['arm']}` | {r['epochs']} | {r['all']:.3f} ± {r['sd_all_over_seeds']:.4f} "
                f"| {r['changed']:.3f} | {r['unchanged']:.3f} | {r['corr_rel']:.3f} |"
            )
        lines.append("")

    if data.get("attribution"):
        at = data["attribution"]
        lines += [
            "## 6. Leave-One-Line-Out Attribution (`text_B_modernbert_ft.jsonl`)",
            "",
            (
                f"Across **{at['n_lines']:,} gameplay lines** ({at['n_champion_patches']} changed "
                f"champion-patches, {at['n_patches']} patches): median `|weight|` = "
                f"**{at['median_abs_weight'] * 100:.4f} pp**, 95th percentile = "
                f"**{at['p95_abs_weight'] * 100:.4f} pp**, max = **{at['max_abs_weight'] * 100:.4f} pp**."
            ),
            "",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    pm = pd.read_csv(PATCH_MAP, dtype={"patch": str, "prev_patch": str})
    labels = pd.read_parquet(LABELS_DEV)
    games = pd.read_parquet(GAMES)

    payload = {
        "seed_variance": multi_seed_variance(RESULTS),
        "rationale_ablation_dev": rationale_ablation_dev(labels, pm),
        "intent_adoption": residualized_intent_adoption(labels, pm),
        "sensitivity_dev": sensitivity_rescoring_dev(labels, pm, games),
        "text_diagnostic": diagnostic_summary(DIAGNOSTIC_SUMMARY),
        "attribution": attribution_summary(ATTRIBUTION),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    OUT_MD.write_text(render_markdown(payload))
    print(f"wrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
