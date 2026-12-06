"""System 1 benchmark: TypeSafe Jev vs Qwen3-32B on block labelling and 2025 dev forecasting.

Calls OpenRouter's Decisions API (`POST /api/alpha/decisions`, model `~typesafe/jev-latest`) and caches every
reply locally under `data/labels/` and `data/baselines/cache/`. Only the 100-block sample
(`human_labels.jsonl`, `gold_labels.jsonl`) and 2025 dev labels (`data/processed/labels.parquet`) are read;
the frozen 2026 test set is never opened because `jev-1.14-20261014` postdates every test patch.

Usage: uv run python -m patch2meta.eval.jev [--workers 8]
Writes data/results/jev_system1.json.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.stats import spearmanr

from patch2meta.baselines.anonymize import Anonymizer
from patch2meta.baselines.llm_zeroshot import SYSTEM, USER, champion_table
from patch2meta.eval.bootstrap import paired_difference, patch_ci
from patch2meta.eval.load import RESULTS
from patch2meta.eval.metrics import PRED, patch_spearman, patch_topk_precision
from patch2meta.labels.agree import kappa
from patch2meta.labels.blocks import ALLOWED, GUIDELINE, load_blocks, render

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_MODEL = "~typesafe/jev-latest"
PROCESSED = Path("data/processed")
OUT = RESULTS / "jev_system1.json"

LABEL_CACHE = Path("data/labels/jev_100_cache.jsonl")
DEV_NORMAL_CACHE = Path("data/baselines/cache/jev_dev_normal.jsonl")
DEV_ANON_CACHE = Path("data/baselines/cache/jev_dev_anon.jsonl")

CHANGE_TYPE_CRITERIA = {
    "number_tweak": (
        "Only numeric values change (damage, ratios, cooldowns, costs, base stats, durations, ranges, "
        "or numeric caps on existing effects)."
    ),
    "mechanic": (
        "How something works changes: a new or removed effect, interaction, targeting rule, recast, "
        "or scaling type. Mixed numbers + mechanic is mechanic."
    ),
    "rework": (
        "Several abilities are redesigned at once, or Riot calls it a rework, relaunch, VGU, or kit update "
        "(changes what abilities do, not just numbers)."
    ),
    "bug_fix": (
        "Every gameplay line is a bug fix (or only cosmetic/UI lines and bug fixes). "
        "If a balance change is also present, label the balance change instead."
    ),
    "item": "Item block with any gameplay balance/mechanic change (not solely bug fixes).",
    "rune": "Rune block with any gameplay balance/mechanic change (not solely bug fixes).",
    "map_objective": (
        "System block (objectives, map, minions, turrets, economy, summoner spells, combat rules, "
        "base stats) with any gameplay change (not solely bug fixes)."
    ),
}

INTENT_CRITERIA = {
    "buff": (
        "Riot states the target gets stronger, or (when no rationale) all numeric/gameplay lines point to "
        "making it stronger."
    ),
    "nerf": (
        "Riot states the target gets weaker, or (when no rationale) all numeric/gameplay lines point to "
        "making it weaker."
    ),
    "shift": (
        "Riot explicitly states power moves without a net direction (e.g., early to late, role/build shift, "
        "damage to durability). If Riot states a net buff or nerf, use buff/nerf instead."
    ),
    "fix_qol": (
        "Bug fixes, clarity, quality of life, consistency, or tooltip/visual cleanup with no stated power goal."
    ),
    "unclear": (
        "No rationale and lines point both ways, or rationale names no direction, or rework with no stated "
        "direction or shift."
    ),
}

FORECAST_CRITERIA = [
    "Large decrease in pro presence (major nerf or strong regression from high presence)",
    "Moderate decrease in pro presence",
    "Small decrease in pro presence",
    "No meaningful change in pro presence",
    "Small increase in pro presence",
    "Moderate increase in pro presence",
    "Large increase in pro presence (major buff or rework)",
]


def label_questions(kind: str) -> dict:
    """Typed choice questions for one block, with change_type restricted to ALLOWED[kind]."""
    allowed_types = sorted(t.value for t in ALLOWED[kind])
    return {
        "change_type": {
            "type": "choice",
            "instructions": f"Pick the change_type for this {kind} block following the guideline.",
            "criteria": {k: CHANGE_TYPE_CRITERIA[k] for k in allowed_types},
        },
        "intent": {
            "type": "choice",
            "instructions": "Pick Riot's stated intent for this block following the guideline.",
            "criteria": INTENT_CRITERIA,
        },
    }


def _load_jsonl_cache(path: Path, key: str) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row[key]] = row
    return out


def _post_decision(api_key: str, payload: dict, timeout: float = 120.0) -> tuple[dict, float]:
    t0 = time.perf_counter()
    for attempt in range(3):
        r = httpx.post(
            DECISIONS_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=timeout,
        )
        if r.status_code == 200:
            return r.json(), round(time.perf_counter() - t0, 4)
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


def run_labelling(model: str, workers: int, api_key: str | None) -> dict:
    """Evaluate Jev vs Qwen3-32B on the 100-block gold and blind human label sets."""
    guideline_text = GUIDELINE.read_text()
    human = {
        r["block_id"]: r
        for r in map(json.loads, (PROCESSED / "human_labels.jsonl").read_text().splitlines())
    }
    gold = {
        r["block_id"]: r
        for r in map(json.loads, (PROCESSED / "gold_labels.jsonl").read_text().splitlines())
    }
    qwen = {
        r["block_id"]: r
        for r in map(json.loads, (PROCESSED / "block_labels.jsonl").read_text().splitlines())
        if r["labeller"] == "qwen/qwen3-32b"
    }
    blocks = {b.block_id: b for b in load_blocks()}

    LABEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    done = _load_jsonl_cache(LABEL_CACHE, "block_id")
    todo = [bid for bid in sorted(human) if bid not in done]
    if todo:
        if not api_key:
            raise SystemExit("put OPENROUTER_API_KEY=... in .env to run uncached Jev labelling calls")

        def one(bid: str) -> dict:
            b = blocks[bid]
            state = (
                "You label League of Legends patch-note blocks for a research dataset. "
                "Follow the guideline below exactly. Judge only from the text of the notes, "
                "never from what you know about later patches or metas.\n\n"
                f"=== LABELLING GUIDELINE ===\n{guideline_text}\n\n"
                f"=== PATCH-NOTE BLOCK (kind={b.kind}) ===\n{render(b)}"
            )
            data, dt = _post_decision(
                api_key, {"model": model, "state": state, "questions": label_questions(b.kind)}, timeout=60.0
            )
            return {
                "block_id": b.block_id,
                "kind": b.kind,
                "model": data.get("model"),
                "latency_s": dt,
                "usage": data.get("usage"),
                "answers": data["answers"],
            }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(one, todo):
                with LABEL_CACHE.open("a") as f:
                    f.write(json.dumps(res) + "\n")
                done[res["block_id"]] = res

    rows = []
    for bid in sorted(human):
        j, q, h, g = done[bid], qwen[bid], human[bid], gold[bid]
        j_ct = j["answers"]["change_type"]["choice"]
        j_in = j["answers"]["intent"]["choice"]
        j_ct_p = j["answers"]["change_type"]["probabilities"][j_ct]
        j_in_p = j["answers"]["intent"]["probabilities"][j_in]
        rows.append(
            {
                "block_id": bid,
                "human_ct": h["change_type"],
                "human_in": h["intent"],
                "gold_ct": g["change_type"],
                "gold_in": g["intent"],
                "qwen_ct": q["change_type"],
                "qwen_in": q["intent"],
                "qwen_conf": float(q["confidence"]),
                "jev_ct": j_ct,
                "jev_in": j_in,
                "jev_ct_p": float(j_ct_p),
                "jev_in_p": float(j_in_p),
                "jev_joint_p": float(j_ct_p * j_in_p),
                "jev_cost": float((j.get("usage") or {}).get("cost", 0.0)),
                "jev_latency_s": float(j["latency_s"]),
                "jev_model": j.get("model"),
            }
        )
    df = pd.DataFrame(rows)

    def _eval_ref(ref_ct: str, ref_in: str) -> dict:
        out = {}
        for name, ct_col, in_col, joint_p, in_p in [
            ("qwen3_32b", "qwen_ct", "qwen_in", "qwen_conf", "qwen_conf"),
            ("jev", "jev_ct", "jev_in", "jev_joint_p", "jev_in_p"),
        ]:
            ct_ok = (df[ref_ct] == df[ct_col]).astype(float)
            in_ok = (df[ref_in] == df[in_col]).astype(float)
            both_ok = ct_ok * in_ok
            sel = {}
            for cov in (0.6, 0.7, 0.8, 0.9):
                k = round(cov * len(df))
                sel[f"cov_{int(cov * 100)}"] = round(float(in_ok.iloc[df[in_p].argsort()[::-1][:k]].mean()), 4)
            out[name] = {
                "change_type_acc": round(float(ct_ok.mean()), 4),
                "change_type_kappa": round(float(kappa(df[ref_ct], df[ct_col])), 4),
                "intent_acc": round(float(in_ok.mean()), 4),
                "intent_kappa": round(float(kappa(df[ref_in], df[in_col])), 4),
                "both_exact_acc": round(float(both_ok.mean()), 4),
                "joint_brier": round(float(np.mean((df[joint_p] - both_ok) ** 2)), 4),
                "intent_brier": round(float(np.mean((df[in_p] - in_ok) ** 2)), 4),
                "intent_selective_acc": sel,
            }
        return out

    return {
        "n_blocks": len(df),
        "jev_model": sorted(df["jev_model"].dropna().unique().tolist()),
        "jev_cost_usd": round(float(df["jev_cost"].sum()), 5),
        "jev_median_latency_s": round(float(df["jev_latency_s"].median()), 3),
        "vs_gold": _eval_ref("gold_ct", "gold_in"),
        "vs_human": _eval_ref("human_ct", "human_in"),
    }


def _run_dev_arm(
    pm_dev: pd.DataFrame,
    stats: pd.DataFrame,
    by_patch: dict[str, list],
    anon: Anonymizer | None,
    cache_path: Path,
    model: str,
    workers: int,
    api_key: str | None,
) -> tuple[pd.DataFrame, dict]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_jsonl_cache(cache_path, "patch")
    jobs = []
    for p in pm_dev.itertuples():
        if p.patch in done:
            continue
        riot = (
            p.riot_patches_since_prev.split(";") if isinstance(p.riot_patches_since_prev, str) else [p.patch]
        )
        s = stats[stats.patch == p.patch]
        blocks = [b for r in riot for b in by_patch.get(r, [])]
        mapping = anon.mapping(p.patch) if anon else {c: c for c in s.champion}
        inv_names = {v: k for k, v in mapping.items()}
        rendered = [render(b, max_lines=40) for b in blocks]
        if anon:
            rendered = [
                anon.text(t, mapping, abilities=b.kind == "champion") for b, t in zip(blocks, rendered)
            ]
        fearless = s.prev_fearless_share.iloc[0]
        state = SYSTEM + "\n\n" + USER.format(
            prev_patch=p.prev_patch,
            patch=p.patch,
            riot_patches=", ".join(riot),
            fearless_share=f"{fearless:.0%}",
            notes="\n\n".join(rendered) or "(no gameplay changes)",
            champion_table=champion_table(s, mapping if anon else None),
        )
        questions = {
            mapping[c]: {
                "type": "score",
                "instructions": (
                    f"Forecast the change in pro presence (delta_presence) for {mapping[c]} "
                    f"from patch {p.prev_patch} to {p.patch}."
                ),
                "criteria": FORECAST_CRITERIA,
            }
            for c in sorted(s.champion.unique())
        }
        jobs.append({"patch": p.patch, "state": state, "questions": questions, "inv_names": inv_names})

    if jobs:
        if not api_key:
            raise SystemExit("put OPENROUTER_API_KEY=... in .env to run uncached Jev dev forecasting calls")

        def one(job: dict) -> dict:
            data, dt = _post_decision(
                api_key, {"model": model, "state": job["state"], "questions": job["questions"]}
            )
            inv = job["inv_names"]
            return {
                "patch": job["patch"],
                "model": data.get("model"),
                "latency_s": dt,
                "usage": data.get("usage"),
                "scores": {inv[k]: v["score"] for k, v in data["answers"].items()},
                "confidences": {inv[k]: v["confidence"] for k, v in data["answers"].items()},
            }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(one, jobs):
                with cache_path.open("a") as f:
                    f.write(json.dumps(res) + "\n")
                done[res["patch"]] = res

    rows = [
        {"patch": patch, "champion": champ, PRED: float(sc) - 3.0}
        for patch, r in sorted(done.items())
        for champ, sc in r["scores"].items()
    ]
    meta = {
        "n_patches": len(done),
        "cost_usd": round(sum(float((r.get("usage") or {}).get("cost", 0.0)) for r in done.values()), 5),
        "median_latency_s": round(float(pd.Series([r["latency_s"] for r in done.values()]).median()), 3),
        "model": sorted({r.get("model") for r in done.values() if r.get("model")}),
    }
    return pd.DataFrame(rows), meta


def _score_model(preds: pd.DataFrame, dev_lbl: pd.DataFrame, patches: set[str] | None = None) -> tuple[dict, dict]:
    d = dev_lbl.merge(preds[["patch", "champion", PRED]], on=["patch", "champion"])
    if patches is not None:
        d = d[d["patch"].isin(patches)]
    sp_all, _ = patch_spearman(d)
    sp_chg, _ = patch_spearman(d[d["changed"]])
    sp_unc, _ = patch_spearman(d[~d["changed"]])
    ris, fal = patch_topk_precision(d)
    summary = {
        "n_patches": len(sp_all),
        "all": {"mean": round(float(sp_all.mean()), 4), "ci": [round(x, 4) for x in patch_ci(sp_all)]},
        "changed": {"mean": round(float(sp_chg.mean()), 4), "ci": [round(x, 4) for x in patch_ci(sp_chg)]},
        "unchanged": {"mean": round(float(sp_unc.mean()), 4), "ci": [round(x, 4) for x in patch_ci(sp_unc)]},
        "top10_risers": round(float(ris.mean()), 4),
        "top10_fallers": round(float(fal.mean()), 4),
    }
    return summary, {"all": sp_all, "changed": sp_chg, "unchanged": sp_unc}


def _round_diff(res: dict) -> dict:
    return {
        "mean_difference": round(res["mean_difference"], 4),
        "ci": [round(x, 4) for x in res["ci"]],
        "n_patches": res["n_patches"],
        "share_patches_a_better": round(res["share_patches_a_better"], 4),
    }


def run_dev_forecasting(model: str, workers: int, api_key: str | None) -> dict:
    """Evaluate Jev (normal and anonymised) on 2025 dev against LightGBM, ModernBERT FT and Qwen3-32B."""
    pm = pd.read_csv(PROCESSED / "patch_map.csv", dtype={"patch": str, "prev_patch": str})
    pm_dev = pm[pm.kept & (pm.split == "dev") & pm.prev_patch.notna()].sort_values("cut")
    stats = pd.read_parquet(PROCESSED / "prepatch_stats.parquet")
    dev_lbl = pd.read_parquet(PROCESSED / "labels.parquet")
    dev_lbl = dev_lbl[dev_lbl["patch"].isin(set(pm_dev["patch"])) & (~dev_lbl["new_champion"])].copy()

    all_blocks = load_blocks()
    by_patch: dict[str, list] = {}
    for b in all_blocks:
        if b.gameplay:
            by_patch.setdefault(b.patch, []).append(b)
    anon = Anonymizer(sorted(stats.champion.unique()), all_blocks)

    jev_norm, norm_meta = _run_dev_arm(pm_dev, stats, by_patch, None, DEV_NORMAL_CACHE, model, workers, api_key)
    jev_anon, anon_meta = _run_dev_arm(pm_dev, stats, by_patch, anon, DEV_ANON_CACHE, model, workers, api_key)

    preds = {
        "lightgbm": pd.read_csv("data/predictions/lightgbm_oof.csv", dtype={"patch": str}),
        "modernbert_ft": pd.read_csv("data/predictions/text_B_modernbert_ft.csv", dtype={"patch": str}),
        "qwen3_8b_qlora": pd.read_csv("data/predictions/text_qlora_qwen3_8b.csv", dtype={"patch": str}),
        "qwen3_32b_zeroshot": pd.read_csv("data/predictions/llm_zeroshot.csv", dtype={"patch": str}),
        "jev": jev_norm,
        "jev_anon": jev_anon,
    }
    post_qwen = set(preds["qwen3_32b_zeroshot"]["patch"].unique()) & set(pm_dev["patch"])

    dev24, s24 = {}, {}
    for name in ("lightgbm", "modernbert_ft", "qwen3_8b_qlora", "jev", "jev_anon"):
        dev24[name], s24[name] = _score_model(preds[name], dev_lbl)

    dev15, s15 = {}, {}
    for name in ("lightgbm", "modernbert_ft", "qwen3_32b_zeroshot", "jev", "jev_anon"):
        dev15[name], s15[name] = _score_model(preds[name], dev_lbl, post_qwen)

    # Exploratory 50/50 within-patch z-score blend on 24 dev changed rows
    blend_out = {}
    chg = dev_lbl[dev_lbl["changed"]].merge(
        preds["lightgbm"][["patch", "champion", PRED]].rename(columns={PRED: "lgbm"}), on=["patch", "champion"]
    )
    for jname, jdf in (("jev", jev_norm), ("jev_anon", jev_anon)):
        m = chg.merge(jdf[["patch", "champion", PRED]].rename(columns={PRED: "j"}), on=["patch", "champion"])
        corr = float(spearmanr(m["lgbm"], m["j"]).statistic)
        m["z_l"] = m.groupby("patch")["lgbm"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
        m["z_j"] = m.groupby("patch")["j"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
        m[PRED] = 0.5 * m["z_l"] + 0.5 * m["z_j"]
        sp_b, _ = patch_spearman(m)
        blend_out[f"lgbm_plus_{jname}"] = {
            "corr_with_lgbm": round(corr, 4),
            "changed_mean": round(float(sp_b.mean()), 4),
            "changed_ci": [round(x, 4) for x in patch_ci(sp_b)],
            "vs_lgbm": _round_diff(paired_difference(sp_b, s24["lightgbm"]["changed"])),
        }

    return {
        "meta": {"normal": norm_meta, "anon": anon_meta},
        "dev_24_patches": dev24,
        "dev_15_post_qwen_patches": dev15,
        "paired_differences": {
            "jev_minus_qwen3_32b_15p_all": _round_diff(
                paired_difference(s15["jev"]["all"], s15["qwen3_32b_zeroshot"]["all"])
            ),
            "jev_minus_qwen3_32b_15p_changed": _round_diff(
                paired_difference(s15["jev"]["changed"], s15["qwen3_32b_zeroshot"]["changed"])
            ),
            "jev_anon_minus_qwen3_32b_15p_changed": _round_diff(
                paired_difference(s15["jev_anon"]["changed"], s15["qwen3_32b_zeroshot"]["changed"])
            ),
            "jev_minus_jev_anon_24p_all": _round_diff(
                paired_difference(s24["jev"]["all"], s24["jev_anon"]["all"])
            ),
            "jev_minus_jev_anon_24p_changed": _round_diff(
                paired_difference(s24["jev"]["changed"], s24["jev_anon"]["changed"])
            ),
            "jev_minus_lgbm_24p_all": _round_diff(
                paired_difference(s24["jev"]["all"], s24["lightgbm"]["all"])
            ),
            "jev_minus_lgbm_24p_changed": _round_diff(
                paired_difference(s24["jev"]["changed"], s24["lightgbm"]["changed"])
            ),
            "jev_minus_modernbert_24p_changed": _round_diff(
                paired_difference(s24["jev"]["changed"], s24["modernbert_ft"]["changed"])
            ),
        },
        "exploratory_changed_blend": blend_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    load_dotenv(Path.cwd() / ".env")
    api_key = os.environ.get("OPENROUTER_API_KEY")

    out = {
        "note": (
            "LLM vs System 1 comparison (Qwen3-32B vs TypeSafe Jev 1.14 via OpenRouter Decisions API). "
            "Forecasting is evaluated on 2025 dev only; the frozen 2026 test set is never read."
        ),
        "labelling_100_blocks": run_labelling(args.model, args.workers, api_key),
        "forecasting_2025_dev": run_dev_forecasting(args.model, args.workers, api_key),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
