"""Zero-shot LLM baseline: an LLM reads a pro patch's notes and pre-patch statistics and predicts
Δpresence for every champion.

Inputs per pro patch P, as for the text model: the gameplay change blocks (lines and rationale) of every Riot
patch in (P', P], champion, item, rune and system blocks alike, and each champion's pre-patch statistics from
prepatch_stats.parquet (main role, presence, pick and ban rate, last change in presence).

A model that saw P's pro games in training would leak the answer, so only patches whose cut(P) is after
--cutoff (the model's training cutoff) are predicted; score this file only on those patches. For Qwen3 use its
release date, 2025-04-29: the model cannot have seen anything after it, whatever its exact cutoff.

Default backend: a free Qwen3 model on OpenRouter (OPENROUTER_API_KEY in .env).
  uv run python -m patch2meta.baselines.llm_zeroshot --list-models      # free Qwen3 ids with their context
  uv run python -m patch2meta.baselines.llm_zeroshot --cutoff 2025-04-29 --model <id ending in :free>
       [--think] [--pro-dir data/processed] [--dry-run]
Free models allow 50 requests a day, enough for the 35 patches; a rerun only sends the patches not yet done.
Free Qwen3 on a Google Colab T4 GPU: notebooks/zeroshot_colab.ipynb serves Qwen/Qwen3-8B-AWQ with vLLM and runs
  --backend vllm --model Qwen/Qwen3-8B-AWQ --cache-dir <Drive folder> --out <Drive folder>/llm_zeroshot.csv
Anthropic: --backend anthropic --model claude-opus-5-5 --cutoff <its cutoff> [--direct].
Writes data/predictions/<--name>.csv (default llm_zeroshot.csv); finished patches are cached in
data/baselines/cache/ (or --cache-dir) under the run name, model and a hash of the prompt template, so a rerun
only sends the patches not yet done and a changed prompt never reuses old answers.

Contamination study (docs/analysis-plan.md §6): --all-patches predicts every kept pro patch, before and after
the model's cutoff; --anonymize scrubs champion and ability names (baselines/anonymize.py), e.g.
  --all-patches --model qwen/qwen3-32b --name zs_qwen3-32b_notes
  --all-patches --model qwen/qwen3-32b --name zs_qwen3-32b_anon --anonymize
"""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from patch2meta import llm
from patch2meta.baselines.anonymize import Anonymizer
from patch2meta.labels.blocks import load_blocks, render
from patch2meta.schema import Prediction

OUT = Path("data/predictions/llm_zeroshot.csv")
CACHE = Path("data/baselines/cache")

# The prompt lives in zeroshot_prompt.txt: a system part and a user template filled per patch.
PROMPT = Path(__file__).with_name("zeroshot_prompt.txt")


def load_prompt() -> tuple[str, str]:
    text = PROMPT.read_text(encoding="utf-8")
    system, user = text.split("=== user ===\n")
    return system.removeprefix("=== system ===\n").rstrip("\n"), user.rstrip("\n")


SYSTEM, USER = load_prompt()
PROMPT_HASH = hashlib.sha1((SYSTEM + USER).encode()).hexdigest()[:8]


def schema(champions: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "predictions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "champion": {"type": "string", "enum": champions},
                        "delta_presence": {"type": "number"},
                    },
                    "required": ["champion", "delta_presence"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["predictions"],
        "additionalProperties": False,
    }


def champion_table(stats: pd.DataFrame, names: dict[str, str] | None = None) -> str:
    cols = ["champion", "prev_main_role", "prev_presence", "prev_pick_rate", "prev_ban_rate", "prev_delta_1"]
    t = stats[cols].sort_values("prev_presence", ascending=False).copy()
    if names:
        t["champion"] = t["champion"].map(names)
    for c in cols[2:]:
        t[c] = t[c].round(3)
    return t.to_csv(index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", help="model training cutoff (Qwen3: release date 2025-04-29), YYYY-MM-DD")
    ap.add_argument("--pro-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--backend", choices=["openrouter", "vllm", "anthropic"], default="openrouter")
    ap.add_argument("--model", help="OpenRouter: a Qwen3 id ending in :free (see --list-models)")
    ap.add_argument(
        "--base-url", help="vllm: the server's OpenAI endpoint (default http://localhost:8000/v1)"
    )
    ap.add_argument("--list-models", action="store_true", help="openrouter: list free Qwen3 models and exit")
    ap.add_argument("--think", action="store_true", help="Qwen3 thinking mode")
    ap.add_argument(
        "--max-tokens", type=int, help="output tokens per patch (default 4000, 16000 with --think)"
    )
    ap.add_argument("--effort", default="medium", help="anthropic only")
    ap.add_argument("--direct", action="store_true", help="anthropic only: no batch")
    ap.add_argument("--cache-dir", type=Path, default=CACHE, help="where finished patches are cached")
    ap.add_argument("--name", default="llm_zeroshot", help="run name: the model column and the file name")
    ap.add_argument("--out", type=Path, help="default data/predictions/<name>.csv")
    ap.add_argument("--all-patches", action="store_true", help="every kept pro patch, ignoring --cutoff")
    ap.add_argument("--anonymize", action="store_true", help="champion and ability names scrubbed")
    ap.add_argument("--workers", type=int, default=1, help="openrouter, vllm: requests sent at once")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.list_models:
        for m in llm.list_models(llm.OPENROUTER, "qwen3"):
            if m["id"].endswith(":free"):
                schema_ok = "structured_outputs" in (m.get("supported_parameters") or [])
                print(f"{m['id']:50} context {m.get('context_length')}, structured outputs: {schema_ok}")
        return
    if not args.cutoff and not args.all_patches:
        ap.error("--cutoff is required (or --all-patches)")
    args.out = args.out or OUT.with_name(f"{args.name}.csv")
    if args.backend == "openrouter" and not args.model:
        ap.error("--model is required for openrouter: pick a free Qwen3 id from --list-models")
    args.model = args.model or ("Qwen/Qwen3-8B" if args.backend == "vllm" else llm.DEFAULT_MODEL)
    args.base_url = args.base_url or (
        llm.OPENROUTER if args.backend == "openrouter" else "http://localhost:8000/v1"
    )
    args.max_tokens = args.max_tokens or (16000 if args.think else 4000)

    pm = pd.read_csv(args.pro_dir / "patch_map.csv", dtype={"patch": str, "prev_patch": str})
    stats = pd.read_parquet(args.pro_dir / "prepatch_stats.parquet")
    pm = pm[pm.kept & pm.prev_patch.notna()]
    if not args.all_patches:
        pm = pm[pd.to_datetime(pm.cut) > pd.Timestamp(args.cutoff)]
    all_blocks = load_blocks()
    by_patch: dict[str, list] = {}
    for b in all_blocks:
        if b.gameplay:
            by_patch.setdefault(b.patch, []).append(b)
    anon = Anonymizer(sorted(stats.champion.unique()), all_blocks) if args.anonymize else None

    jobs, champs, names = [], {}, {}  # names[patch]: champion -> the name the model sees
    for p in pm.itertuples():
        riot = (
            p.riot_patches_since_prev.split(";") if isinstance(p.riot_patches_since_prev, str) else [p.patch]
        )
        s = stats[stats.patch == p.patch]
        if s.empty:
            continue
        blocks = [b for r in riot for b in by_patch.get(r, [])]
        mapping = anon.mapping(p.patch) if anon else {c: c for c in s.champion}
        rendered = [render(b, max_lines=40) for b in blocks]
        if anon:
            rendered = [
                anon.text(t, mapping, abilities=b.kind == "champion") for b, t in zip(blocks, rendered)
            ]
        fearless = s.prev_fearless_share.iloc[0]
        user = USER.format(
            prev_patch=p.prev_patch,
            patch=p.patch,
            riot_patches=", ".join(riot),
            fearless_share="unknown" if pd.isna(fearless) else f"{fearless:.0%}",
            notes="\n\n".join(rendered),
            champion_table=champion_table(s, mapping if anon else None),
        )
        champs[p.patch] = sorted(s.champion)
        names[p.patch] = {c: mapping[c] for c in champs[p.patch]}
        jobs.append((p.patch, llm.Job(f"p_{p.patch.replace('.', '_')}", SYSTEM, user)))

    which = "all kept pro patches" if args.all_patches else f"pro patches with cut after {args.cutoff}"
    print(f"{len(jobs)} {which}: {', '.join(p for p, _ in jobs)}")
    longest = max((len(j.system) + len(j.user) for _, j in jobs), default=0) / 3.5
    print(f"longest prompt ~{longest:,.0f} tokens; the model's context must exceed it plus --max-tokens")
    if args.backend == "anthropic":
        print(
            "estimate:",
            llm.estimate([j for _, j in jobs], args.model, out_tokens=8000, batch=not args.direct),
        )
    if args.dry_run or not jobs:
        if jobs:
            print("\n--- first request (start) ---\n" + jobs[0][1].user[:2500])
        return

    model_tag = args.model.replace("/", "_").replace(":", "_") + ("_think" if args.think else "")
    cache = args.cache_dir / f"{args.name}_{model_tag}_{PROMPT_HASH}.jsonl"
    schemas = {job.custom_id: schema(sorted(names[patch].values())) for patch, job in jobs}
    if args.backend in ("openrouter", "vllm"):
        results = llm.run_openai(
            [j for _, j in jobs],
            schemas.__getitem__,
            cache,
            model=args.model,
            base_url=args.base_url,
            max_tokens=args.max_tokens,
            think=args.think,
            workers=args.workers,
        )
    else:
        results = llm.run(
            [j for _, j in jobs],
            schemas.__getitem__,
            cache,
            model=args.model,
            effort=args.effort,
            batch=not args.direct,
        )
    preds = []
    for patch, job in jobs:
        out = results.get(job.custom_id)
        if out is None:
            print(f"  {patch}: no result; rerun to retry")
            continue
        back = {v: k for k, v in names[patch].items()}  # the name the model saw -> champion
        got: dict[str, float] = {}
        for r in out["predictions"]:
            got.setdefault(back.get(r["champion"], r["champion"]), r["delta_presence"])
        missing = [c for c in champs[patch] if c not in got]
        if missing:
            print(f"  {patch}: {len(missing)} champions not predicted, set to 0")
        preds += [
            Prediction(
                model=args.name, patch=patch, champion=c, pred_delta_presence=float(got.get(c, 0.0))
            ).model_dump()
            for c in champs[patch]
        ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(preds).to_csv(args.out, index=False)
    print(f"wrote {len(preds)} rows to {args.out}")


if __name__ == "__main__":
    main()
