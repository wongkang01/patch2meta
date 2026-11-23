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
Writes data/predictions/llm_zeroshot.csv (or --out); finished patches are cached in data/baselines/cache/
(or --cache-dir), so a rerun after a disconnect only sends the patches not yet done.
"""

import argparse
from pathlib import Path

import pandas as pd

from patch2meta import llm
from patch2meta.labels.blocks import load_blocks, render
from patch2meta.schema import Prediction

OUT = Path("data/predictions/llm_zeroshot.csv")
CACHE = Path("data/baselines/cache")

SYSTEM = """You forecast professional League of Legends drafts. Presence is the share of pro games in which a \
champion is picked or banned. You get the patch notes that pro play is about to move to, and each champion's \
statistics on the previous pro patch. Predict, for every champion in the table, the change in presence from \
the previous pro patch to this one (a number between -1 and 1, usually within ±0.3). Think about direct \
buffs and nerfs, item, rune and objective changes that help or hurt champions, champions that gain when a \
rival or counter is nerfed, and regression for champions whose presence just jumped. Most champions move \
little; give every champion in the table a prediction, using its name exactly as written."""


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


def champion_table(stats: pd.DataFrame) -> str:
    cols = ["champion", "prev_main_role", "prev_presence", "prev_pick_rate", "prev_ban_rate", "prev_delta_1"]
    t = stats[cols].sort_values("prev_presence", ascending=False).copy()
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
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.list_models:
        for m in llm.list_models(llm.OPENROUTER, "qwen3"):
            if m["id"].endswith(":free"):
                schema_ok = "structured_outputs" in (m.get("supported_parameters") or [])
                print(f"{m['id']:50} context {m.get('context_length')}, structured outputs: {schema_ok}")
        return
    if not args.cutoff:
        ap.error("--cutoff is required")
    if args.backend == "openrouter" and not args.model:
        ap.error("--model is required for openrouter: pick a free Qwen3 id from --list-models")
    args.model = args.model or ("Qwen/Qwen3-8B" if args.backend == "vllm" else llm.DEFAULT_MODEL)
    args.base_url = args.base_url or (
        llm.OPENROUTER if args.backend == "openrouter" else "http://localhost:8000/v1"
    )
    args.max_tokens = args.max_tokens or (16000 if args.think else 4000)

    pm = pd.read_csv(args.pro_dir / "patch_map.csv", dtype={"patch": str, "prev_patch": str})
    stats = pd.read_parquet(args.pro_dir / "prepatch_stats.parquet")
    pm = pm[pm.kept & pm.prev_patch.notna() & (pd.to_datetime(pm.cut) > pd.Timestamp(args.cutoff))]
    by_patch: dict[str, list] = {}
    for b in load_blocks():
        if b.gameplay:
            by_patch.setdefault(b.patch, []).append(b)

    jobs, champs = [], {}
    for p in pm.itertuples():
        riot = (
            p.riot_patches_since_prev.split(";") if isinstance(p.riot_patches_since_prev, str) else [p.patch]
        )
        s = stats[stats.patch == p.patch]
        if s.empty:
            continue
        blocks = [b for r in riot for b in by_patch.get(r, [])]
        notes = "\n\n".join(render(b, max_lines=40) for b in blocks)
        user = (
            f"Pro play moves from patch {p.prev_patch} to patch {p.patch}. Patch notes for {', '.join(riot)}:\n\n"
            f"{notes}\n\nChampion statistics on patch {p.prev_patch}:\n\n{champion_table(s)}"
        )
        champs[p.patch] = sorted(s.champion)
        jobs.append((p.patch, llm.Job(f"p_{p.patch.replace('.', '_')}", SYSTEM, user)))

    print(f"{len(jobs)} pro patches with cut after {args.cutoff}: {', '.join(p for p, _ in jobs)}")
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

    cache = (
        args.cache_dir
        / f"llm_zeroshot_{args.model.replace('/', '_').replace(':', '_')}{'_think' if args.think else ''}.jsonl"
    )
    schemas = {job.custom_id: schema(champs[patch]) for patch, job in jobs}
    if args.backend in ("openrouter", "vllm"):
        results = llm.run_openai(
            [j for _, j in jobs],
            schemas.__getitem__,
            cache,
            model=args.model,
            base_url=args.base_url,
            max_tokens=args.max_tokens,
            think=args.think,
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
        got = {r["champion"]: r["delta_presence"] for r in out["predictions"]}
        missing = [c for c in champs[patch] if c not in got]
        if missing:
            print(f"  {patch}: {len(missing)} champions not predicted, set to 0")
        preds += [
            Prediction(
                model="llm_zeroshot", patch=patch, champion=c, pred_delta_presence=float(got.get(c, 0.0))
            ).model_dump()
            for c in champs[patch]
        ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(preds).to_csv(args.out, index=False)
    print(f"wrote {len(preds)} rows to {args.out}")


if __name__ == "__main__":
    main()
