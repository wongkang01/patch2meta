"""Tier B: fine-tune the selected encoder end to end with the selected fusion head (Kaggle / Colab GPU).

Settings (design, encoder, w_changed, lam) come from src/patch2meta/models/text/selection.json (Tier-A CV); there is
no CV here. Per seed, two fits:
  --fit train      train rows 2020-2024 -> predictions for dev rows (2025)
  --fit trainval   train+dev rows 2020-2025 -> predictions for test and split-none rows (26.22, ...), and a
                   checkpoint (encoder + head + scaler) in <out>/checkpoints/trainval/seed<k>/
                   (seed 0's train fit is also saved, in checkpoints/train/seed0/, for dev-row attribution)

Input: one sequence per row, C1 order: own changes, ability text, then the patch's top item/rune/system
blocks. If it exceeds --max-length tokens the system part is cut first, then the ability part; the own
part is kept whole up to the limit.

fp16 autocast with a GradScaler on CUDA; gradient clipping at 1.0; a non-finite loss stops the run with an
error (relaunch with --fp32). The loss is logged every step with --smoke and every 50 steps otherwise.

Usage: python -m patch2meta.models.text.finetune --fit train --seed 0 [--smoke] [--out data/tierb]
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from patch2meta.models.text import data as D
from patch2meta.models.text.cv import FROM_YEAR, SELECTION, train_mask
from patch2meta.models.text.embed import ENCODERS, device
from patch2meta.models.text.heads import AUX_WEIGHTS, HUBER_DELTA, Head, ranknet, score_frame
from patch2meta.models.text.inputs import SYSTEM_OUT

ENC_LR, HEAD_LR = 2e-5, 1e-3
ROWS_PER_STEP = 16  # rows of one patch per micro-batch
ACCUM = 2


def system_text(df: pd.DataFrame, k: int = D.SYSTEM_TOPK) -> pd.Series:
    blocks = pd.read_parquet(SYSTEM_OUT)
    top = {
        p: "\n".join(g.sort_values("n_lines", ascending=False, kind="stable")["text"].head(k))
        for p, g in blocks.groupby("patch")
    }
    return df["patch"].map(top).fillna("")


class Encoded:
    """Token ids per row with the C1 truncation rule (cut system, then ability)."""

    def __init__(self, tok, df: pd.DataFrame, max_length: int):
        self.tok, self.max_length = tok, max_length
        sys_text = system_text(df)
        self.ids = [self.encode(o, a, s) for o, a, s in zip(df["own"], df["ability"], sys_text)]

    def encode(self, own: str, ability: str, system: str) -> list[int]:
        budget = self.max_length - 2
        parts = []
        for text in (own, ability, system):
            ids = self.tok(text, add_special_tokens=False)["input_ids"][: max(budget, 0)]
            budget -= len(ids) + 1
            parts.append(ids)
            if budget <= 0:
                break
        sep = [self.tok.sep_token_id]
        body = [t for p in parts for t in (*p, *sep)][: self.max_length - 1]
        return [self.tok.cls_token_id, *body]

    def batch(self, idx: np.ndarray, dev) -> dict:
        seqs = [self.ids[i] for i in idx]
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), self.tok.pad_token_id)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s)
            mask[j, : len(s)] = 1
        return {"input_ids": ids.to(dev), "attention_mask": mask.to(dev)}


class Model(nn.Module):
    def __init__(self, encoder: str, n_num: int, residual: bool, aux: bool):
        super().__init__()
        # float32 master weights: transformers 5 loads DeBERTa-v3 in its checkpoint dtype (float16), and
        # AdamW on float16 weights turns every parameter into NaN (eps underflows). fp16 only via autocast.
        self.encoder = AutoModel.from_pretrained(encoder, dtype=torch.float32)
        self.head = Head(self.encoder.config.hidden_size + n_num, residual, aux)

    def forward(self, batch: dict, num: torch.Tensor):
        hidden = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(torch.cat([pooled.float(), num], dim=1))


def steps_for(patches: np.ndarray, rng) -> list[np.ndarray]:
    """Micro-batches of up to ROWS_PER_STEP rows, each from a single patch, in random order."""
    out = []
    for idx in pd.Series(np.arange(len(patches))).groupby(patches).indices.values():
        idx = rng.permutation(idx)
        out += [idx[i : i + ROWS_PER_STEP] for i in range(0, len(idx), ROWS_PER_STEP)]
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", choices=["train", "trainval"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="500 rows, 1 epoch, log every step")
    ap.add_argument("--aux", action="store_true", help="multi-task head (ablation)")
    ap.add_argument("--out", type=Path, default=Path("data/tierb"))
    ap.add_argument(
        "--encoder", help="override the selected encoder (e.g. a small one for a local smoke test)"
    )
    args = ap.parse_args()

    sel = json.loads(SELECTION.read_text())
    design, enc_name = sel["design"], args.encoder or ENCODERS[sel["encoder"]]
    residual = design == "B"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = device()
    fp16 = dev.type == "cuda" and not args.fp32

    df = D.load_frame()
    if args.fit == "train":
        train, pred_rows = train_mask(df, 2025, FROM_YEAR, ("train",)), (df["split"] == "dev").to_numpy()
    else:
        train, pred_rows = train_mask(df, None, FROM_YEAR), df["split"].isin(["test", "none"]).to_numpy()
    if args.smoke:
        train = train & (np.cumsum(train) <= 500)
        pred_rows = pred_rows & (np.cumsum(pred_rows) <= 200)
        args.epochs = 1
    cols = [*D.CONTEXT, "base"] if residual else D.a_columns(df)
    scaler_stats = D.fit_numeric(df, cols, train) if design != "T" else None
    num = torch.from_numpy(
        D.apply_numeric(df, scaler_stats) if scaler_stats else np.zeros((len(df), 0), np.float32)
    )
    tok = AutoTokenizer.from_pretrained(enc_name)
    enc = Encoded(tok, df, args.max_length)
    model = Model(enc_name, num.shape[1], residual, args.aux).to(dev)

    y = df["delta_presence"].to_numpy(dtype=float)
    base = np.nan_to_num(df["base"].to_numpy(dtype=float))
    target = y - base if residual else y
    y_scale = float(np.std(target[train]))
    changed = df["changed"].fillna(False).to_numpy(bool)
    w = df["weight"].to_numpy(dtype=float)
    w = np.where(train, w / np.nanmean(w[train]) * np.where(changed, sel["w_changed"], 1.0), 0)
    aux_t = df["aux_type"].fillna(-1).to_numpy(np.int64)
    aux_i = df["aux_intent"].fillna(-1).to_numpy(np.int64)
    tr = np.flatnonzero(train)
    patches = df["patch"].to_numpy()

    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": ENC_LR},
            {"params": model.head.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=0.01,
    )
    n_steps = math.ceil(len(steps_for(patches[tr], rng)) / ACCUM) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * n_steps), n_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
    print(
        f"{design} {enc_name} fit={args.fit} seed={args.seed}: {len(tr)} train rows, "
        f"{pred_rows.sum()} to predict, {n_steps} optimizer steps, fp16={fp16}",
        flush=True,
    )

    t0, step = time.time(), 0
    for epoch in range(args.epochs):
        model.train()
        micro = steps_for(patches[tr], rng)
        for k, local in enumerate(micro):
            idx = tr[local]
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                pred, logits = model(enc.batch(idx, dev), num[idx].to(dev))
            pred = pred.float()
            wi = t(w[idx])
            loss = (
                nn.functional.huber_loss(pred, t(target[idx] / y_scale), reduction="none", delta=HUBER_DELTA)
                * wi
            ).sum() / wi.sum()
            if sel["lam"]:
                final = pred * y_scale + (t(base[idx]) if residual else 0)
                loss = loss + sel["lam"] * ranknet(final, t(y[idx]))
            if args.aux:
                for j, tg in enumerate((aux_t[idx], aux_i[idx])):
                    m = tg >= 0
                    if m.any():
                        loss = loss + AUX_WEIGHTS[j] * nn.functional.cross_entropy(
                            logits[j].float()[t(m, torch.bool)], t(tg[m], torch.long)
                        )
            if not torch.isfinite(loss):
                bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
                raise SystemExit(
                    f"non-finite loss at epoch {epoch} micro-step {k}: pred finite "
                    f"{bool(torch.isfinite(pred).all())}, weights sum {float(wi.sum()):.3g}, "
                    f"{len(bad)} non-finite parameters {bad[:3]}; relaunch with --fp32"
                )
            scaler.scale(loss / ACCUM).backward()
            if (k + 1) % ACCUM == 0 or k + 1 == len(micro):
                scaler.unscale_(opt)
                bad_g = [
                    n
                    for n, p in model.named_parameters()
                    if p.grad is not None and not torch.isfinite(p.grad).all()
                ]
                if bad_g and not fp16:
                    raise SystemExit(
                        f"non-finite gradients at step {step}: {len(bad_g)} params, e.g. {bad_g[:4]}"
                    )
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
                step += 1
                if args.smoke or step % 50 == 0:
                    print(
                        f"  epoch {epoch} step {step}/{n_steps} loss {loss.item():.4f} "
                        f"{time.time() - t0:.0f}s",
                        flush=True,
                    )

    model.eval()
    rows = np.flatnonzero(pred_rows)
    out = np.zeros(len(rows))
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            idx = rows[i : i + 64]
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                p, _ = model(enc.batch(idx, dev), num[idx].to(dev))
            out[i : i + len(idx)] = p.float().cpu().numpy() * y_scale + (base[idx] if residual else 0)
    args.out.mkdir(parents=True, exist_ok=True)
    pred_df = df.loc[rows, ["patch", "champion"]].assign(pred=out, seed=args.seed, fit=args.fit)
    pred_df.to_csv(args.out / f"pred_{args.fit}_seed{args.seed}.csv", index=False)
    if args.fit == "train" and not args.smoke:
        s = score_frame(patches[rows], y[rows], changed[rows], out)
        print(f"dev (all+changed)/2 = {s:.3f}")
    # trainval fits: every seed (the release checkpoint); train fits: seed 0 only (dev-row attribution)
    if not args.smoke and (args.fit == "trainval" or args.seed == 0):
        ck = args.out / "checkpoints" / args.fit / f"seed{args.seed}"
        model.encoder.save_pretrained(ck / "encoder")
        tok.save_pretrained(ck / "encoder")
        torch.save(
            {"head": model.head.state_dict(), "y_scale": y_scale, "n_num": num.shape[1]}, ck / "head.pt"
        )
        (ck / "feature_scaler.json").write_text(json.dumps(scaler_stats))
        (ck / "config.json").write_text(
            json.dumps(
                {
                    "design": design,
                    "encoder": enc_name,
                    "w_changed": sel["w_changed"],
                    "lam": sel["lam"],
                    "max_length": args.max_length,
                    "aux": args.aux,
                    "seed": args.seed,
                    "numeric_columns": cols,
                    "system_topk": D.SYSTEM_TOPK,
                    "data": "changes.jsonl v5, pro data v2, ability_text (parquet), Fearless leak fix",
                },
                indent=2,
            )
        )
        print("saved", ck)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
