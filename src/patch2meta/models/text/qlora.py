"""Qwen3-8B QLoRA on the residual target (docs/tasks/person-4-text-models.md step 3, run last).

The 8B model is loaded in 4-bit NF4 (bitsandbytes) with LoRA adapters (peft) on every attention and MLP
projection; only the adapters and a small regression head train. Design B, as selected by the encoder CV:
the head reads the last token's hidden state plus the same numeric context and predicts y - LightGBM
base; final = base + correction, with the head's output layer starting at zero.

Training rows (to fit a free T4): every changed row plus a seeded UNCHANGED_FRAC sample of unchanged rows,
whose loss weight is scaled by 1 / UNCHANGED_FRAC so the two groups keep their weight in the objective.
Every row of the predicted splits is still predicted. Per seed, as for the encoders:
  --fit train      train rows 2020-2024 -> dev predictions
  --fit trainval   train+dev rows 2020-2025 -> test and split-none predictions, and the LoRA adapter + head

Input: a short prompt with the champion's own changes, its ability text, then the patch's top system
blocks, cut to --max-length tokens (system first, then ability).

Needs a CUDA GPU (bitsandbytes 4-bit). Writes <out>/pred_<fit>_seed<k>.csv like finetune.py, so
collect.py --tierb <out> --name text_qlora_qwen3_8b --no-release turns them into prediction files.
Usage: python -m patch2meta.models.text.qlora --fit train --seed 0 [--smoke] [--out data/qlora]
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from patch2meta.models.text import data as D
from patch2meta.models.text.cv import FROM_YEAR, SELECTION, train_mask
from patch2meta.models.text.finetune import system_text
from patch2meta.models.text.heads import HUBER_DELTA, Head

MODEL = "Qwen/Qwen3-8B"
UNCHANGED_FRAC = 0.2
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_LR, HEAD_LR = 1e-4, 1e-3
MICRO, ACCUM = 4, 8  # 32 rows per optimizer step


def prompt_ids(tok, champion: str, own: str, ability: str, system: str, max_length: int) -> list[int]:
    head = tok(f"Champion: {champion}\nPatch changes:\n", add_special_tokens=False)["input_ids"]
    parts = [head]
    budget = max_length - len(head)
    for title, text in (("", own), ("\nAbilities:\n", ability), ("\nOther changes this patch:\n", system)):
        ids = tok(title + text, add_special_tokens=False)["input_ids"][: max(budget, 0)]
        parts.append(ids)
        budget -= len(ids)
        if budget <= 0:
            break
    return [t for p in parts for t in p][:max_length]


class QwenRegressor(nn.Module):
    def __init__(self, n_num: int, residual: bool):
        super().__init__()
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModel, BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        base = AutoModel.from_pretrained(
            MODEL, quantization_config=bnb, dtype=torch.float16, device_map={"": torch.cuda.current_device()}
        )
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
        lora = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.llm = get_peft_model(base, lora)
        self.head = Head(base.config.hidden_size + n_num, residual, aux=False).cuda()

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, num: torch.Tensor):
        hidden = self.llm(input_ids=ids, attention_mask=mask).last_hidden_state
        last = mask.sum(1) - 1  # right padding: the last real token
        pooled = hidden[torch.arange(len(ids), device=ids.device), last].float()
        return self.head(torch.cat([pooled, num], dim=1))[0]


def batch(seqs: list[list[int]], pad: int):
    n = max(map(len, seqs))
    ids = torch.full((len(seqs), n), pad)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, : len(s)] = torch.tensor(s)
        mask[j, : len(s)] = 1
    return ids.cuda(), mask.cuda()


def main() -> None:
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", choices=["train", "trainval"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--smoke", action="store_true", help="64 train rows, 64 predicted rows, timing estimate")
    ap.add_argument("--out", type=Path, default=Path("data/qlora"))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("QLoRA needs a CUDA GPU (bitsandbytes 4-bit); run it on Kaggle or Colab")

    sel = json.loads(SELECTION.read_text())
    residual = True  # design B: the encoder CV's winner, and the plan's residual target
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    df = D.load_frame()
    if args.fit == "train":
        train, pred_rows = train_mask(df, 2025, FROM_YEAR, ("train",)), (df["split"] == "dev").to_numpy()
    else:
        train, pred_rows = train_mask(df, None, FROM_YEAR), df["split"].isin(["test", "none"]).to_numpy()
    changed = df["changed"].fillna(False).to_numpy(bool)
    keep = train & (changed | (rng.random(len(df)) < UNCHANGED_FRAC))
    w = df["weight"].to_numpy(dtype=float)
    w = np.where(keep, w / np.nanmean(w[keep]) * np.where(changed, sel["w_changed"], 1 / UNCHANGED_FRAC), 0)
    tr = np.flatnonzero(keep)
    rows = np.flatnonzero(pred_rows)
    total_train, total_pred = len(tr), len(rows)
    if args.smoke:
        tr, rows = rng.permutation(tr)[:64], rows[:64]

    cols = [*D.CONTEXT, "base"]
    scaler_stats = D.fit_numeric(df, cols, train)
    num = torch.from_numpy(D.apply_numeric(df, scaler_stats))
    y = df["delta_presence"].to_numpy(dtype=float)
    base = np.nan_to_num(df["base"].to_numpy(dtype=float))
    target = y - base
    y_scale = float(np.std(target[keep]))

    tok = AutoTokenizer.from_pretrained(MODEL)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    sys_text = system_text(df)
    need = np.union1d(tr, rows)
    seqs = {
        i: prompt_ids(
            tok,
            df["champion"].iat[i],
            df["own"].iat[i],
            df["ability"].iat[i],
            sys_text.iat[i],
            args.max_length,
        )
        for i in need
    }

    model = QwenRegressor(num.shape[1], residual)
    lora_params = [p for p in model.llm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": LORA_LR}, {"params": model.head.parameters(), "lr": HEAD_LR}],
        weight_decay=0.0,
    )
    order = rng.permutation(tr)
    micro = [order[i : i + MICRO] for i in range(0, len(order), MICRO)]
    n_steps = math.ceil(len(micro) / ACCUM)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.05 * n_steps)), n_steps)
    print(
        f"QLoRA {MODEL} fit={args.fit} seed={args.seed}: {len(tr)} train rows ({total_train} in a full run), "
        f"{len(rows)} to predict ({total_pred} in a full run), {n_steps} optimizer steps",
        flush=True,
    )

    t0 = time.time()
    model.train()
    for k, idx in enumerate(micro):
        ids, mask = batch([seqs[i] for i in idx], pad)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(ids, mask, num[idx].cuda())
        wi = torch.as_tensor(w[idx], dtype=torch.float32, device="cuda")
        tgt = torch.as_tensor(target[idx] / y_scale, dtype=torch.float32, device="cuda")
        loss = (
            nn.functional.huber_loss(pred.float(), tgt, reduction="none", delta=HUBER_DELTA) * wi
        ).sum() / wi.sum()
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at micro-step {k}")
        (loss / ACCUM).backward()
        if (k + 1) % ACCUM == 0 or k + 1 == len(micro):
            nn.utils.clip_grad_norm_(lora_params + list(model.head.parameters()), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step = (k + 1) // ACCUM
            if args.smoke or step % 20 == 0:
                print(f"  step {step}/{n_steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    train_secs = time.time() - t0

    model.eval()
    out = np.zeros(len(rows))
    t1 = time.time()
    with torch.no_grad():
        for i in range(0, len(rows), 16):
            idx = rows[i : i + 16]
            ids, mask = batch([seqs[j] for j in idx], pad)
            with torch.autocast("cuda", dtype=torch.float16):
                p = model(ids, mask, num[idx].cuda())
            out[i : i + len(idx)] = p.float().cpu().numpy() * y_scale + base[idx]
    pred_secs = time.time() - t1
    if args.smoke:
        est = train_secs / len(tr) * total_train + pred_secs / len(rows) * total_pred
        print(
            f"SMOKE OK. Estimated full {args.fit} fit on this GPU: {est / 3600:.1f} h "
            f"(train {train_secs / len(tr):.2f} s/row, predict {pred_secs / len(rows):.3f} s/row)"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    df.loc[rows, ["patch", "champion"]].assign(pred=out, seed=args.seed, fit=args.fit).to_csv(
        args.out / f"pred_{args.fit}_seed{args.seed}.csv", index=False
    )
    if not args.smoke and args.fit == "trainval":
        ck = args.out / "checkpoints" / args.fit / f"seed{args.seed}"
        model.llm.save_pretrained(ck / "lora")
        torch.save(
            {"head": model.head.state_dict(), "y_scale": y_scale, "n_num": num.shape[1]}, ck / "head.pt"
        )
        (ck / "feature_scaler.json").write_text(json.dumps(scaler_stats))
        (ck / "config.json").write_text(
            json.dumps(
                {
                    "model": MODEL,
                    "design": "B",
                    "max_length": args.max_length,
                    "seed": args.seed,
                    "lora_r": LORA_R,
                    "unchanged_frac": UNCHANGED_FRAC,
                    "w_changed": sel["w_changed"],
                    "numeric_columns": cols,
                },
                indent=2,
            )
        )
        print("saved", ck)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
