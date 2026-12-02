"""Frozen-encoder embeddings for Tier A: mean-pooled last hidden states of every unique input text.

Texts come from text_rows.parquet (own, own_no_rat, ability) and text_system_blocks.parquet (one per
item/rune/system block). Each distinct string is embedded once; heads look vectors up by string.

fp16 on CUDA, fp32 on MPS and CPU. DeBERTa-v3 can overflow in fp16, so every batch is checked and any
batch with a non-finite value is recomputed in fp32.

Writes data/features/emb/<tag>/texts.json (the strings, in vector order) and vectors.npy (float32).
Usage: uv run python -m patch2meta.models.text.embed --encoder microsoft/deberta-v3-base [--max-length 512]
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from patch2meta.models.text.inputs import ROWS_OUT, SYSTEM_OUT

EMB = Path("data/features/emb")
ENCODERS = {"deberta": "microsoft/deberta-v3-base", "modernbert": "answerdotai/ModernBERT-base"}


def tag(encoder: str) -> str:
    return next((k for k, v in ENCODERS.items() if v == encoder), encoder.replace("/", "_"))


def device() -> torch.device:
    """CUDA, then MPS, then CPU; PATCH2META_DEVICE=cpu|mps|cuda overrides."""
    if os.environ.get("PATCH2META_DEVICE"):
        return torch.device(os.environ["PATCH2META_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def unique_texts() -> list[str]:
    rows = pd.read_parquet(ROWS_OUT, columns=["own", "own_no_rat", "ability"])
    sys_blocks = pd.read_parquet(SYSTEM_OUT, columns=["text"])
    texts = set(rows["own"]) | set(rows["own_no_rat"]) | set(rows["ability"]) | set(sys_blocks["text"])
    return sorted(texts, key=len)


def load_encoder(name: str, dev: torch.device):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(dev).eval()
    return tok, model


@torch.no_grad()
def mean_pool(model, batch: dict, fp16: bool) -> torch.Tensor:
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16):
        hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    return ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).float()


def embed(
    texts: list[str], tok, model, dev: torch.device, max_length: int, batch_size: int, quiet: bool = False
) -> np.ndarray:
    fp16 = dev.type == "cuda"
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    t0, fallbacks = time.time(), 0
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        batch = tok(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(dev)
        vec = mean_pool(model, batch, fp16)
        if not torch.isfinite(vec).all():
            fallbacks += 1
            vec = mean_pool(model, batch, fp16=False)
        if not torch.isfinite(vec).all():
            raise RuntimeError(f"non-finite embedding in batch {i} even in fp32")
        out[i : i + len(chunk)] = vec.cpu().numpy()
        if not quiet and (i // batch_size) % 50 == 0:
            print(f"  {i + len(chunk)}/{len(texts)} texts, {time.time() - t0:.0f}s", flush=True)
    if not quiet:
        print(f"done in {time.time() - t0:.0f}s, {fallbacks} batches recomputed in fp32")
    return out


def load_vectors(encoder_tag: str) -> tuple[dict[str, int], np.ndarray]:
    d = EMB / encoder_tag
    texts = json.loads((d / "texts.json").read_text())
    return {t: i for i, t in enumerate(texts)}, np.load(d / "vectors.npy")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=ENCODERS["deberta"])
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, help="embed only this many texts (a timing test)")
    args = ap.parse_args()

    dev = device()
    texts = unique_texts()
    if args.limit:
        texts = texts[-args.limit :]  # the longest ones: a pessimistic timing
    out = EMB / tag(args.encoder)
    # Reuse cached vectors: the same string through the same frozen encoder gives the same vector.
    cached: dict[str, np.ndarray] = {}
    if not args.limit and (out / "texts.json").exists() and (out / "meta.json").exists():
        meta = json.loads((out / "meta.json").read_text())
        if meta == {"encoder": args.encoder, "max_length": args.max_length}:
            cached = dict(zip(json.loads((out / "texts.json").read_text()), np.load(out / "vectors.npy")))
    todo = [t for t in texts if t not in cached]
    print(
        f"{len(texts)} unique texts on {dev} with {args.encoder}: {len(texts) - len(todo)} cached, {len(todo)} to embed"
    )
    new = {}
    if todo:
        tok, model = load_encoder(args.encoder, dev)
        new = dict(zip(todo, embed(todo, tok, model, dev, args.max_length, args.batch_size)))
    if args.limit:
        return
    vectors = np.stack([cached[t] if t in cached else new[t] for t in texts])
    out.mkdir(parents=True, exist_ok=True)
    (out / "texts.json").write_text(json.dumps(texts))
    np.save(out / "vectors.npy", vectors)
    (out / "meta.json").write_text(json.dumps({"encoder": args.encoder, "max_length": args.max_length}))
    print(f"wrote {out}: {vectors.shape}")


if __name__ == "__main__":
    main()
