"""Load a saved text model and predict Δpresence (person 4). Used by attribution and the model release.

A model folder holds one subfolder per seed (`seed0/`, `seed1/`, ...); predictions are averaged over seeds
unless `seed=` picks one. Two kinds, detected from the files:

  Tier A (frozen encoder, from cv.py final -> data/tiera/<name>/<fit>/):   head.pt, text_scaler.npz,
          transform.json. The encoder is the public base model named in transform.json, run frozen.
  Tier B (fine-tuned, from finetune.py -> <out>/checkpoints/<fit>/):       encoder/, head.pt,
          feature_scaler.json, config.json

Design B (residual) adds the LightGBM base: the `base` column of the rows, or, for a release folder,
the mean of lgbm/booster_seed*.txt on person 3's feature columns.

Rows are data.load_frame() rows (text, numbers, base). `own` may be overridden per row, which is what
leave-one-out attribution does.

  from patch2meta.models.text.load import load
  model = load("checkpoints/final")
  pred = model.predict(rows)              # rows: a data.load_frame() slice
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from patch2meta.models.text import data as D
from patch2meta.models.text.embed import EMB, ENCODERS, device, embed, load_encoder, tag
from patch2meta.models.text.heads import Head
from patch2meta.models.text.inputs import NO_ABILITY, SYSTEM_OUT

SEGMENT_SOURCE = {"own": "own", "own_no_rat": "own_no_rat", "ability": "ability"}


class Embedder:
    """Frozen-encoder vectors with a cache seeded from embed.py's files, so known strings are free."""

    def __init__(self, encoder: str, max_length: int = 512):
        self.name, self.max_length = encoder, max_length
        self.dev = device()
        self.cache: dict[str, np.ndarray] = {}
        cached = EMB / tag(encoder)
        if (cached / "texts.json").exists():
            texts = json.loads((cached / "texts.json").read_text())
            vecs = np.load(cached / "vectors.npy")
            self.cache = dict(zip(texts, vecs))
        self.tok = self.model = None

    def __call__(self, texts: list[str]) -> np.ndarray:
        missing = sorted({t for t in texts if t not in self.cache}, key=len)
        if missing:
            if self.model is None:
                self.tok, self.model = load_encoder(self.name, self.dev)
            for t, v in zip(
                missing, embed(missing, self.tok, self.model, self.dev, self.max_length, 16, quiet=True)
            ):
                self.cache[t] = v
        return np.stack([self.cache[t] for t in texts])


def system_blocks() -> dict[str, pd.DataFrame]:
    return {p: g.reset_index(drop=True) for p, g in pd.read_parquet(SYSTEM_OUT).groupby("patch")}


class TierA:
    def __init__(self, seed_dirs: list[Path]):
        self.seeds = []
        for d in seed_dirs:
            meta = json.loads((d / "transform.json").read_text())
            ck = torch.load(d / "head.pt", weights_only=False, map_location="cpu")
            head = Head(ck["n_in"], ck["residual"], ck["aux"])
            head.load_state_dict(ck["head"])
            head.eval()
            sc = np.load(d / "text_scaler.npz")
            self.seeds.append(
                {
                    "meta": meta,
                    "head": head,
                    "y_scale": ck["y_scale"],
                    "residual": ck["residual"],
                    "mu": sc["mu"],
                    "sd": sc["sd"],
                }
            )
        encs = {s["meta"]["encoder"] for s in self.seeds}
        assert len(encs) == 1, encs
        self.embedder = Embedder(ENCODERS.get(encs.pop()))
        self.sys = system_blocks()

    def system_vectors(self, rows: pd.DataFrame, retrieval: bool) -> np.ndarray:
        out = np.zeros((len(rows), 768), dtype=np.float32)
        for j, (p, ability) in enumerate(zip(rows["patch"], rows["ability"])):
            blocks = self.sys.get(p)
            if blocks is None or blocks.empty:
                continue
            bv = self.embedder(list(blocks["text"]))
            by_size = np.argsort(-blocks["n_lines"].to_numpy(), kind="stable")[: D.SYSTEM_TOPK]
            if not retrieval or ability == NO_ABILITY:
                out[j] = bv[by_size].mean(0)
                continue
            a = self.embedder([ability])[0]
            sims = (bv / np.linalg.norm(bv, axis=1, keepdims=True)) @ (a / np.linalg.norm(a))
            out[j] = bv[np.argsort(-sims)[: D.SYSTEM_TOPK]].mean(0)
        return out

    def predict(self, rows: pd.DataFrame, seed: int | None = None) -> np.ndarray:
        chosen = self.seeds if seed is None else [self.seeds[seed]]
        preds = []
        for s in chosen:
            parts = []
            for seg in s["meta"]["segments"]:
                if seg in SEGMENT_SOURCE:
                    parts.append(self.embedder(list(rows[SEGMENT_SOURCE[seg]])))
                else:
                    parts.append(self.system_vectors(rows, retrieval=seg == "system_retrieved"))
            X = [(np.hstack(parts) - s["mu"]) / s["sd"]]
            if s["meta"]["numeric"]:
                X.append(D.apply_numeric(rows, s["meta"]["numeric"]))
            X = torch.from_numpy(np.hstack(X).astype(np.float32))
            with torch.no_grad():
                out = s["head"](X)[0].numpy() * s["y_scale"]
            preds.append(out + rows["base"].to_numpy(dtype=float) if s["residual"] else out)
        return np.mean(preds, axis=0)


class TierB:
    def __init__(self, seed_dirs: list[Path]):
        from patch2meta.models.text.finetune import Encoded, Model  # heavy: only for Tier B

        self.Encoded, self.dev = Encoded, device()
        self.seeds = []
        for d in seed_dirs:
            cfg = json.loads((d / "config.json").read_text())
            ck = torch.load(d / "head.pt", weights_only=False, map_location="cpu")
            scaler = json.loads((d / "feature_scaler.json").read_text())
            model = Model(str(d / "encoder"), ck["n_num"], cfg["design"] == "B", cfg["aux"])
            model.head.load_state_dict(ck["head"])
            model.to(self.dev).eval()
            from transformers import AutoTokenizer

            self.seeds.append(
                {
                    "cfg": cfg,
                    "model": model,
                    "y_scale": ck["y_scale"],
                    "scaler": scaler,
                    "tok": AutoTokenizer.from_pretrained(d / "encoder"),
                }
            )

    def predict(self, rows: pd.DataFrame, seed: int | None = None) -> np.ndarray:
        chosen = self.seeds if seed is None else [self.seeds[seed]]
        preds = []
        for s in chosen:
            enc = self.Encoded(s["tok"], rows, s["cfg"]["max_length"])
            num = torch.from_numpy(
                D.apply_numeric(rows, s["scaler"]) if s["scaler"] else np.zeros((len(rows), 0), np.float32)
            )
            out = np.zeros(len(rows))
            with torch.no_grad():
                for i in range(0, len(rows), 32):
                    idx = np.arange(i, min(i + 32, len(rows)))
                    p, _ = s["model"](enc.batch(idx, self.dev), num[idx].to(self.dev))
                    out[idx] = p.float().cpu().numpy() * s["y_scale"]
            preds.append(out + rows["base"].to_numpy(dtype=float) if s["cfg"]["design"] == "B" else out)
        return np.mean(preds, axis=0)


def load(path: str | Path):
    path = Path(path)
    seeds = sorted(p for p in path.iterdir() if p.is_dir() and p.name.startswith("seed"))
    if not seeds:
        raise FileNotFoundError(f"{path} has no seed*/ folders")
    return TierB(seeds) if (seeds[0] / "encoder").exists() else TierA(seeds)
