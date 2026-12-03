"""Fusion heads on fixed input vectors (Tier A), trained on CPU.

Model: input -> shared hidden layer (256, GELU, dropout) -> regression output; optional auxiliary softmax
heads for change_type and intent branch off the shared hidden layer, so their gradients shape the
representation the regressor uses (training targets only; their outputs are discarded at prediction).

Targets are standardized by the training sd. Design B predicts the residual y - base and its output layer
starts at zero, so an untrained or useless head falls back to LightGBM.

Loss per batch (one patch per batch, so ranking pairs stay within a patch):
  weighted Huber on the target (weights: inverse-variance, normalised to mean 1, changed rows x w_c)
  + lam * RankNet over pairs with |delta_presence difference| > RANK_MARGIN, on the final prediction
  + aux weights * cross-entropy on changed rows with a label (masked elsewhere)

Early stopping: the latest INNER_FRAC of training patches (chronological) is held out; the epoch with the
best inner (all + changed)/2 Spearman is kept, then the model is refit on every training patch for that
many epochs.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from patch2meta.eval.metrics import patch_spearman

HIDDEN = 256
DROPOUT = 0.2
LR = 1e-3
WEIGHT_DECAY = 1e-4
HUBER_DELTA = 0.5  # in target sd units
RANK_MARGIN = 0.01  # presence units
MAX_EPOCHS = 50
PATIENCE = 5
INNER_FRAC = 0.2
AUX_WEIGHTS = (0.1, 0.05)  # change_type, intent
N_TYPES, N_INTENTS = 4, 5

torch.set_num_threads(max(1, torch.get_num_threads()))


@dataclass
class HeadConfig:
    residual: bool  # design B: target y - base
    w_changed: float = 1.0
    lam: float = 0.0
    aux: bool = False
    seed: int = 0
    max_epochs: int = MAX_EPOCHS
    extra: dict = field(default_factory=dict)


class Head(nn.Module):
    def __init__(self, n_in: int, residual: bool, aux: bool):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(n_in, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT))
        self.out = nn.Linear(HIDDEN, 1)
        if residual:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.aux = nn.ModuleList([nn.Linear(HIDDEN, N_TYPES), nn.Linear(HIDDEN, N_INTENTS)]) if aux else None

    def forward(self, x):
        h = self.shared(x)
        return self.out(h).squeeze(-1), ([a(h) for a in self.aux] if self.aux is not None else None)


def ranknet(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    diff_y = y[:, None] - y[None, :]
    mask = diff_y > RANK_MARGIN
    if not mask.any():
        return pred.new_zeros(())
    diff_p = pred[:, None] - pred[None, :]
    return nn.functional.softplus(-diff_p[mask]).mean()


@dataclass
class Fitted:
    model: Head
    y_scale: float
    epochs: int
    residual: bool

    @torch.no_grad()
    def predict(self, X: np.ndarray, base: np.ndarray | None) -> np.ndarray:
        self.model.eval()
        out = self.model(torch.from_numpy(X))[0].numpy() * self.y_scale
        return out + base if self.residual else out


def _batches(patches: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    groups = pd.Series(np.arange(len(patches))).groupby(patches).indices
    order = list(groups.values())
    rng.shuffle(order)
    return order


def _train(
    X, y, base, w, aux_t, aux_i, patches, cfg: HeadConfig, epochs: int, y_scale: float, val=None
) -> tuple[Head, int]:
    """Train for up to `epochs`; with `val` (callable(model) -> score) stop early and return the best."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = Head(X.shape[1], cfg.residual, cfg.aux)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    bt = torch.from_numpy(base.astype(np.float32)) if cfg.residual else None
    wt = torch.from_numpy(w.astype(np.float32))
    at = torch.from_numpy(aux_t) if cfg.aux else None
    ai = torch.from_numpy(aux_i) if cfg.aux else None
    target = (yt - bt) if cfg.residual else yt
    best_score, best_state, best_epoch, bad = -np.inf, None, epochs, 0
    if val is not None and cfg.residual:
        # Epoch 0 is a candidate for the residual design: the zero-initialised head is exactly the
        # LightGBM base, so if no epoch beats it on the inner patches the correction stays at zero.
        best_score, best_epoch = val(model), 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in _batches(patches, rng):
            i = torch.from_numpy(idx)
            pred, logits = model(Xt[i])
            loss = (
                nn.functional.huber_loss(pred, target[i] / y_scale, reduction="none", delta=HUBER_DELTA)
                * wt[i]
            ).sum() / wt[i].sum()
            if cfg.lam:
                final = pred * y_scale + (bt[i] if cfg.residual else 0)
                loss = loss + cfg.lam * ranknet(final, yt[i])
            if cfg.aux:
                for k, (lg, t) in enumerate(((logits[0], at[i]), (logits[1], ai[i]))):
                    m = t >= 0
                    if m.any():
                        loss = loss + AUX_WEIGHTS[k] * nn.functional.cross_entropy(lg[m], t[m])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is not None:
            score = val(model)
            if score > best_score + 1e-4:
                best_score, best_epoch, bad = score, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def score_frame(patches, y, changed, pred) -> float:
    d = pd.DataFrame({"patch": patches, "delta_presence": y, "changed": changed, "pred_delta_presence": pred})
    s_all = patch_spearman(d)[0].mean()
    s_ch = patch_spearman(d[d["changed"]])[0].mean()
    return float(np.nanmean([s_all, s_ch]))


def fit(X, y, base, w, changed, aux_t, aux_i, patches, patch_order: dict, cfg: HeadConfig) -> Fitted:
    """Early-stop on the latest INNER_FRAC of training patches, then refit on all for the best epoch count."""
    w = w / w.mean() * np.where(changed, cfg.w_changed, 1.0)
    target = y - base if cfg.residual else y
    y_scale = float(np.std(target)) or 1.0
    uniq = sorted(set(patches), key=patch_order.get)
    inner = set(uniq[int(len(uniq) * (1 - INNER_FRAC)) :])
    v = np.array([p in inner for p in patches])
    t = ~v

    def val(model):
        f = Fitted(model, y_scale, 0, cfg.residual)
        return score_frame(patches[v], y[v], changed[v], f.predict(X[v], base[v] if cfg.residual else None))

    sub = (lambda a: a[t]) if t.any() and v.any() else (lambda a: a)
    _, best_epoch = _train(
        sub(X),
        sub(y),
        sub(base),
        sub(w),
        sub(aux_t),
        sub(aux_i),
        sub(patches),
        cfg,
        cfg.max_epochs,
        y_scale,
        val if v.any() and t.any() else None,
    )
    model, _ = _train(X, y, base, w, aux_t, aux_i, patches, cfg, best_epoch, y_scale)
    return Fitted(model, y_scale, best_epoch, cfg.residual)
