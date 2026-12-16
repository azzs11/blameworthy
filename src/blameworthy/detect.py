"""Mislabel detection: label-noise injection and per-example scores."""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.func import functional_call, grad, vmap


def inject_flips(
    y: torch.Tensor, frac: float = 0.10, seed: int = 7, mode: str = "uniform", n_classes: int = 10
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flip `frac` of labels. Returns (noisy labels, flipped indices).

    uniform: y -> y + s mod C, s uniform in 1..C-1 (always a different class).
    pairflip: y -> y + 1 mod C.
    """
    if mode not in ("uniform", "pairflip"):
        raise ValueError(f"unknown mode {mode!r}")
    n = len(y)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g)[: int(frac * n)]
    shift = torch.randint(1, n_classes, (len(idx),), generator=g)
    noisy = y.clone()
    noisy[idx] = (noisy[idx] + (shift if mode == "uniform" else 1)) % n_classes
    return noisy, idx


def grad_norm_sq(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 500) -> np.ndarray:
    """Squared norm of each example's loss gradient (TracIn-style self-influence)."""
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss(p, xi, yi):
        out = functional_call(model, p, (xi.unsqueeze(0),))
        return nn.functional.cross_entropy(out, yi.unsqueeze(0))

    per = vmap(grad(loss), in_dims=(None, 0, 0))
    out = []
    for s in range(0, len(y), bs):
        gs = per(params, x[s : s + bs], y[s : s + bs])
        out.append(sum((v.reshape(v.shape[0], -1) ** 2).sum(1) for v in gs.values()))
    return torch.cat(out).numpy()


def rank_average(runs: list[np.ndarray]) -> np.ndarray:
    """Average of per-run ranks: the stability-aware aggregate score."""
    return np.mean([rankdata(s) for s in runs], axis=0)


def top_k(score: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores."""
    return np.argsort(-score)[:k]


def encode_table(df, label: str, classes: list[str] | None = None, like=None):
    """One-hot categoricals, standardise numerics. Returns (x float64, y long, classes, columns).

    `classes` and `like` (the columns and stats of a previous call, as returned)
    encode a second table, e.g. a validation set, the same way as the first.
    """
    import pandas as pd

    y_raw = df[label].astype(str).str.strip()
    classes = classes or sorted(y_raw.unique())
    unknown = set(y_raw) - set(classes)
    if unknown:
        raise ValueError(f"labels not in training classes: {sorted(unknown)}")
    y = torch.tensor(y_raw.map({c: i for i, c in enumerate(classes)}).to_numpy(), dtype=torch.long)
    x = df.drop(columns=[label])
    cat = [c for c in x.columns if not pd.api.types.is_numeric_dtype(x[c])]
    num = [c for c in x.columns if c not in cat]
    if like is None:
        mu, sd = x[num].mean(), x[num].std().replace(0, 1)
    else:
        mu, sd = like["mu"], like["sd"]
    a = ((x[num] - mu) / sd).fillna(0.0)
    parts = [a] + ([pd.get_dummies(x[cat].astype(str), dtype=float)] if cat else [])
    feats = pd.concat(parts, axis=1)
    if like is not None:
        feats = feats.reindex(columns=like["columns"], fill_value=0.0)
    state = {"mu": mu, "sd": sd, "columns": list(feats.columns)}
    return torch.tensor(feats.to_numpy(np.float64)), y, classes, state


def suspicion_scores(
    x: torch.Tensor,
    y: torch.Tensor,
    x_val: torch.Tensor | None = None,
    y_val: torch.Tensor | None = None,
    l2: float = 1e-3,
    folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Mislabel suspicion per row, in (0, 1] (rank percentile; higher = more suspect).

    Without a validation set: out-of-fold loss of a converged L2 logistic
    regression (`folds`-fold). With a trusted (clean) validation set:
    self-influence + validation harm, the score that held up under
    remove-and-retrain on Adult. Validation harm needs the validation labels to
    be clean: computed against noisy folds it ranks flips barely above chance.
    """
    from blameworthy import lr_exact
    from blameworthy.tabular import fit_converged

    n = len(y)
    if x_val is not None:
        m = fit_converged(x, y, l2=l2)
        si = lr_exact.self_influence(m, x, y, damping=l2).double().numpy()
        harm = -lr_exact.influence(m, x, y, x_val, y_val, damping=l2).double().numpy().sum(1)
        return rankdata(rankdata(si) + rankdata(harm)) / n
    fold = np.random.default_rng(seed).permutation(n) % folds
    oof = np.empty(n)
    for f in range(folds):
        tr, te = fold != f, fold == f
        m = fit_converged(x[tr], y[tr], l2=l2)
        with torch.no_grad():
            oof[te] = nn.functional.cross_entropy(m(x[te]), y[te], reduction="none").numpy()
    return rankdata(oof) / n
