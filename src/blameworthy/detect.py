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
