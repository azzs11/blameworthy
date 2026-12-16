"""Closed-form influence for multinomial logistic regression.

For softmax regression with parameters Theta (C x (d+1), bias as last column),
per-example gradient and mean-loss Hessian are

    g_i = (p_i - e_{y_i}) ⊗ z_i,      z_i = [x_i, 1]
    H   = (1/n) Σ_i (diag(p_i) - p_i p_iᵀ) ⊗ z_i z_iᵀ

so the influence-function estimate of the LOO effect is

    I(i, t) = (1/n) g_tᵀ (H + λI)⁻¹ g_i

(positive = removing i raises the test loss). Koh & Liang (2017); nothing new
here except that it's exact and fast for this model, which makes it a clean
reference to check dattri's generic implementations against.
"""

from __future__ import annotations

import torch
from torch import nn


def _z(x: torch.Tensor) -> torch.Tensor:
    x = x.reshape(x.shape[0], -1).double()
    return torch.cat([x, torch.ones(x.shape[0], 1, dtype=x.dtype)], dim=1)


def _theta(model: nn.Module) -> torch.Tensor:
    lin = model.linear
    return torch.cat([lin.weight, lin.bias[:, None]], dim=1).detach().double()


def grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """(n, C*(d+1)) per-example gradients, row-major over Theta."""
    z = _z(x)
    p = torch.softmax(z @ _theta(model).T, dim=1)
    r = p - nn.functional.one_hot(y, p.shape[1]).double()
    return (r[:, :, None] * z[:, None, :]).reshape(len(y), -1)


def hessian(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    z = _z(x)
    n, d1 = z.shape
    p = torch.softmax(z @ _theta(model).T, dim=1)
    c = p.shape[1]
    a = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]  # (n, C, C)
    h = torch.empty(c, d1, c, d1, dtype=torch.float64)
    for i in range(c):
        for j in range(i, c):
            blk = (z * a[:, i, j, None]).T @ z / n
            h[i, :, j, :] = blk
            if j != i:
                h[j, :, i, :] = blk.T
    return h.reshape(c * d1, c * d1)


def influence(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    damping: float = 1e-3,
) -> torch.Tensor:
    """(n_train, n_test) influence-function estimate of the LOO effect."""
    n = x_train.shape[0]
    h = hessian(model, x_train)
    h.diagonal().add_(damping)
    gt = grads(model, x_test, y_test)  # (m, P)
    hinv_gt = torch.linalg.solve(h, gt.T)  # (P, m)
    return (grads(model, x_train, y_train) @ hinv_gt / n).float()


def self_influence(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, damping: float = 1e-3
) -> torch.Tensor:
    """(n,) self-influence g_iᵀ (H + λI)⁻¹ g_i / n over the training set itself.

    Large values = examples the model bends most to fit; the classic
    mislabel-detection score (Koh & Liang 2017, §5.4).
    """
    n = x.shape[0]
    h = hessian(model, x)
    h.diagonal().add_(damping)
    g = grads(model, x, y)
    hinv_g = torch.linalg.solve(h, g.T).T  # (n, P)
    return ((g * hinv_g).sum(1) / n).float()
