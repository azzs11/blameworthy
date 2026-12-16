"""Tensor-native re-implementation of dattri's MNIST training loops.

Same init, same optimiser, same batch order as dattri's ``train_mnist_lr`` /
``train_mnist_mlp`` fed by an unshuffled DataLoader — the protocol dattri used
to produce its leave-one-out ground truth — but without DataLoader overhead,
so thousands of retrains fit on a laptop. Equivalence is checked in tests.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn

# dattri defaults: (batch size, epochs, sgd lr, momentum)
PROTOCOL = {
    "mnist_lr": (32, 20, 0.01, 0.0),
    "mnist_mlp": (64, 50, 0.01, 0.9),
}


def make_model(setting: str) -> nn.Module:
    from dattri.benchmark.models.logistic_regression import create_lr_model
    from dattri.benchmark.models.mlp import create_mlp_model

    return create_lr_model("mnist") if setting == "mnist_lr" else create_mlp_model("mnist")


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - mirrors dattri
    random.seed(seed)


def train(
    setting: str,
    x: torch.Tensor,
    y: torch.Tensor,
    seed: int = 0,
    order: torch.Tensor | None = None,
    epochs: int | None = None,
) -> nn.Module:
    """Train on (x, y) in the given row order (default: as given, unshuffled).

    ``order`` lets callers reshuffle data per run to study ordering noise.
    A single fixed order is reused every epoch, as an unshuffled loader would.
    """
    bs, n_epochs, lr, momentum = PROTOCOL[setting]
    n_epochs = epochs or n_epochs
    _seed_all(seed)
    model = make_model(setting)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    crit = nn.CrossEntropyLoss()
    if order is not None:
        x, y = x[order], y[order]
    n = x.shape[0]
    model.train()
    for _ in range(n_epochs):
        # A DataLoader draws one int64 from the global torch RNG each time an
        # epoch's iterator is created (its worker base seed), even unshuffled.
        # Irrelevant for LR; for the MLP it shifts every dropout mask after it.
        torch.empty((), dtype=torch.int64).random_()
        for s in range(0, n, bs):
            opt.zero_grad()
            loss = crit(model(x[s : s + bs]), y[s : s + bs])
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def per_example_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    model.eval()
    return nn.functional.cross_entropy(model(x), y, reduction="none")


def without(n: int, i: int) -> torch.Tensor:
    """Indices 0..n-1 with i removed, order preserved."""
    idx = torch.arange(n)
    return torch.cat([idx[:i], idx[i + 1 :]])
