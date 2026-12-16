"""Adult (census income) as tensors, plus a converged L2 logistic regression.

Adult is a standard tabular benchmark with plausibly noisy, self-reported
labels. Preprocessing: one-hot categoricals, standardised numerics (statistics
from the training split only), fixed stratified split. Cached under data/.

The model is trained to convergence (L-BFGS, mean cross-entropy + L2), unlike
the SGD protocol on MNIST, so the influence function's assumptions hold and
leave-one-out retraining is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from blameworthy.benchmark import data_root

SPLIT_SEED = 20261216


@dataclass(frozen=True)
class Tabular:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    feature_names: list[str]


def load_adult(n_train: int = 5000, n_test: int = 10000) -> Tabular:
    path = data_root() / "adult" / f"adult_{n_train}_{n_test}.pt"
    if path.exists():
        return Tabular(**torch.load(path))
    import pandas as pd
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split

    df = fetch_openml("adult", version=2, as_frame=True, data_home=str(data_root() / "openml"))
    x, y = df.data, (df.target.astype(str).str.strip().str.startswith(">50K")).astype(int)
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, train_size=n_train, test_size=n_test, stratify=y, random_state=SPLIT_SEED
    )
    cat = [c for c in x.columns if str(x[c].dtype) in ("category", "object")]
    num = [c for c in x.columns if c not in cat]
    mu, sd = x_tr[num].mean(), x_tr[num].std().replace(0, 1)

    def prep(frame):
        a = ((frame[num] - mu) / sd).fillna(0.0)
        b = pd.get_dummies(frame[cat].astype(str), dtype=float)
        return pd.concat([a, b], axis=1)

    a_tr = prep(x_tr)
    a_te = prep(x_te).reindex(columns=a_tr.columns, fill_value=0.0)
    out = {
        "x_train": torch.tensor(a_tr.to_numpy(np.float64)),
        "y_train": torch.tensor(y_tr.to_numpy(), dtype=torch.long),
        "x_test": torch.tensor(a_te.to_numpy(np.float64)),
        "y_test": torch.tensor(y_te.to_numpy(), dtype=torch.long),
        "feature_names": list(a_tr.columns),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return Tabular(**out)


class SoftmaxRegression(nn.Module):
    """Same parameter layout as dattri's LR (``.linear``), so lr_exact applies."""

    def __init__(self, d: int, c: int = 2) -> None:
        super().__init__()
        self.linear = nn.Linear(d, c, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.reshape(x.shape[0], -1))


def fit_converged(
    x: torch.Tensor,
    y: torch.Tensor,
    l2: float = 1e-3,
    init: SoftmaxRegression | None = None,
    tol: float = 1e-12,
    max_iter: int = 50,
) -> SoftmaxRegression:
    """Minimise mean CE + (l2/2)||Θ||² by exact (damped) Newton steps.

    The objective is strictly convex, so the optimum is unique: warm starts
    (``init``, used for LOO) and cold starts must agree to ~tol. Newton with
    the closed-form Hessian converges to machine precision in a few steps;
    L-BFGS left errors larger than typical LOO effects.
    """
    from blameworthy import lr_exact

    c = int(y.max()) + 1 if init is None else init.linear.out_features
    model = SoftmaxRegression(x.shape[1], c)
    with torch.no_grad():
        if init is not None:
            model.load_state_dict(init.state_dict())
        else:
            model.linear.weight.zero_()
            model.linear.bias.zero_()
    n_par = c * (x.shape[1] + 1)

    def objective(theta):
        w, b = theta[:, :-1], theta[:, -1]
        return nn.functional.cross_entropy(x @ w.T + b, y) + 0.5 * l2 * (theta * theta).sum()

    for _ in range(max_iter):
        theta = torch.cat([model.linear.weight, model.linear.bias[:, None]], 1).detach()
        g = lr_exact.grads(model, x, y).mean(0) + l2 * theta.reshape(-1)
        if g.norm() < tol:
            break
        h = lr_exact.hessian(model, x) + l2 * torch.eye(n_par, dtype=torch.float64)
        step = torch.linalg.solve(h, g).reshape(c, -1)
        t, f0 = 1.0, objective(theta)
        while objective(theta - t * step) > f0 - 1e-4 * t * (g @ step.reshape(-1)) and t > 1e-8:
            t *= 0.5  # backtracking (rarely needed: Newton on a convex smooth objective)
        new = theta - t * step
        with torch.no_grad():
            model.linear.weight.copy_(new[:, :-1])
            model.linear.bias.copy_(new[:, -1])
    model.eval()
    return model
