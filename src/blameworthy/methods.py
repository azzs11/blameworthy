"""Attribution methods: thin, tested wrappers over dattri's implementations.

None of these estimators are mine. Each returns a (n_train, n_test) score
matrix oriented so that larger = "removing this training example would raise
this test example's loss more" — the same orientation as the LOO effect, so
correlations with truth are positive when a method works.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from blameworthy.train import make_model

METHODS = ("if_exact", "if_dattri_batched", "tracin", "trak")

# Note on "if_dattri_batched": dattri 0.3.0's IFAttributorExplicit sums
# (H_b + λI)^-1 g over train-loader batches b instead of (H + λI)^-1 g.
# Kept under an honest name; "if_exact" (logistic regression only) is the
# textbook influence function, via blameworthy.lr_exact.


def _loss(model: nn.Module):
    def f(params, data):
        x, y = data
        out = torch.func.functional_call(model, params, x.unsqueeze(0) if x.dim() == 3 else x)
        return nn.functional.cross_entropy(out, y.view(-1))

    return f


def _correct_prob(model: nn.Module):
    def m(params, data):
        x, y = data
        out = torch.func.functional_call(model, params, x.unsqueeze(0) if x.dim() == 3 else x)
        return torch.exp(-nn.functional.cross_entropy(out, y.view(-1)))

    return m


def _loader(x, y, bs=64):
    return DataLoader(TensorDataset(x, y), batch_size=bs, shuffle=False)


def _load(paths: Sequence[Path]) -> list[dict]:
    return [torch.load(p, map_location="cpu") for p in paths]


def attribute(
    method: str,
    setting: str,
    checkpoints: Sequence[Path],
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    proj_dim: int = 2048,
    proj_seed: int = 0,
    regularization: float = 0.0,
    normalized: bool = False,
) -> torch.Tensor:
    """Score matrix (n_train, n_test). ``checkpoints``: one for IF, k for TRAK-k / TracIn."""
    from dattri.algorithm import IFAttributorExplicit, TracInAttributor, TRAKAttributor
    from dattri.task import AttributionTask

    model = make_model(setting).eval()
    ckpts = _load(checkpoints)
    tr, te = _loader(x_train, y_train), _loader(x_test, y_test)

    if method == "if_exact":
        if setting != "mnist_lr":
            raise ValueError("if_exact is closed-form for logistic regression only")
        from blameworthy import lr_exact

        model.load_state_dict(ckpts[0])
        return lr_exact.influence(
            model, x_train, y_train, x_test, y_test, damping=regularization or 1e-3
        )
    if method == "if_dattri_batched":
        task = AttributionTask(loss_func=_loss(model), model=model, checkpoints=ckpts[0])
        att = IFAttributorExplicit(task=task, regularization=regularization or 1e-3)
        att.cache(tr)
        s = att.attribute(tr, te)
    elif method == "tracin":
        task = AttributionTask(loss_func=_loss(model), model=model, checkpoints=ckpts)
        att = TracInAttributor(
            task=task,
            weight_list=torch.ones(len(ckpts)) * 0.01,
            normalized_grad=normalized,
        )
        s = att.attribute(tr, te)
    elif method == "trak":
        task = AttributionTask(loss_func=_loss(model), model=model, checkpoints=ckpts)
        att = TRAKAttributor(
            task=task,
            correct_probability_func=_correct_prob(model),
            projector_kwargs={"device": "cpu", "proj_dim": proj_dim, "proj_seed": proj_seed},
            regularization=regularization,
        )
        att.cache(tr)
        s = att.attribute(te)
    else:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    return s.detach().cpu().float()
