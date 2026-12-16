"""Exact leave-one-out ground truth, regenerated locally and per seed.

dattri ships one LOO table per setting, trained at a single seed with an
unshuffled loader. Here the same protocol is re-run for any seed (and,
optionally, any fixed data ordering) so the truth itself can be given an
uncertainty.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from blameworthy.benchmark import MnistSlice
from blameworthy.train import per_example_loss, train, without


def loo_sweep(
    setting: str,
    data: MnistSlice,
    seed: int,
    train_idx: torch.Tensor,
    out_path: Path,
    order: torch.Tensor | None = None,
    checkpoint_every: int = 50,
) -> dict:
    """Retrain without each i in ``train_idx``; record per-test-example loss.

    Resumable: rows already present in ``out_path`` are skipped.
    ``order`` (a permutation of 0..n-1) fixes the data ordering for every
    retrain in this sweep; the removed example is dropped from it in place.

    Saved dict: ``base`` (n_test,), ``loss`` (len(train_idx), n_test) with NaN
    for rows not yet done, ``train_idx``, ``seed``, ``order``, ``seconds``.
    """
    n = data.x_train.shape[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        st = torch.load(out_path)
        if not torch.equal(st["train_idx"], train_idx) or st["seed"] != seed:
            raise ValueError(f"{out_path} was made with different train_idx/seed")
    else:
        full_order = torch.arange(n) if order is None else order
        m = train(setting, data.x_train[full_order], data.y_train[full_order], seed=seed)
        st = {
            "base": per_example_loss(m, data.x_test, data.y_test),
            "loss": torch.full((len(train_idx), data.x_test.shape[0]), float("nan")),
            "train_idx": train_idx.clone(),
            "seed": seed,
            "order": order,
            "seconds": 0.0,
        }

    todo = torch.isnan(st["loss"][:, 0]).nonzero().flatten().tolist()
    t0 = time.perf_counter()
    for k, row in enumerate(todo, 1):
        i = int(train_idx[row])
        if order is None:
            keep = without(n, i)
        else:
            keep = order[order != i]
        m = train(setting, data.x_train[keep], data.y_train[keep], seed=seed)
        st["loss"][row] = per_example_loss(m, data.x_test, data.y_test)
        if k % checkpoint_every == 0 or k == len(todo):
            st["seconds"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            torch.save(st, out_path)
    return st


def effects(st: dict) -> torch.Tensor:
    """LOO effect: test loss without i minus test loss with everything."""
    return st["loss"] - st["base"]
