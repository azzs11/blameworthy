"""Honesty harness: headline numbers recomputed from a cold clone.

If any of these move beyond tolerance, CI fails: either a dependency changed
something it shouldn't, or the README is now wrong. Tolerances allow float
reassociation across machines, nothing more.
"""

import numpy as np
import pytest
import torch

from blameworthy import grade, lr_exact
from blameworthy.benchmark import load_ground_truth, load_mnist
from blameworthy.train import make_model, per_example_loss, train, without

pytestmark = pytest.mark.data
TOL = 2e-3


@pytest.fixture(scope="module")
def mnist():
    return load_mnist(), load_ground_truth("mnist_lr")


def test_exact_if_vs_dattri_loo_truth(mnist):
    d, gt = mnist
    m = make_model("mnist_lr")
    m.load_state_dict(torch.load(gt.full_models[0], map_location="cpu"))
    m.eval()
    s = lr_exact.influence(m, d.x_train, d.y_train, d.x_test, d.y_test, damping=0.0178).numpy()
    base = per_example_loss(train("mnist_lr", d.x_train, d.y_train, seed=0), d.x_test, d.y_test)
    truth = (gt.loo_targets - base).numpy()
    assert abs(np.nanmean(grade.pearson(s, truth)) - 0.8837) < TOL
    assert abs(np.nanmean(grade.spearman(s, truth)) - 0.5451) < TOL
    assert abs(np.nanmean(grade.lds_per_test(s, gt.lds_targets, gt.lds_subsets)) - 0.7337) < TOL


def test_data_order_moves_lr_loo_truth_more_than_init(mnist):
    """Tiny slice of the P0 result: 30 removals, 3 retrain conditions."""
    d, _ = mnist
    idx = torch.arange(0, 5000, 167)[:30]
    order = torch.randperm(5000, generator=torch.Generator().manual_seed(1))

    def effects(seed, order_):
        full = order_ if order_ is not None else torch.arange(5000)
        base = per_example_loss(
            train("mnist_lr", d.x_train[full], d.y_train[full], seed=seed), d.x_test, d.y_test
        )
        rows = []
        for i in idx.tolist():
            keep = without(5000, i) if order_ is None else order_[order_ != i]
            m = train("mnist_lr", d.x_train[keep], d.y_train[keep], seed=seed)
            rows.append((per_example_loss(m, d.x_test, d.y_test) - base).numpy())
        return np.array(rows)

    a, b, c = effects(0, None), effects(1, None), effects(0, order)
    seed_s = np.nanmean(grade.spearman(a, b))
    order_s = np.nanmean(grade.spearman(a, c))
    assert seed_s > 0.85
    assert order_s < seed_s - 0.2
