"""Smoke tests against dattri's released ground truth (downloads ~30 MB once)."""

import pytest
import torch

from blameworthy.benchmark import load_ground_truth, load_mnist
from blameworthy.train import per_example_loss, train, without

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def setup():
    return load_mnist(), load_ground_truth("mnist_lr")


def test_ground_truth_shapes(setup):
    _, gt = setup
    assert gt.loo_targets.shape == (5000, 500)
    assert torch.equal(gt.loo_removed, torch.arange(5000))
    assert gt.lds_subsets.shape == (50, 2500)
    assert len(gt.full_models) == 50


@pytest.mark.parametrize("i", [0, 2500, 4999])
def test_reproduces_dattri_loo_row(setup, i):
    data, gt = setup
    keep = without(5000, i)
    m = train("mnist_lr", data.x_train[keep], data.y_train[keep], seed=0)
    loss = per_example_loss(m, data.x_test, data.y_test)
    # float reassociation across machines; LOO effects themselves median ~4e-4
    assert (loss - gt.loo_targets[i]).abs().max() < 1e-4
