import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from blameworthy import lr_exact
from blameworthy.detect import grad_norm_sq, inject_flips, rank_average, top_k
from blameworthy.tabular import SoftmaxRegression


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(10, 300),
    frac=st.floats(0.0, 1.0),
    seed=st.integers(0, 10_000),
    mode=st.sampled_from(["uniform", "pairflip"]),
)
def test_inject_flips_changes_exactly_the_flipped(n, frac, seed, mode):
    y = torch.randint(0, 10, (n,), generator=torch.Generator().manual_seed(seed))
    noisy, idx = inject_flips(y, frac, seed, mode)
    assert len(idx) == int(frac * n)
    assert len(set(idx.tolist())) == len(idx)
    changed = (noisy != y).nonzero().flatten()
    assert sorted(changed.tolist()) == sorted(idx.tolist())
    if mode == "pairflip":
        assert ((y[idx] + 1) % 10 == noisy[idx]).all()


def test_inject_flips_deterministic():
    y = torch.arange(100) % 10
    a, ia = inject_flips(y, 0.1, 3)
    b, ib = inject_flips(y, 0.1, 3)
    assert torch.equal(a, b) and torch.equal(ia, ib)


def test_grad_norm_matches_closed_form_for_lr():
    torch.manual_seed(0)
    model = SoftmaxRegression(5, 3)
    x, y = torch.randn(40, 5, dtype=torch.float64), torch.randint(0, 3, (40,))
    g = lr_exact.grads(model, x, y)
    assert np.allclose(grad_norm_sq(model, x, y, bs=7), (g**2).sum(1).numpy())


def test_rank_average_and_top_k():
    a, b = np.array([3.0, 1.0, 2.0]), np.array([30.0, 20.0, 10.0])
    assert np.allclose(rank_average([a, b]), [3.0, 1.5, 1.5])
    assert top_k(a, 2).tolist() == [0, 2]
