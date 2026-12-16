import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import pearsonr, spearmanr

from blameworthy import grade


def _rand(seed, n=60, m=8):
    r = np.random.default_rng(seed)
    t = r.normal(size=(n, m))
    return t + r.normal(size=(n, m)), t


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000))
def test_pearson_spearman_match_scipy(seed):
    s, t = _rand(seed)
    for j in range(t.shape[1]):
        assert np.isclose(grade.pearson(s, t)[j], pearsonr(s[:, j], t[:, j])[0])
        assert np.isclose(grade.spearman(s, t)[j], spearmanr(s[:, j], t[:, j])[0])


def test_topk_perfect_and_monotone_invariant():
    _, t = _rand(1)
    assert np.all(grade.topk_overlap(t, t) == 1.0)
    assert np.all(grade.topk_overlap(np.exp(t), t) == 1.0)  # rank-only


def test_lds_matches_dattri():
    from dattri.metric import lds

    r = np.random.default_rng(0)
    s = r.normal(size=(200, 6)).astype(np.float32)
    subsets = torch.stack([torch.randperm(200)[:100] for _ in range(20)])
    targets = torch.tensor(r.normal(size=(20, 6)), dtype=torch.float32)
    ours = grade.lds_per_test(s, targets, subsets)
    ref = lds(torch.tensor(s), (targets, subsets))[0].numpy()
    assert np.allclose(ours, ref, atol=1e-5)


def test_bootstrap_ci_brackets_mean():
    x = np.random.default_rng(0).normal(0.3, 1, 400)
    m, (lo, hi) = grade.bootstrap_ci(x)
    assert lo < m < hi
    assert abs(m - 0.3) < 0.2


def test_split_is_disjoint_and_complete():
    a, b = grade.tune_held_split(500)
    assert len(set(a) & set(b)) == 0 and len(a) + len(b) == 500


def test_bootstrap_2way_contains_point_and_is_wider():
    rng = np.random.default_rng(0)
    # shared per-row effect makes rows matter: two-way CI should be wider
    row = rng.normal(size=(200, 1))
    truth = row + 0.5 * rng.normal(size=(200, 60))
    scores = truth + rng.normal(size=(200, 60)) + 2 * rng.normal(size=(200, 1))
    m, (lo, hi) = grade.bootstrap_ci_2way(scores, truth, n_boot=100)
    m1, (lo1, hi1) = grade.bootstrap_ci(grade.spearman(scores, truth))
    assert lo <= m <= hi and abs(m - m1) < 1e-3
    assert hi - lo > hi1 - lo1
