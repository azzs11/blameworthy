"""Grade attribution scores against exact LOO truth (and LDS).

Every metric is computed per test point (a column), across training examples,
then averaged; uncertainty is a bootstrap over test points.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import rankdata

METRICS = ("lds", "loo_pearson", "loo_spearman", "top10")


def _colwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(0)
    b = b - b.mean(0)
    den = np.sqrt((a * a).sum(0) * (b * b).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(0) / den


def pearson(scores: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return _colwise_pearson(np.asarray(scores, float), np.asarray(truth, float))


def spearman(scores: np.ndarray, truth: np.ndarray) -> np.ndarray:
    rs = rankdata(np.asarray(scores, float), axis=0)
    rt = rankdata(np.asarray(truth, float), axis=0)
    return _colwise_pearson(rs, rt)


def topk_overlap(scores: np.ndarray, truth: np.ndarray, k: int = 10) -> np.ndarray:
    """Fraction of the truth's top-k (largest effect) that the method also puts in its top-k."""
    s = np.argsort(-np.asarray(scores), axis=0)[:k]
    t = np.argsort(-np.asarray(truth), axis=0)[:k]
    return np.array([len(set(s[:, j]) & set(t[:, j])) / k for j in range(s.shape[1])])


def lds_per_test(scores: np.ndarray, lds_targets: torch.Tensor, lds_subsets: torch.Tensor):
    """dattri's LDS: Spearman between summed scores over each subset and the subset model's loss.

    Re-implemented (vectorised) to avoid a Python loop per test point; checked
    against dattri.metric.lds in tests. dattri stores LDS targets as negated
    loss, so LOO-oriented scores correlate positively without a sign flip.
    """
    s = np.asarray(scores, float)
    sub = np.asarray(lds_subsets)
    summed = np.stack([s[sub[i]].sum(0) for i in range(sub.shape[0])])  # (m, n_test)
    return spearman(summed, np.asarray(lds_targets, float))


def grade(scores, truth, lds_targets=None, lds_subsets=None) -> dict[str, np.ndarray]:
    out = {
        "loo_pearson": pearson(scores, truth),
        "loo_spearman": spearman(scores, truth),
        "top10": topk_overlap(scores, truth),
    }
    if lds_targets is not None:
        out["lds"] = lds_per_test(scores, lds_targets, lds_subsets)
    return out


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list:
    """[mean, [2.5%, 97.5%]] over the entries of x (NaNs dropped)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n_boot, len(x))).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(float(x.mean()), 4), [round(float(lo), 4), round(float(hi), 4)]]


def bootstrap_ci_2way(
    scores: np.ndarray,
    truth: np.ndarray,
    metric: str = "spearman",
    n_boot: int = 200,
    seed: int = 0,
) -> list:
    """Like bootstrap_ci for a per-test-point metric, but resampling training
    rows (with replacement) as well as test columns, so the interval also
    covers which training examples happened to be scored."""
    fn = {"spearman": spearman, "pearson": pearson}[metric]
    scores, truth = np.asarray(scores, float), np.asarray(truth, float)
    point = float(np.nanmean(fn(scores, truth)))
    rng = np.random.default_rng(seed)
    n, m = scores.shape
    boots = []
    for _ in range(n_boot):
        r, c = rng.integers(0, n, n), rng.integers(0, m, m)
        boots.append(np.nanmean(fn(scores[np.ix_(r, c)], truth[np.ix_(r, c)])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(point, 4), [round(float(lo), 4), round(float(hi), 4)]]


def tune_held_split(n_test: int = 500, seed: int = 20261216):
    perm = np.random.default_rng(seed).permutation(n_test)
    h = n_test // 2
    return np.sort(perm[:h]), np.sort(perm[h:])


# Tuned reference methods on the held-out half (results/p1_table_*.json; a test
# keeps these in sync). Mean over held-out test points.
REFERENCE = {
    "mnist_lr": {
        "influence function (exact)": {"lds": 0.7337, "loo_spearman": 0.5423, "top10": 0.6808},
        "TRAK-50": {"lds": 0.6524, "loo_spearman": 0.3829, "top10": 0.5836},
        "TracIn": {"lds": 0.1828, "loo_spearman": 0.0477, "top10": 0.106},
    },
    "mnist_mlp": {  # LOO metrics omitted: single-run LOO truth is ~noise here
        "TracIn": {"lds": 0.1038},
        "TRAK-10": {"lds": 0.1009},
    },
}
# What a perfect method could reach, given how noisy each truth is (README results 2-3).
CEILING = {
    "mnist_lr": {"lds": 0.934, "loo_spearman": 0.64},
    "mnist_mlp": {"lds": 0.773, "loo_spearman": None},  # single-run LOO is ~noise
}


def grade_against_benchmark(scores: np.ndarray, setting: str, root=None) -> dict:
    """Grade a (5000, 500) score matrix on dattri's MNIST slice, held-out half.

    scores[i, j]: how much training example i helps test example j (positive =
    removing it would raise j's loss), the orientation of influence functions.
    LOO truth is dattri's single-run table; LOO metrics are per test point, so a
    per-test baseline loss doesn't matter. Returns metric -> [mean, [lo, hi]],
    with a two-way bootstrap (train rows and test points).
    """
    from blameworthy.benchmark import N_TEST, N_TRAIN, load_targets

    s = np.asarray(scores, float)
    if s.shape != (N_TRAIN, N_TEST):
        raise ValueError(f"scores must be ({N_TRAIN}, {N_TEST}) train x test, got {s.shape}")
    t = load_targets(setting, root)
    _, held = tune_held_split()
    loo = t.loo_targets.numpy()[:, held]
    s_h = s[:, held]
    out = {
        "loo_spearman": bootstrap_ci_2way(s_h, loo, "spearman", n_boot=200),
        "top10": bootstrap_ci(topk_overlap(s_h, loo)),
        "lds": bootstrap_ci(lds_per_test(s_h, t.lds_targets[:, held], t.lds_subsets)),
    }
    return out
