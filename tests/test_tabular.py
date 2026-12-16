import torch

from blameworthy import lr_exact
from blameworthy.tabular import fit_converged


def _toy(n=300, d=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    w = torch.randn(d, generator=g, dtype=torch.float64)
    y = ((x @ w + 0.5 * torch.randn(n, generator=g, dtype=torch.float64)) > 0).long()
    return x, y


def test_newton_reaches_stationary_point():
    x, y = _toy()
    l2 = 1e-2
    m = fit_converged(x, y, l2=l2)
    theta = torch.cat([m.linear.weight, m.linear.bias[:, None]], 1).detach().reshape(-1)
    g = lr_exact.grads(m, x, y).mean(0) + l2 * theta
    assert g.norm() < 1e-10


def test_warm_and_cold_start_agree():
    x, y = _toy()
    full = fit_converged(x, y, l2=1e-2)
    keep = torch.arange(len(y)) != 17
    warm = fit_converged(x[keep], y[keep], l2=1e-2, init=full)
    cold = fit_converged(x[keep], y[keep], l2=1e-2)
    for p, q in zip(warm.parameters(), cold.parameters(), strict=True):
        assert torch.allclose(p, q, atol=1e-9)


def test_influence_matches_exact_loo_when_converged():
    x, y = _toy(n=400)
    l2 = 1e-2
    m = fit_converged(x, y, l2=l2)
    xt, yt = x[:20], y[:20]
    base = torch.nn.functional.cross_entropy(m(xt), yt, reduction="none")
    inf = lr_exact.influence(m, x, y, xt, yt, damping=l2)
    eff = []
    for i in range(40):
        keep = torch.arange(len(y)) != i
        mi = fit_converged(x[keep], y[keep], l2=l2, init=m)
        eff.append(torch.nn.functional.cross_entropy(mi(xt), yt, reduction="none") - base)
    eff = torch.stack(eff).detach()
    r = torch.corrcoef(torch.stack([inf[:40].flatten().double(), eff.flatten()]))[0, 1]
    assert r > 0.99
