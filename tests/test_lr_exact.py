import torch
from torch import nn

from blameworthy import lr_exact
from blameworthy.train import make_model


def _setup(n=40, m=7, seed=0):
    torch.manual_seed(seed)
    model = make_model("mnist_lr").double()
    for p in model.parameters():
        p.data.normal_(0, 0.05)
    x = torch.randn(n, 1, 28, 28, dtype=torch.float64)
    y = torch.randint(0, 10, (n,))
    xt = torch.randn(m, 1, 28, 28, dtype=torch.float64)
    yt = torch.randint(0, 10, (m,))
    return model, x, y, xt, yt


def _flat_params(model):
    return torch.cat([model.linear.weight, model.linear.bias[:, None]], dim=1).reshape(-1)


def _loss_of_flat(model, x, y):
    def f(theta):
        th = theta.reshape(10, 785)
        out = x.reshape(len(x), -1) @ th[:, :784].T + th[:, 784]
        return nn.functional.cross_entropy(out, y)

    return f


def test_grads_match_autograd():
    model, x, y, *_ = _setup()
    ours = lr_exact.grads(model, x, y)
    f = _loss_of_flat(model, x[:1], y[:1])
    ref = torch.func.grad(f)(_flat_params(model).detach())
    assert torch.allclose(ours[0], ref, atol=1e-10)


def test_hessian_matches_autograd():
    model, x, y, *_ = _setup(n=12)
    ours = lr_exact.hessian(model, x)
    ref = torch.func.hessian(_loss_of_flat(model, x, y))(_flat_params(model).detach())
    assert torch.allclose(ours, ref, atol=1e-9)


def test_influence_matches_dense_formula():
    model, x, y, xt, yt = _setup()
    lam = 1e-2
    h = lr_exact.hessian(model, x) + lam * torch.eye(7850, dtype=torch.float64)
    ref = lr_exact.grads(model, x, y) @ torch.linalg.solve(h, lr_exact.grads(model, xt, yt).T)
    ours = lr_exact.influence(model, x, y, xt, yt, damping=lam)
    assert torch.allclose(ours.double(), (ref / len(x)), rtol=1e-4, atol=1e-8)


def test_self_influence_is_diagonal_of_influence():
    model, x, y, *_ = _setup(n=30)
    full = lr_exact.influence(model, x, y, x, y, damping=1e-2)
    si = lr_exact.self_influence(model, x, y, damping=1e-2)
    assert torch.allclose(si, full.diagonal(), rtol=1e-4, atol=1e-8)
    assert torch.all(si >= 0)  # PSD Hessian + damping
