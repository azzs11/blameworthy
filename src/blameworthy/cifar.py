"""CIFAR-2 (cat vs dog) with dattri's ResNet-9: data and the two training recipes.

dattri's cifar2_resnet9 setting uses the first 5000 cat/dog training images and
the first 500 test images, in dataset order. "dattri" is its recipe (SGD lr
.01, momentum .9, batch 64, 10 epochs); "strong" trains the same model better
(OneCycle SGD peak lr .1, nesterov, wd 5e-4, batch 128, horizontal flips, 20
epochs): 73% vs 61% test accuracy on half-data subsets.
"""

from __future__ import annotations

import torch

from blameworthy.benchmark import data_root

RECIPES = ("dattri", "strong")


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_cifar2(train: bool, n: int):
    """(x normalised to [-1, 1], y with dog=1), first n cat/dog images."""
    from torchvision import datasets

    ds = datasets.CIFAR10(data_root() / "cifar", train=train, download=True)
    t = torch.tensor(ds.targets)
    keep = ((t == 3) | (t == 5)).nonzero().flatten()[:n]
    x = torch.tensor(ds.data[keep.numpy()]).permute(0, 3, 1, 2).float().div(255)
    return (x - 0.5) / 0.5, (t[keep] == 5).long()


def train_resnet9(x: torch.Tensor, y: torch.Tensor, seed: int, recipe: str = "dattri"):
    """Train dattri's ResNet-9 on (x, y) already on the target device."""
    from dattri.benchmark.datasets.cifar.cifar_resnet9 import create_resnet9_model

    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe!r}")
    dev = x.device
    torch.manual_seed(seed)
    m = create_resnet9_model(num_classes=2).to(dev)
    g = torch.Generator().manual_seed(seed)
    n = len(y)
    if recipe == "dattri":
        epochs, bs = 10, 64
        opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
        sched = None
    else:
        epochs, bs = 20, 128
        opt = torch.optim.SGD(
            m.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4
        )
        steps = epochs * -(-n // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=steps)
    m.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g).to(dev)
        for s in range(0, n, bs):
            b = perm[s : s + bs]
            xb = x[b]
            if sched is not None:  # random horizontal flip
                flip = (torch.rand(len(b), generator=g) < 0.5).to(dev)
                xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(m(xb), y[b]).backward()
            opt.step()
            if sched is not None:
                sched.step()
    return m.eval()


@torch.no_grad()
def penultimate(model, x: torch.Tensor, bs: int = 500) -> torch.Tensor:
    """Inputs to the final linear layer, float64 on CPU."""
    feats = []
    h = model.linear.register_forward_hook(lambda _m, inp, _o: feats.append(inp[0].cpu()))
    try:
        for s in range(0, len(x), bs):
            model(x[s : s + bs])
    finally:
        h.remove()
    return torch.cat(feats).double()
