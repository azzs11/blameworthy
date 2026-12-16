"""P0: is single-seed exact LOO stable across seeds? (mnist_lr, 500-example subset)

Usage: uv run python scripts/p0_seed_noise.py SEED [ORDER_SEED]
Writes data/loo/mnist_lr_seed{SEED}[_order{ORDER_SEED}].pt
"""

import sys

import torch

from blameworthy.benchmark import data_root, load_mnist
from blameworthy.truth import loo_sweep

SUBSET_SEED = 20261216  # fixes which 500 train examples are swept

torch.set_num_threads(2)
seed = int(sys.argv[1])
order_seed = int(sys.argv[2]) if len(sys.argv) > 2 else None
data = load_mnist()
g = torch.Generator().manual_seed(SUBSET_SEED)
idx = torch.randperm(5000, generator=g)[:500].sort().values
order = None
name = f"mnist_lr_seed{seed}"
if order_seed is not None:
    order = torch.randperm(5000, generator=torch.Generator().manual_seed(order_seed))
    name += f"_order{order_seed}"
st = loo_sweep("mnist_lr", data, seed, idx, data_root() / "loo" / f"{name}.pt", order=order)
print(name, "done in", round(st["seconds"]), "s")
