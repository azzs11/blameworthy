"""P0: is single-run exact LOO stable across init seeds and data orderings?

Usage: uv run python scripts/p0_seed_noise.py SETTING SEED [ORDER_SEED]
Writes data/loo/{SETTING}_seed{SEED}[_order{ORDER_SEED}].pt over a fixed
500-example subset of the 5000 training examples.
"""

import sys

import torch

from blameworthy.benchmark import data_root, load_mnist
from blameworthy.truth import loo_sweep

SUBSET_SEED = 20261216  # fixes which 500 train examples are swept

torch.set_num_threads(2)
setting = sys.argv[1]
seed = int(sys.argv[2])
order_seed = int(sys.argv[3]) if len(sys.argv) > 3 else None
data = load_mnist()
g = torch.Generator().manual_seed(SUBSET_SEED)
idx = torch.randperm(5000, generator=g)[:500].sort().values
order = None
name = f"{setting}_seed{seed}"
if order_seed is not None:
    order = torch.randperm(5000, generator=torch.Generator().manual_seed(order_seed))
    name += f"_order{order_seed}"
st = loo_sweep(setting, data, seed, idx, data_root() / "loo" / f"{name}.pt", order=order)
print(name, "done in", round(st["seconds"]), "s")
