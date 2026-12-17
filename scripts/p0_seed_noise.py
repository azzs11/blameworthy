"""P0: is single-run exact LOO stable across init seeds and data orderings?

Usage: uv run python scripts/p0_seed_noise.py SETTING SEED [ORDER_SEED] [--flip FLIP_SEED]
Writes data/loo[_flip]/{SETTING}_seed{SEED}[_order{ORDER_SEED}][_flip{FLIP_SEED}].pt
over a fixed 500-example subset of the 5000 training examples. --flip trains
on labels with 10% uniform flips (blameworthy.detect.inject_flips); test
labels stay clean.
"""

import dataclasses
import sys

import torch

from blameworthy.benchmark import data_root, load_mnist
from blameworthy.detect import inject_flips
from blameworthy.truth import loo_sweep


def main():
    SUBSET_SEED = 20261216  # fixes which 500 train examples are swept

    torch.set_num_threads(2)
    args = sys.argv[1:]
    flip_seed = None
    if "--flip" in args:
        i = args.index("--flip")
        flip_seed = int(args[i + 1])
        del args[i : i + 2]
    setting = args[0]
    seed = int(args[1])
    order_seed = int(args[2]) if len(args) > 2 else None
    data = load_mnist()
    if flip_seed is not None:
        y_noisy, _ = inject_flips(data.y_train, 0.10, flip_seed, "uniform")
        data = dataclasses.replace(data, y_train=y_noisy)
    g = torch.Generator().manual_seed(SUBSET_SEED)
    idx = torch.randperm(5000, generator=g)[:500].sort().values
    order = None
    name = f"{setting}_seed{seed}"
    if order_seed is not None:
        order = torch.randperm(5000, generator=torch.Generator().manual_seed(order_seed))
        name += f"_order{order_seed}"
    if flip_seed is not None:
        name += f"_flip{flip_seed}"
    st = loo_sweep(
        setting,
        data,
        seed,
        idx,
        data_root() / ("loo" if flip_seed is None else "loo_flip") / f"{name}.pt",
        order=order,
    )
    print(name, "done in", round(st["seconds"]), "s")


if __name__ == "__main__":
    main()
