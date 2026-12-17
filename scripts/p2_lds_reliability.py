"""P2: is group-removal truth (LDS half-subsets) reliable where single LOO is not?

Retrains each of dattri's 50 half-data subsets under several (seed, order)
runs and measures, per test point, the Spearman correlation across subsets of
test loss between two runs: the reliability of the LDS ground truth itself.

Usage: uv run python scripts/p2_lds_reliability.py SETTING [N_RUNS]
"""

import itertools
import json
import sys
import time

import numpy as np
import torch

from blameworthy import grade
from blameworthy.benchmark import data_root, load_ground_truth, load_mnist
from blameworthy.train import per_example_loss, train


def main():
    torch.set_num_threads(4)
    setting = sys.argv[1]
    n_runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    d = load_mnist()
    gt = load_ground_truth(setting)
    subsets = gt.lds_subsets
    path = data_root() / "lds_runs" / f"{setting}.pt"
    path.parent.mkdir(exist_ok=True)
    store = torch.load(path) if path.exists() else {}

    t0 = time.perf_counter()
    for run in range(n_runs):
        if run in store:
            continue
        losses = torch.empty(subsets.shape[0], d.x_test.shape[0])
        g = torch.Generator().manual_seed(1000 + run)
        for i, sub in enumerate(subsets):
            order = sub[torch.randperm(len(sub), generator=g)] if run > 0 else sub
            m = train(setting, d.x_train[order], d.y_train[order], seed=run)
            losses[i] = per_example_loss(m, d.x_test, d.y_test)
        store[run] = losses
        torch.save(store, path)
        print(f"run {run} done ({time.perf_counter() - t0:.0f}s)", flush=True)

    rep = {"setting": setting, "n_runs": len(store)}
    pairs = list(itertools.combinations(sorted(store), 2))
    per = np.nanmean(
        [grade.spearman(-store[a].numpy(), -store[b].numpy()) for a, b in pairs], axis=0
    )
    rep["run_vs_run_spearman_across_subsets"] = grade.bootstrap_ci(per)
    rel = [grade.spearman(-store[r].numpy(), gt.lds_targets.numpy()) for r in sorted(store)]
    rep["ours_vs_dattri_release_spearman"] = grade.bootstrap_ci(np.nanmean(rel, axis=0))
    print(json.dumps(rep, indent=1))
    out = data_root() / "p2_lds_reliability.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps(prev | {setting: rep}, indent=1))


if __name__ == "__main__":
    main()
