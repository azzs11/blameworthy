"""Is group-removal (LDS) truth still reliable for a ResNet-9?

CIFAR-2 (cat vs dog; first 5000 train / 500 test, as in dattri's
cifar2_resnet9). Retrains each of dattri's 50 released half-data subsets under
N_RUNS fresh seeds and data orders, following dattri's recipe (ResNet-9, SGD
lr .01 momentum .9, batch 64, 10 epochs, shuffled), and measures per test point
the Spearman correlation across subsets of test loss between runs: the same
reliability measured for MNIST in scripts/p2_lds_reliability.py. Also compared
with dattri's released targets. Only the LDS index/target files are downloaded
(2 MB), not the 1.8 GB of checkpoints.

Runs on the Apple GPU (MPS) if available: ~2 min per half-data retrain there,
~15 min on CPU. Resumable per subset.

The "strong" recipe checks whether low reliability is just undertraining:
OneCycle SGD (peak lr .1, nesterov, wd 5e-4), batch 128, random horizontal
flips, 20 epochs.

Usage: uv run python scripts/p4_resnet9_lds.py [N_RUNS] [dattri|strong]
"""

import itertools
import json
import sys
import time

import numpy as np
import torch
from dattri.benchmark.datasets.cifar.cifar_resnet9 import create_resnet9_model

from blameworthy import grade
from blameworthy.benchmark import HF_ROOT, _fetch, data_root

N_RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
RECIPE = sys.argv[2] if len(sys.argv) > 2 else "dattri"
KEY = "cifar2_resnet9" + ("" if RECIPE == "dattri" else f"_{RECIPE}")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
root = data_root()
base = root / "dattri" / "cifar2_resnet9"
for f in ("lds/indices_lds.pt", "lds/target_values_lds.pt"):
    if not (base / f).exists():
        _fetch(f"{HF_ROOT}/cifar2_resnet9/{f}?download=true", base / f)
subsets = torch.load(base / "lds/indices_lds.pt", map_location="cpu")
targets = torch.load(base / "lds/target_values_lds.pt", map_location="cpu")


def cifar2(train, n):
    from torchvision import datasets

    ds = datasets.CIFAR10(root / "cifar", train=train, download=True)
    t = torch.tensor(ds.targets)
    keep = ((t == 3) | (t == 5)).nonzero().flatten()[:n]
    x = torch.tensor(ds.data[keep.numpy()]).permute(0, 3, 1, 2).float().div(255)
    return (x - 0.5) / 0.5, (t[keep] == 5).long()


x_tr, y_tr = cifar2(True, 5000)
x_te, y_te = cifar2(False, 500)
x_te_d, y_te_d = x_te.to(DEV), y_te.to(DEV)


def train_and_score(idx, seed):
    torch.manual_seed(seed)
    m = create_resnet9_model(num_classes=2).to(DEV)
    g = torch.Generator().manual_seed(seed)
    x, y = x_tr[idx].to(DEV), y_tr[idx].to(DEV)
    if RECIPE == "dattri":
        epochs, bs = 10, 64
        opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
        sched = None
    else:
        epochs, bs = 20, 128
        opt = torch.optim.SGD(
            m.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4
        )
        steps = epochs * -(-len(idx) // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=steps)
    m.train()
    for _ in range(epochs):
        perm = torch.randperm(len(idx), generator=g).to(DEV)
        for s in range(0, len(idx), bs):
            b = perm[s : s + bs]
            xb = x[b]
            if sched is not None:  # random horizontal flip
                flip = (torch.rand(len(b), generator=g) < 0.5).to(DEV)
                xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(m(xb), y[b]).backward()
            opt.step()
            if sched is not None:
                sched.step()
    m.eval()
    with torch.no_grad():
        return torch.nn.functional.cross_entropy(m(x_te_d), y_te_d, reduction="none").cpu()


path = root / "lds_runs" / f"{KEY}.pt"
path.parent.mkdir(exist_ok=True)
store = torch.load(path) if path.exists() else {}
t0 = time.perf_counter()
if "--probe" in sys.argv:  # one retrain: time and accuracy
    loss = train_and_score(subsets[0].long(), seed=1)
    acc = float((loss < np.log(2)).float().mean())
    print(f"{RECIPE}: {time.perf_counter() - t0:.0f}s acc {acc:.3f}")
    sys.exit()
for run in range(N_RUNS):
    losses = store.get(run, torch.full((len(subsets), 500), float("nan")))
    for i, sub in enumerate(subsets):
        if not torch.isnan(losses[i, 0]):
            continue
        losses[i] = train_and_score(sub.long(), seed=10_000 * (run + 1) + i)
        store[run] = losses
        torch.save(store, path)
        print(f"run {run} subset {i} ({time.perf_counter() - t0:.0f}s)", flush=True)

done = [r for r in sorted(store) if not torch.isnan(store[r]).any()]
rep = {"device": DEV, "recipe": RECIPE, "n_runs": len(done)}
pairs = list(itertools.combinations(done, 2))
if pairs:
    per = np.nanmean([grade.spearman(-store[a].numpy(), -store[b].numpy()) for a, b in pairs], 0)
    rep["run_vs_run_spearman_across_subsets"] = grade.bootstrap_ci(per)
rel = [grade.spearman(-store[r].numpy(), targets.numpy()) for r in done]
rep["ours_vs_dattri_release_spearman"] = grade.bootstrap_ci(np.nanmean(rel, axis=0))
acc = [float((store[r].exp() < 2).float().mean()) for r in done]  # loss < ln 2: correct
rep["test_acc_mean_over_subsets"] = round(float(np.mean(acc)), 4)
print(json.dumps(rep, indent=1))
out = root / "p2_lds_reliability.json"
prev = json.loads(out.read_text()) if out.exists() else {}
out.write_text(json.dumps(prev | {KEY: rep}, indent=1))
