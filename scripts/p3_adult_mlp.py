"""Adult with a second model class: a small MLP (non-convex, SGD).

(a) Truth reliability: exact LOO for 200 random training examples x 500 test
    points, under 3 runs (init seed and data order both differ). Compare with
    converged logistic regression on the same data (deterministic: reliability
    1) and the MNIST MLP (~0).
(b) Mislabel detection + remove-and-retrain with 10% injected flips (fresh flip
    seed 43): training loss, out-of-fold loss and squared gradient norm, from 1
    run or rank-averaged over 10; remove the top 10%, retrain 10x, accuracy on
    held-out test rows vs removing a random 10% and vs removing the true flips.

MLP: 108 -> 64 -> 2, ReLU, SGD lr .05 momentum .9, batch 128, 10 epochs
(test accuracy .85, same as the converged logistic regression).

Usage: uv run python scripts/p3_adult_mlp.py
"""

import itertools
import json

import numpy as np
import torch
from torch import nn

from blameworthy import grade
from blameworthy.benchmark import data_root
from blameworthy.detect import grad_norm_sq, rank_average, top_k
from blameworthy.tabular import load_adult


def main():
    torch.set_num_threads(2)
    D = load_adult()
    x, x_test = D.x_train.float(), D.x_test.float()
    n = len(D.y_train)
    x_ev, y_ev = x_test[2000:], D.y_test[2000:]

    def fit(xs, ys, seed, epochs=10):
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        m = nn.Sequential(nn.Linear(xs.shape[1], 64), nn.ReLU(), nn.Linear(64, 2))
        opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9)
        for _ in range(epochs):
            p = torch.randperm(len(ys), generator=g)
            for s in range(0, len(ys), 128):
                b = p[s : s + 128]
                opt.zero_grad()
                nn.functional.cross_entropy(m(xs[b]), ys[b]).backward()
                opt.step()
        return m

    def test_loss(m, xs, ys):
        with torch.no_grad():
            return nn.functional.cross_entropy(m(xs), ys, reduction="none").numpy()

    report = {}

    # (a) truth reliability
    rng = np.random.default_rng(20261216)
    rows = rng.choice(n, 200, replace=False)
    xt, yt = x_test[:500], D.y_test[:500]
    runs = []
    for run in range(3):
        base = test_loss(fit(x, D.y_train, seed=run), xt, yt)
        eff = np.empty((200, 500))
        for r, i in enumerate(rows):
            keep = np.setdiff1d(np.arange(n), [i])
            eff[r] = test_loss(fit(x[keep], D.y_train[keep], seed=run), xt, yt) - base
        runs.append(eff)
        print(f"truth run {run} done", flush=True)
    rel = {}
    for metric in ("pearson", "spearman"):
        fn = getattr(grade, metric)
        per = np.nanmean([fn(a, b) for a, b in itertools.combinations(runs, 2)], 0)
        rel[metric] = grade.bootstrap_ci(per)
    report["truth_reliability_run_vs_run"] = rel
    print("adult mlp truth reliability", rel, flush=True)

    # (b) detection + remove-and-retrain
    g = torch.Generator().manual_seed(43)
    flip = torch.randperm(n, generator=g)[: n // 10].numpy()
    y_noisy = D.y_train.clone()
    y_noisy[flip] = 1 - y_noisy[flip]
    is_flip = np.zeros(n, bool)
    is_flip[flip] = True
    k = len(flip)

    loss_runs, gn_runs = [], []
    for r in range(10):
        m = fit(x, y_noisy, seed=100 + r)
        loss_runs.append(test_loss(m, x, y_noisy))
        gn_runs.append(grad_norm_sq(m, x, y_noisy))
    oof = np.empty(n)
    folds = np.random.default_rng(123).permutation(n) % 5
    for f in range(5):
        tr, te = folds != f, folds == f
        oof[te] = test_loss(fit(x[tr], y_noisy[tr], seed=200 + f), x[te], y_noisy[te])

    removals = {
        "oracle": flip,
        "train_loss_1run": top_k(loss_runs[0], k),
        "train_loss_avg10": top_k(rank_average(loss_runs), k),
        "grad_norm_1run": top_k(gn_runs[0], k),
        "grad_norm_avg10": top_k(rank_average(gn_runs), k),
        "oof_loss": top_k(oof, k),
    }
    rr = np.random.default_rng(7)
    for b in range(5):
        removals[f"random{b}"] = rr.choice(n, k, replace=False)

    def acc_after(drop, e):
        keep = np.setdiff1d(np.arange(n), drop)
        m = fit(x[keep], y_noisy[keep], seed=1000 + e)
        with torch.no_grad():
            return float((m(x_ev).argmax(1) == y_ev).float().mean())

    E = 10
    acc = {name: np.array([acc_after(d, e) for e in range(E)]) for name, d in removals.items()}
    rand = np.mean([acc[f"random{b}"] for b in range(5)], 0)
    det = {}
    for name, a in acc.items():
        if name.startswith("random"):
            continue
        diff = a - rand
        det[name] = {
            "precision": round(float(is_flip[removals[name]].mean()), 3),
            "acc": round(float(a.mean()), 4),
            "gain_vs_random": [
                round(float(diff.mean()), 4),
                round(float(diff.std(ddof=1) / np.sqrt(E)), 4),
            ],
        }
        print(name, det[name], flush=True)
    det["random"] = {"acc": round(float(rand.mean()), 4)}
    jac = [
        len(set(top_k(a, k)) & set(top_k(b, k))) / len(set(top_k(a, k)) | set(top_k(b, k)))
        for a, b in itertools.combinations(loss_runs, 2)
    ]
    det["train_loss_topk_jaccard_between_runs"] = round(float(np.mean(jac)), 3)
    report["injected_10pct_flip43"] = det
    (data_root() / "p3_adult_mlp.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
