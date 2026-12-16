"""P3: mislabel detection on mnist_mlp -- does run aggregation matter when runs are unstable?

Same design as p3_mislabel_lr.py (10% flips, R runs over init seed + data
order), but for the MLP, where single-run exact LOO is ~noise (P2). Scores:
  self_influence  TracIn-style: squared per-example gradient norm at the
                  final checkpoint (exact IF is not available for the MLP)
  train_loss      loss on (x_i, y_i)
Reported: single-run AUC / precision@|flips|, top-k Jaccard between runs, and
rank averaging over k runs.

Usage: uv run python scripts/p3_mislabel_mlp.py [R] [uniform|pairflip]
"""

import itertools
import json
import sys

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from torch.func import functional_call, grad, vmap

from blameworthy.benchmark import data_root, load_mnist
from blameworthy.train import per_example_loss, train

torch.set_num_threads(4)
R = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MODE = sys.argv[2] if len(sys.argv) > 2 else "uniform"
d = load_mnist()
n = len(d.y_train)
g = torch.Generator().manual_seed(7)
flip_idx = torch.randperm(n, generator=g)[: n // 10]
shift = torch.randint(1, 10, (len(flip_idx),), generator=g)
y_noisy = d.y_train.clone()
y_noisy[flip_idx] = (y_noisy[flip_idx] + (shift if MODE == "uniform" else 1)) % 10
is_flip = np.zeros(n, bool)
is_flip[flip_idx.numpy()] = True
k_flag = int(is_flip.sum())


def grad_norm_sq(model, x, y, bs=500):
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss(p, xi, yi):
        out = functional_call(model, p, (xi.unsqueeze(0),))
        return torch.nn.functional.cross_entropy(out, yi.unsqueeze(0))

    per = vmap(grad(loss), in_dims=(None, 0, 0))
    out = []
    for s in range(0, len(y), bs):
        gs = per(params, x[s : s + bs], y[s : s + bs])
        out.append(sum((v.reshape(v.shape[0], -1) ** 2).sum(1) for v in gs.values()))
    return torch.cat(out).numpy()


scores = {"self_influence": [], "train_loss": []}
for r in range(R):
    gen = torch.Generator().manual_seed(r)
    order = torch.arange(n) if r == 0 else torch.randperm(n, generator=gen)
    m = train("mnist_mlp", d.x_train[order], y_noisy[order], seed=r)
    m.eval()
    scores["self_influence"].append(grad_norm_sq(m, d.x_train, y_noisy))
    scores["train_loss"].append(per_example_loss(m, d.x_train, y_noisy).numpy())
    print(f"run {r} done", flush=True)


def prec(s):
    return float(is_flip[np.argsort(-s)[:k_flag]].mean())


def topset(s):
    return set(np.argsort(-s)[:k_flag].tolist())


report = {"mode": MODE, "runs": R, "scores": {}}
for name, runs in scores.items():
    ranks = [rankdata(s) for s in runs]
    jac = [
        len(topset(a) & topset(b)) / len(topset(a) | topset(b))
        for a, b in itertools.combinations(runs, 2)
    ]
    agg = {}
    for k in (1, 3, 5, 10):
        if k > R:
            continue
        groups = [list(range(i, i + k)) for i in range(0, R - k + 1, k)]
        agg[k] = {
            "auc": round(
                float(
                    np.mean(
                        [
                            roc_auc_score(is_flip, np.mean([ranks[i] for i in gr], 0))
                            for gr in groups
                        ]
                    )
                ),
                4,
            ),
            "prec_at_k": round(
                float(np.mean([prec(np.mean([ranks[i] for i in gr], 0)) for gr in groups])), 4
            ),
        }
    report["scores"][name] = {
        "single_run_auc": round(float(np.mean([roc_auc_score(is_flip, s) for s in runs])), 4),
        "single_run_prec_at_k": round(float(np.mean([prec(s) for s in runs])), 4),
        "topk_jaccard_between_runs": round(float(np.mean(jac)), 4),
        "rank_averaged_over_k_runs": agg,
    }
    print(name, json.dumps(report["scores"][name]), flush=True)
(data_root() / f"p3_mislabel_mlp_{MODE}.json").write_text(json.dumps(report, indent=1))
