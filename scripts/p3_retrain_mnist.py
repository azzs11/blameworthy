"""P3 causal check on MNIST: remove flagged examples, retrain, measure accuracy.

Same injected noise as p3_mislabel_{lr,mlp}.py (10% flips, seed 7). Detector
scores come from R=10 training runs; each removal set (top-|flips| by a score)
is then retrained under E fresh (init seed, data order) pairs and evaluated on
MNIST test images 500..9999, which no other experiment uses. Gains are paired
by retraining seed against removing a random set of the same size.

Scores: self-influence (LR: closed-form IF at damping 1e-3, best for detection;
MLP: squared gradient norm) and training loss, from one run or rank-averaged
over 10.

The LR self-influence damping was picked on flip seed 7, so seed 7 results are
optimistic for self-influence; pass FLIP_SEED (e.g. 11) for a fresh draw.

Usage: uv run python scripts/p3_retrain_mnist.py SETTING [uniform|pairflip] [FLIP_SEED]
"""

import json
import sys

import numpy as np
import torch
from scipy.stats import rankdata
from torch.func import functional_call, grad, vmap

from blameworthy import lr_exact
from blameworthy.benchmark import N_TEST, data_root, load_mnist
from blameworthy.train import per_example_loss, train

torch.set_num_threads(2)
SETTING = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "uniform"
FLIP_SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 7
R, E = 10, 10
d = load_mnist(n_test=10000)
x_eval, y_eval = d.x_test[N_TEST:], d.y_test[N_TEST:]
n = len(d.y_train)
g = torch.Generator().manual_seed(FLIP_SEED)
flip_idx = torch.randperm(n, generator=g)[: n // 10]
shift = torch.randint(1, 10, (len(flip_idx),), generator=g)
y_noisy = d.y_train.clone()
y_noisy[flip_idx] = (y_noisy[flip_idx] + (shift if MODE == "uniform" else 1)) % 10
k = len(flip_idx)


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


def fit(keep, seed):
    order = keep[torch.randperm(len(keep), generator=torch.Generator().manual_seed(1000 + seed))]
    m = train(SETTING, d.x_train[order], y_noisy[order], seed=1000 + seed)
    m.eval()
    with torch.no_grad():
        return float((m(x_eval).argmax(1) == y_eval).float().mean())


si, tl = [], []
for r in range(R):
    order = (
        torch.arange(n) if r == 0 else torch.randperm(n, generator=torch.Generator().manual_seed(r))
    )
    m = train(SETTING, d.x_train[order], y_noisy[order], seed=r)
    m.eval()
    if SETTING == "mnist_lr":
        si.append(lr_exact.self_influence(m, d.x_train, y_noisy, damping=1e-3).numpy())
    else:
        si.append(grad_norm_sq(m, d.x_train, y_noisy))
    tl.append(per_example_loss(m, d.x_train, y_noisy).numpy())
    print(f"scoring run {r} done", flush=True)

rng = np.random.default_rng(20261216)
removals = {
    "none": np.array([], int),
    "oracle": flip_idx.numpy(),
    "self_influence_1run": np.argsort(-si[0])[:k],
    "train_loss_1run": np.argsort(-tl[0])[:k],
    "self_influence_avg10": np.argsort(-np.mean([rankdata(s) for s in si], 0))[:k],
    "train_loss_avg10": np.argsort(-np.mean([rankdata(s) for s in tl], 0))[:k],
}
for b in range(3):
    removals[f"random{b}"] = rng.choice(n, k, replace=False)

acc = {}
for name, drop in removals.items():
    keep = torch.from_numpy(np.setdiff1d(np.arange(n), drop))
    acc[name] = np.array([fit(keep, e) for e in range(E)])
    print(f"{name:22s} acc {acc[name].mean():.4f}", flush=True)
rand = np.mean([acc[f"random{b}"] for b in range(3)], 0)

is_flip = np.zeros(n, bool)
is_flip[flip_idx.numpy()] = True
report = {
    "setting": SETTING,
    "mode": MODE,
    "flip_seed": FLIP_SEED,
    "k": k,
    "eval_n": len(y_eval),
    "retrains": E,
}
for name, a in acc.items():
    if name.startswith("random"):
        continue
    diff = a - rand
    se = diff.std(ddof=1) / np.sqrt(E)
    report[name] = {
        "acc": round(float(a.mean()), 4),
        "precision": round(float(is_flip[removals[name]].mean()), 3)
        if len(removals[name])
        else None,
        "gain_vs_random": [round(float(diff.mean()), 4), round(float(se), 4)],
    }
report["random"] = {"acc": round(float(rand.mean()), 4)}
for runs in ("1run", "avg10"):
    diff = acc[f"self_influence_{runs}"] - acc[f"train_loss_{runs}"]
    report[f"si_minus_loss_{runs}"] = [
        round(float(diff.mean()), 4),
        round(float(diff.std(ddof=1) / np.sqrt(E)), 4),
    ]
report["per_retrain_acc"] = {name: a.round(4).tolist() for name, a in acc.items()}
print(json.dumps(report, indent=1))
suffix = f"_flip{FLIP_SEED}" if FLIP_SEED != 7 else ""
(data_root() / f"p3_retrain_{SETTING}_{MODE}{suffix}.json").write_text(json.dumps(report, indent=1))
