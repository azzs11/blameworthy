"""P3: mislabel detection on mnist_lr with injected label flips.

10% of the 5000 training labels are flipped to a uniformly random other class
(fixed seed). The model is trained R times under different (init seed, data
order). Per run, examples are ranked by
  - self-influence (closed-form IF, damping from P1 tuning), and
  - training loss (the baseline that's easy to forget).
Reported: AUC and precision@|flips| per single run (mean, sd over runs); the
same for a stability-aware score that averages per-run ranks over k runs;
and how stable the top-|flips| flag set is between runs (Jaccard).

Noise modes: "uniform" (random other class) or "pairflip" (y -> y+1 mod 10,
the structured noise used in the co-teaching literature). Self-influence is
computed at several dampings, since the P1 value was tuned for LOO, not this.

Usage: uv run python scripts/p3_mislabel_lr.py [R] [uniform|pairflip]
"""

import itertools
import json
import sys

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from blameworthy import lr_exact
from blameworthy.benchmark import data_root, load_mnist
from blameworthy.detect import inject_flips
from blameworthy.train import per_example_loss, train


def main():
    torch.set_num_threads(4)
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    MODE = sys.argv[2] if len(sys.argv) > 2 else "uniform"
    FLIP_FRAC, FLIP_SEED = 0.10, 7
    DAMPINGS = (1e-3, 0.0178, 0.1, 1.0)

    d = load_mnist()
    n = len(d.y_train)
    y_noisy, flip_idx = inject_flips(d.y_train, FLIP_FRAC, FLIP_SEED, MODE)
    is_flip = np.zeros(n, bool)
    is_flip[flip_idx.numpy()] = True
    k_flag = int(is_flip.sum())

    scores = {f"self_influence@{lam:g}": [] for lam in DAMPINGS} | {"train_loss": []}
    for r in range(R):
        order = (
            torch.arange(n)
            if r == 0
            else torch.randperm(n, generator=torch.Generator().manual_seed(r))
        )
        m = train("mnist_lr", d.x_train[order], y_noisy[order], seed=r)
        for lam in DAMPINGS:
            scores[f"self_influence@{lam:g}"].append(
                lr_exact.self_influence(m, d.x_train, y_noisy, damping=lam).numpy()
            )
        scores["train_loss"].append(per_example_loss(m, d.x_train, y_noisy).numpy())
        print(f"run {r} done", flush=True)

    def prec_at_k(s):
        return float(is_flip[np.argsort(-s)[:k_flag]].mean())

    def topset(s):
        return set(np.argsort(-s)[:k_flag].tolist())

    report = {"mode": MODE, "n_flipped": k_flag, "runs": R, "scores": {}}
    for name, runs in scores.items():
        aucs = [roc_auc_score(is_flip, s) for s in runs]
        precs = [prec_at_k(s) for s in runs]
        jac = [
            len(topset(a) & topset(b)) / len(topset(a) | topset(b))
            for a, b in itertools.combinations(runs, 2)
        ]
        ranks = [rankdata(s) for s in runs]
        agg = {}
        for k in (1, 3, 5, 10):
            if k > R:
                continue
            # disjoint groups of k runs where possible; else sliding windows
            groups = [list(range(i, i + k)) for i in range(0, R - k + 1, k)] or [list(range(k))]
            a = [roc_auc_score(is_flip, np.mean([ranks[i] for i in grp], 0)) for grp in groups]
            p = [prec_at_k(np.mean([ranks[i] for i in grp], 0)) for grp in groups]
            agg[k] = {"auc": round(float(np.mean(a)), 4), "prec_at_k": round(float(np.mean(p)), 4)}
        report["scores"][name] = {
            "single_run_auc": [round(float(np.mean(aucs)), 4), round(float(np.std(aucs)), 4)],
            "single_run_prec_at_k": [
                round(float(np.mean(precs)), 4),
                round(float(np.std(precs)), 4),
            ],
            "topk_jaccard_between_runs": [
                round(float(np.mean(jac)), 4),
                round(float(np.std(jac)), 4),
            ],
            "rank_averaged_over_k_runs": agg,
        }
        r_ = report["scores"][name]
        print(
            f"{name:22s} AUC {r_['single_run_auc'][0]:.4f}  "
            f"P@k {r_['single_run_prec_at_k'][0]:.4f}  "
            f"jaccard {r_['topk_jaccard_between_runs'][0]:.3f}  "
            f"P@k avg10 {r_['rank_averaged_over_k_runs'].get(10, {}).get('prec_at_k')}",
            flush=True,
        )

    best_si = max(
        (k for k in scores if k.startswith("self_influence")),
        key=lambda k: report["scores"][k]["single_run_prec_at_k"][0],
    )
    report["best_self_influence_damping"] = best_si
    si = np.mean([rankdata(s) for s in scores[best_si]], 0)
    tl = np.mean([rankdata(s) for s in scores["train_loss"]], 0)
    report["overlap_top_flags_si_vs_loss"] = round(len(topset(si) & topset(tl)) / k_flag, 4)
    print("overlap of top flags, self-influence vs loss:", report["overlap_top_flags_si_vs_loss"])
    (data_root() / f"p3_mislabel_lr_{MODE}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
