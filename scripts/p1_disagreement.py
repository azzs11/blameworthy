"""Cross-method referee on MNIST-LR: when IF, TRAK and TracIn disagree, who is right?

Referee = exact LOO averaged over the 10 LR retraining runs (5 seeds x orders) on
the 500-example training subset; its rank reliability is ~.9 (P2), so a single
run's noise does not decide the winner. Held-out test points only.

Questions:
  1. Does agreement between two methods predict how faithful either one is?
  2. On a test point's top-10, examples flagged by IF but not TRAK (and vice
     versa): which set is truly more influential?
  3. Does a rank-average consensus beat the best single method?

Usage: uv run python scripts/p1_disagreement.py
"""

import json

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from blameworthy import grade
from blameworthy.benchmark import data_root
from blameworthy.truth import effects


def main():
    root = data_root()
    runs = sorted((root / "loo").glob("mnist_lr_*.pt"))
    sts = [torch.load(p) for p in runs]
    idx = sts[0]["train_idx"].numpy()
    assert all((s["train_idx"].numpy() == idx).all() for s in sts)
    truth = np.mean([effects(s).numpy() for s in sts], axis=0)  # (500 train, 500 test)
    _, held = grade.tune_held_split()

    tab = json.loads((root / "p1_table_mnist_lr.json").read_text())["methods"]
    files = {
        "if": f"if_exact-1_regularization={tab['if_exact-1']['regularization']}",
        "trak50": f"trak-50_regularization={tab['trak-50']['regularization']}",
        "tracin": f"tracin-1_normalized={tab['tracin-1']['normalized']}",
    }
    sc = {
        k: torch.load(root / "scores" / f"mnist_lr_{v}.pt")["scores"].numpy()[idx]
        for k, v in files.items()
    }
    # consensus: average of within-test-point ranks of the two strong methods
    rank = {k: rankdata(v, axis=0) for k, v in sc.items()}
    sc["consensus"] = (rank["if"] + rank["trak50"]) / 2

    faith = {k: grade.spearman(v, truth)[held] for k, v in sc.items()}
    report = {"n_runs": len(sts), "faithfulness_spearman": {}}
    for k, f in faith.items():
        report["faithfulness_spearman"][k] = grade.bootstrap_ci(f)
        print(f"{k:10s} LOO-S vs 10-run truth {f.mean():+.3f}")

    # 1. agreement predicts faithfulness?
    report["agreement_vs_faithfulness"] = {}
    for a, b in [("if", "trak50"), ("if", "tracin"), ("trak50", "tracin")]:
        agree = grade.spearman(sc[a], sc[b])[held]
        r_a = spearmanr(agree, faith[a]).statistic
        r_b = spearmanr(agree, faith[b]).statistic
        report["agreement_vs_faithfulness"][f"{a}~{b}"] = {
            "mean_agreement": round(float(agree.mean()), 3),
            f"spearman_with_faith_{a}": round(float(r_a), 3),
            f"spearman_with_faith_{b}": round(float(r_b), 3),
        }
        print(
            f"agree({a},{b}) mean {agree.mean():.3f}; predicts faith {a} {r_a:+.3f}, {b} {r_b:+.3f}"
        )

    # 2. top-10 disputes: truth percentile of examples only one method puts in its top 10
    k = 10
    tr_pct = rankdata(truth, axis=0) / truth.shape[0]
    only_if, only_trak, both = [], [], []
    for j in held:
        ti = set(np.argsort(-sc["if"][:, j])[:k])
        tt = set(np.argsort(-sc["trak50"][:, j])[:k])
        only_if += [tr_pct[i, j] for i in ti - tt]
        only_trak += [tr_pct[i, j] for i in tt - ti]
        both += [tr_pct[i, j] for i in ti & tt]
    rng = np.random.default_rng(20261216)

    def ci(x):
        x = np.asarray(x)
        b = [rng.choice(x, x.size).mean() for _ in range(1000)]
        return [
            round(float(x.mean()), 3),
            [round(float(np.quantile(b, q)), 3) for q in (0.025, 0.975)],
        ]

    report["top10_disputes_truth_percentile"] = {
        "both": ci(both),
        "only_if": ci(only_if),
        "only_trak50": ci(only_trak),
        "n_disputed_per_test": round(len(only_if) / len(held), 2),
    }
    print("top-10 truth percentile:", report["top10_disputes_truth_percentile"])
    (root / "p1_disagreement.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
