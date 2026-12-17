"""`blameworthy flag` on six OpenML tables, against cleanlab and random.

Each table: up to 5000 training rows, 10% of labels flipped (uniform, always
to a different class); a clean validation set (for --val) and a clean test set,
disjoint. Three flip seeds per table. Scores compared:

  oof       blameworthy default (out-of-fold loss, converged L2 LR)
  si+val    blameworthy --val (self-influence + validation harm; clean val)
  cleanlab  cleanlab.rank.get_label_quality_scores on 5-fold out-of-fold
            probabilities of sklearn LogisticRegression (the standard recipe)

Reports AUROC and precision at k = number of flips, and remove-and-retrain:
drop the top 8% by each score, refit, clean-test accuracy minus the mean of
10 random 8% removals (oracle: drop exactly the flipped rows). Also cleanlab's
own operating point (find_label_issues): how many rows it flags and their
precision/recall, next to `flag`'s default 8%.

Usage: uv run python scripts/p4_cli_bench.py
"""

import json
import warnings

import numpy as np
import torch
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from blameworthy.benchmark import data_root
from blameworthy.detect import encode_table, inject_flips, suspicion_scores
from blameworthy.tabular import fit_converged


def main():
    warnings.filterwarnings("ignore")
    root = data_root()
    TABLES = {  # name: (openml kwargs, label column)
        "adult": ({"name": "adult", "version": 2}, "class"),
        "bank-marketing": ({"data_id": 1461, "parser": "liac-arff"}, "Class"),
        "spambase": ({"data_id": 44, "parser": "liac-arff"}, "class"),
        "credit-g": ({"name": "credit-g", "version": 1}, "class"),
        "segment": ({"name": "segment", "version": 1}, "class"),
        "letter": ({"name": "letter", "version": 1}, "class"),
    }
    SEEDS = (101, 102, 103)
    FRAC, L2 = 0.08, 1e-3

    def acc_after(x, y, keep, x_te, y_te):
        m = fit_converged(x[keep], y[keep], l2=L2)
        with torch.no_grad():
            return float((m(x_te).argmax(1) == y_te).double().mean())

    report = {}
    for name, (kw, label) in TABLES.items():
        df = fetch_openml(as_frame=True, data_home=str(root / "openml"), **kw).frame.dropna()
        df[label] = df[label].astype(str)
        df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
        n = min(5000, int(0.6 * len(df)))
        n_val = min(1000, (len(df) - n) // 2)
        tr, va, te = df[:n], df[n : n + n_val], df[n + n_val : n + n_val + 2000]
        x, y_clean, classes, state = encode_table(tr, label)
        x_val, y_val, _, _ = encode_table(va, label, classes=classes, like=state)
        x_te, y_te, _, _ = encode_table(te, label, classes=classes, like=state)
        k_drop = int(FRAC * n)
        rows = []
        for seed in SEEDS:
            y, idx = inject_flips(y_clean, frac=0.10, seed=seed, n_classes=len(classes))
            is_flip = np.zeros(n, bool)
            is_flip[idx.numpy()] = True
            probs = cross_val_predict(
                LogisticRegression(max_iter=2000),
                x.numpy(),
                y.numpy(),
                cv=5,
                method="predict_proba",
            )
            scores = {
                "oof": suspicion_scores(x, y, l2=L2),
                "si+val": suspicion_scores(x, y, x_val, y_val, l2=L2),
                "cleanlab": -get_label_quality_scores(y.numpy(), probs),
            }
            rng = np.random.default_rng(seed)
            rand = np.mean(
                [acc_after(x, y, rng.permutation(n)[k_drop:], x_te, y_te) for _ in range(10)]
            )
            r = {
                "seed": seed,
                "acc_noisy": acc_after(x, y, np.arange(n), x_te, y_te),
                "acc_random_drop": rand,
                "oracle_gain": acc_after(x, y, np.flatnonzero(~is_flip), x_te, y_te) - rand,
            }
            k = int(is_flip.sum())
            for s_name, s in scores.items():
                order = np.argsort(-s, kind="stable")
                r[s_name] = {
                    "auroc": roc_auc_score(is_flip, s),
                    "prec_at_k": float(is_flip[order[:k]].mean()),
                    "gain": acc_after(x, y, order[k_drop:], x_te, y_te) - rand,
                }
            issues = find_label_issues(y.numpy(), probs, n_jobs=1)
            r["cleanlab_own_point"] = {
                "flagged": int(issues.sum()),
                "precision": float(is_flip[issues].mean()) if issues.any() else 0.0,
                "recall": float(is_flip[issues].sum() / k),
            }
            rows.append(r)
            print(name, seed, {s: r[s] for s in scores}, flush=True)

        def mean(*path, rows=rows):
            vals = rows
            for p in path:
                vals = [v[p] for v in vals]
            return round(float(np.mean(vals)), 4)

        report[name] = {
            "n_train": n,
            "n_classes": len(classes),
            "acc_noisy": mean("acc_noisy"),
            "oracle_gain": mean("oracle_gain"),
            **{
                s: {m: mean(s, m) for m in ("auroc", "prec_at_k", "gain")}
                for s in ("oof", "si+val", "cleanlab")
            },
            "cleanlab_own_point": {
                m: mean("cleanlab_own_point", m) for m in ("flagged", "precision", "recall")
            },
            "runs": rows,
        }
        print(name, {k: v for k, v in report[name].items() if k != "runs"}, flush=True)

    (root / "p4_cli_bench.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
