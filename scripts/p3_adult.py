"""P3 on real tabular data (Adult): detect mislabels, then remove-and-retrain.

Model: converged L2 logistic regression (exact Newton), so retraining is
deterministic and the influence function is exact (see tabular.py tests).
Test rows are split into validation (2000, used only by the val-harm score)
and evaluation (8000, used only for held-out accuracy).

Scores (higher = more suspicious):
  self_influence  g_iᵀ H⁻¹ g_i / n
  train_loss      loss of the trained model on (x_i, y_i)
  val_harm        -(sum over validation points of the influence of i), i.e.
                  how much removing i is predicted to LOWER validation loss
  si+val          rank average of self_influence and val_harm
  oof_loss        out-of-fold loss (5-fold): each example scored by a model that
                  never saw it; the confident-learning-style baseline
                  (Northcutt et al. 2021), no influence involved
  oof+val         rank average of oof_loss and val_harm

Part A (injected, 5 flip seeds): flip 10% of training labels; AUC, precision@|flips|; then
remove the top-|flips| by each score, retrain, held-out accuracy, compared to
removing random examples and to removing exactly the flipped ones (oracle).
Part B (natural): no injection; remove top 1/2/5% by each score, retrain;
held-out accuracy minus random-removal accuracy (20 random draws), with a
paired bootstrap CI over evaluation rows.

Usage: uv run python scripts/p3_adult.py
"""

import json
import sys

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from blameworthy import lr_exact
from blameworthy.benchmark import data_root
from blameworthy.tabular import fit_converged, load_adult


def main():
    torch.set_num_threads(4)
    L2 = 1e-3
    D = load_adult()
    x_val, y_val = D.x_test[:2000], D.y_test[:2000]
    x_ev, y_ev = D.x_test[2000:], D.y_test[2000:]
    n = len(D.y_train)
    rng = np.random.default_rng(0)

    def fit(x, y):
        return fit_converged(x, y, l2=L2)

    def correct(m):
        with torch.no_grad():
            return (m(x_ev).argmax(1) == y_ev).numpy().astype(float)

    def scores_for(y_train):
        m = fit(D.x_train, y_train)
        si = lr_exact.self_influence(m, D.x_train, y_train, damping=L2).double().numpy()
        with torch.no_grad():
            tl = torch.nn.functional.cross_entropy(m(D.x_train), y_train, reduction="none").numpy()
        inf_val = (
            lr_exact.influence(m, D.x_train, y_train, x_val, y_val, damping=L2).double().numpy()
        )
        vh = -inf_val.sum(1)
        combo = (rankdata(si) + rankdata(vh)) / 2
        oof = np.empty(n)
        folds = np.random.default_rng(123).permutation(n) % 5
        for f in range(5):
            tr, te = folds != f, folds == f
            mf = fit(D.x_train[tr], y_train[tr])
            with torch.no_grad():
                oof[te] = torch.nn.functional.cross_entropy(
                    mf(D.x_train[te]), y_train[te], reduction="none"
                ).numpy()
        oof_val = (rankdata(oof) + rankdata(vh)) / 2
        return m, {
            "self_influence": si,
            "train_loss": tl,
            "val_harm": vh,
            "si+val": combo,
            "oof_loss": oof,
            "oof+val": oof_val,
        }

    def remove_and_retrain(y_train, drop):
        keep = np.ones(n, bool)
        keep[drop] = False
        return correct(fit(D.x_train[keep], y_train[keep]))

    def paired_ci(a, b, n_boot=2000):
        d = a - b
        boots = rng.choice(d, (n_boot, len(d))).mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return [round(float(d.mean()), 4), [round(float(lo), 4), round(float(hi), 4)]]

    report = {}

    # ---- Part A: injected flips, replicated over flip seeds
    # `confirm`: fresh flip seeds, Part A only. The headline score (si+val) was
    # picked after seeing seeds 7-19, so it is re-tested on seeds never looked at.
    CONFIRM = len(sys.argv) > 1 and sys.argv[1] == "confirm"
    FLIP_SEEDS = (23, 29, 31, 37, 41) if CONFIRM else (7, 11, 13, 17, 19)
    per_seed = []
    for fs in FLIP_SEEDS:
        g = np.random.default_rng(fs)
        flip = g.choice(n, n // 10, replace=False)
        y_noisy = D.y_train.clone()
        y_noisy[flip] = 1 - y_noisy[flip]
        is_flip = np.zeros(n, bool)
        is_flip[flip] = True
        k = len(flip)
        m_noisy, sc = scores_for(y_noisy)
        base = correct(m_noisy)
        oracle = remove_and_retrain(y_noisy, flip)
        rand = np.mean(
            [remove_and_retrain(y_noisy, rng.choice(n, k, replace=False)) for _ in range(20)], 0
        )
        row = {"noisy": base.mean(), "oracle": oracle.mean(), "random": rand.mean()}
        for name, s in sc.items():
            top = np.argsort(-s)[:k]
            acc = remove_and_retrain(y_noisy, top)
            row[name] = {
                "auc": roc_auc_score(is_flip, s),
                "prec_at_k": float(is_flip[top].mean()),
                "acc": acc.mean(),
                "gain_vs_random": paired_ci(acc, rand),
            }
        per_seed.append(row)
        print(
            f"A seed {fs}: "
            + "  ".join(
                f"{nm} P@k {row[nm]['prec_at_k']:.3f} gain {row[nm]['gain_vs_random'][0]:+.4f}"
                for nm in sc
            )
            + f"  | oracle-random {row['oracle'] - row['random']:+.4f}",
            flush=True,
        )

    def agg(vals):
        v = np.array(vals, float)
        return [round(float(v.mean()), 4), round(float(v.std(ddof=1) / np.sqrt(len(v))), 4)]

    partA = {
        "flip_seeds": list(FLIP_SEEDS),
        "note": "[mean over seeds, standard error]",
        "acc_noisy_full": agg([r["noisy"] for r in per_seed]),
        "acc_remove_true_flips": agg([r["oracle"] for r in per_seed]),
        "acc_remove_random": agg([r["random"] for r in per_seed]),
    }
    for name in sc:
        partA[name] = {
            "auc": agg([r[name]["auc"] for r in per_seed]),
            "prec_at_k": agg([r[name]["prec_at_k"] for r in per_seed]),
            "acc_after_removal": agg([r[name]["acc"] for r in per_seed]),
            "gain_vs_random": agg([r[name]["gain_vs_random"][0] for r in per_seed]),
            "seeds_with_significant_gain": int(
                sum(r[name]["gain_vs_random"][1][0] > 0 for r in per_seed)
            ),
        }
        print(f"A {name:15s} {partA[name]}", flush=True)
    print("A refs", {k_: v for k_, v in partA.items() if k_.startswith("acc")}, flush=True)
    report["injected_10pct"] = partA
    if CONFIRM:
        (data_root() / "p3_adult_confirm.json").write_text(json.dumps(report, indent=1))
        sys.exit(0)

    # ---- Part B: natural noise
    m_clean, sc = scores_for(D.y_train)
    base = correct(m_clean)
    partB = {"acc_full": round(base.mean(), 4)}
    for frac in (0.01, 0.02, 0.05):
        kk = int(frac * n)
        rand = np.mean(
            [remove_and_retrain(D.y_train, rng.choice(n, kk, replace=False)) for _ in range(20)], 0
        )
        row = {"acc_remove_random": round(rand.mean(), 4)}
        for name, s in sc.items():
            acc = remove_and_retrain(D.y_train, np.argsort(-s)[:kk])
            row[name] = {"acc": round(acc.mean(), 4), "gain_vs_random": paired_ci(acc, rand)}
        partB[f"remove_{int(frac * 100)}pct"] = row
        print(f"B {frac:.0%}", json.dumps(row), flush=True)
    report["natural"] = partB
    (data_root() / "p3_adult.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
