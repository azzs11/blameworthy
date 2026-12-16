"""P1: stratified faithfulness map (mnist_lr) -- where do methods diverge from truth?

Per test point j: faithfulness = Spearman(method scores, exact LOO truth) over
the 5000 training examples. Covariates of j: margin of the truth-protocol full
model (true-class logit minus best other), whether it is misclassified, its
class, and the reliability of its own truth (mean pairwise Spearman between
the 10 regenerated LOO runs on the 500-example subset).

Report faithfulness by margin quintile, and an OLS of faithfulness on margin
quintile with class fixed effects, with and without the truth-reliability
control, so "method fails on hard examples" is separated from "truth is noisy
on hard examples" and from class mix. CIs: bootstrap over test points.
"""

import itertools
import json

import numpy as np
import torch

from blameworthy import grade
from blameworthy.benchmark import data_root, load_ground_truth, load_mnist
from blameworthy.train import train
from blameworthy.truth import effects

torch.set_num_threads(4)
root = data_root()
d = load_mnist()
gt = load_ground_truth("mnist_lr")
base0 = torch.load(root / "loo" / "mnist_lr_seed0.pt")
truth = (gt.loo_targets - base0["base"]).numpy()

METHODS = {
    "if_exact-1": "mnist_lr_if_exact-1_regularization=0.0178.pt",
    "trak-10": "mnist_lr_trak-10_regularization=0.003.pt",
    "trak-50": "mnist_lr_trak-50_regularization=0.003.pt",
}

# covariates
m = train("mnist_lr", d.x_train, d.y_train, seed=0)
with torch.no_grad():
    logits = m(d.x_test)
true = logits.gather(1, d.y_test[:, None]).squeeze(1)
other = logits.clone()
other[torch.arange(len(d.y_test)), d.y_test] = -torch.inf
margin = (true - other.max(1).values).numpy()
wrong = (margin < 0).astype(float)
cls = d.y_test.numpy()

runs = [effects(torch.load(p)).numpy() for p in sorted((root / "loo").glob("mnist_lr_seed*.pt"))]
rel = np.nanmean([grade.spearman(a, b) for a, b in itertools.combinations(runs, 2)], axis=0)

q = np.searchsorted(np.quantile(margin, [0.2, 0.4, 0.6, 0.8]), margin)  # quintile 0..4


def design(with_rel):
    cols = [np.ones_like(margin)]
    cols += [(q == k).astype(float) for k in range(1, 5)]  # vs lowest-margin quintile
    cols += [(cls == c).astype(float) for c in range(1, 10)]  # class fixed effects
    if with_rel:
        cols.append(rel)
    return np.stack(cols, 1)


def ols(y, x):
    ok = ~np.isnan(y)
    return np.linalg.lstsq(x[ok], y[ok], rcond=None)[0]


def boot_coef(y, x, idx, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    n_pts = len(y)
    bs = [ols(y[s], x[s])[idx] for s in (rng.integers(0, n_pts, n_pts) for _ in range(n))]
    return np.percentile(np.array(bs), [2.5, 97.5], axis=0).round(4).tolist()


report = {
    "margin_quintile_edges": np.quantile(margin, [0.2, 0.4, 0.6, 0.8]).round(3).tolist(),
    "n_misclassified": int(wrong.sum()),
    "truth_reliability_by_quintile": [round(float(np.nanmean(rel[q == k])), 3) for k in range(5)],
    "methods": {},
}
print("truth reliability by margin quintile (low->high):", report["truth_reliability_by_quintile"])
for name, f in METHODS.items():
    s = torch.load(root / "scores" / f)["scores"].numpy()
    faith = grade.spearman(s, truth)
    top = grade.topk_overlap(s, truth)
    out = {
        "spearman_by_quintile": [grade.bootstrap_ci(faith[q == k]) for k in range(5)],
        "top10_by_quintile": [round(float(top[q == k].mean()), 3) for k in range(5)],
        "spearman_misclassified": grade.bootstrap_ci(faith[wrong == 1]),
        "spearman_correct": grade.bootstrap_ci(faith[wrong == 0]),
    }
    for with_rel in (False, True):
        x = design(with_rel)
        b = ols(faith, x)
        key = "ols_with_truth_reliability" if with_rel else "ols_class_fe_only"
        out[key] = {
            "quintile_effects_vs_lowest": b[1:5].round(4).tolist(),
            "quintile_effects_ci": boot_coef(faith, x, slice(1, 5)),
        }
        if with_rel:
            out[key]["truth_reliability_coef"] = round(float(b[-1]), 4)
    report["methods"][name] = out
    print(
        f"{name:10s} S by quintile {[v[0] for v in out['spearman_by_quintile']]}  "
        f"wrong {out['spearman_misclassified'][0]} right {out['spearman_correct'][0]}\n"
        f"           OLS(class FE) {out['ols_class_fe_only']['quintile_effects_vs_lowest']}\n"
        f"           +truth-rel {out['ols_with_truth_reliability']['quintile_effects_vs_lowest']}"
        f"  rel coef {out['ols_with_truth_reliability']['truth_reliability_coef']}",
        flush=True,
    )
(root / "p1_strata_mnist_lr.json").write_text(json.dumps(report, indent=1))
