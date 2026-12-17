"""Coverage-validated intervals for group effects, where truth is reliable.

Single-example intervals (p2_coverage.py) cover, but only at constant width:
nothing on the attribution side predicts where single-example truth is noisy.
Group truth is reliable (P2), so here the target is the test loss of a model
retrained on one of dattri's 50 half-data subsets.

Per test point j: predict loss_j(subset) linearly from the attribution scores
summed over the subset. Three disjoint sets of subsets, all with shuffled
retrains (run 0 is dattri's unshuffled order, which changes LR truth a lot, so
it is not exchangeable with the others and is not used): fit the line on A
(truth run 1), calibrate split-conformal on B (run 2), check coverage on C
(runs 1 and 2). Residuals are normalised by each test point's spread of truth
across A and pooled over tuning test points; coverage is on held-out ones.
Baseline: the same procedure with no attribution (predict A's mean). Width is
reported in units of the truth's spread across subsets; attribution earns its
keep if its intervals are narrower than the baseline's at the same verified
coverage.

Usage: uv run python scripts/p2_group_coverage.py
"""

import json

import numpy as np
import torch

from blameworthy import grade
from blameworthy.benchmark import data_root, load_ground_truth


def main():
    root = data_root()
    METHODS = {
        "mnist_lr": ("if_exact-1", "mnist_lr_if_exact-1_regularization=0.0178.pt"),
        "mnist_mlp": ("tracin-1", "mnist_mlp_tracin-1_normalized=True.pt"),
    }
    LEVELS = (0.8, 0.9, 0.95)
    tune, held = grade.tune_held_split()
    perm = np.random.default_rng(20261216).permutation(50)
    fit_s, cal, ev = perm[:17], perm[17:33], perm[33:]
    report = {}
    for setting, (name, f) in METHODS.items():
        gt = load_ground_truth(setting)
        runs = torch.load(root / "lds_runs" / f"{setting}.pt")
        sc = torch.load(root / "scores" / f)["scores"].numpy()
        subs = gt.lds_subsets.numpy()
        x = np.stack([sc[s].sum(0) for s in subs])  # (50 subsets, 500 test)
        y_fit = runs[1].numpy()[fit_s]
        y_cal = runs[2].numpy()[cal]
        sd = y_fit.std(0) + 1e-12

        # predicted loss for all 50 subsets, fitted on A only
        xc, xm, ym = x[fit_s], x[fit_s].mean(0), y_fit.mean(0)
        b = ((xc - xm) * (y_fit - ym)).sum(0) / (((xc - xm) ** 2).sum(0) + 1e-12)
        preds = {True: (ym - b * xm) + b * x, False: np.broadcast_to(ym, x.shape)}

        out = {"method": name}
        for use_attr in (True, False):
            pred = preds[use_attr]
            # conformal scores: |resid| / sd on B x tuning test points
            r_cal = (np.abs(y_cal - pred[cal]) / sd)[:, tune].ravel()
            key = name if use_attr else "no_attribution"
            out[key] = {}
            for lv in LEVELS:
                k = int(np.ceil((len(r_cal) + 1) * lv))
                q = np.sort(r_cal)[min(k, len(r_cal)) - 1]
                covs = []
                for run in (1, 2):
                    y_ev = runs[run].numpy()[ev][:, held]
                    p_ev = pred[ev][:, held]
                    covs.append(float((np.abs(y_ev - p_ev) <= q * sd[held]).mean()))
                out[key][f"{lv:.2f}"] = {
                    "coverage_fresh_runs": round(float(np.mean(covs)), 4),
                    "halfwidth_over_truth_spread": round(float(q), 3),
                }
        w_a = out[name]["0.90"]["halfwidth_over_truth_spread"]
        w_0 = out["no_attribution"]["0.90"]["halfwidth_over_truth_spread"]
        out["width_reduction_at_90"] = round(1 - w_a / w_0, 3)
        report[setting] = out
        print(setting, json.dumps(out), flush=True)
    (root / "p2_group_coverage.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
