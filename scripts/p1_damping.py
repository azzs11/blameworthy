"""P1: does the IF damping that's best on LDS match the one that's best on exact LOO?

Change #1/#8. The 500 test points are split in half (fixed seed): lambda is
selected on the tuning half under each criterion (LDS, exact-LOO Pearson,
exact-LOO Spearman, exact top-10), then every choice is evaluated on the
held-out half against exact LOO, with bootstrap CIs over held-out test points.
"""

import json

import numpy as np
import torch
from dattri.metric import lds
from scipy.stats import pearsonr, spearmanr

from blameworthy import lr_exact
from blameworthy.benchmark import data_root, load_ground_truth, load_mnist
from blameworthy.train import make_model


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    d = load_mnist()
    gt = load_ground_truth("mnist_lr")
    base0 = torch.load(data_root() / "loo" / "mnist_lr_seed0.pt")
    truth = (gt.loo_targets - base0["base"]).numpy()

    perm = np.random.default_rng(20261216).permutation(500)
    tune, held = np.sort(perm[:250]), np.sort(perm[250:])

    model = make_model("mnist_lr")
    model.load_state_dict(torch.load(gt.full_models[0], map_location="cpu"))
    model.eval()

    METRICS = ("lds", "loo_pearson", "loo_spearman", "top10")
    GRID = [float(f"{v:.3g}") for v in np.logspace(-4, 1, 21)]

    def per_test(s):
        p = np.array([pearsonr(s[:, j], truth[:, j])[0] for j in range(500)])
        r = np.array([spearmanr(s[:, j], truth[:, j])[0] for j in range(500)])
        top = np.array(
            [
                len(set(np.argsort(-s[:, j])[:10]) & set(np.argsort(-truth[:, j])[:10])) / 10
                for j in range(500)
            ]
        )
        lv = lds(torch.tensor(s), (gt.lds_targets, gt.lds_subsets))[0].numpy()
        return {"lds": lv, "loo_pearson": p, "loo_spearman": r, "top10": top}

    def ci(x):
        x = x[~np.isnan(x)]
        b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        return [
            round(float(x.mean()), 4),
            [round(float(q), 4) for q in np.percentile(b, [2.5, 97.5])],
        ]

    per = {}
    for lam in GRID:
        s = lr_exact.influence(model, d.x_train, d.y_train, d.x_test, d.y_test, damping=lam).numpy()
        per[lam] = per_test(s)
        m = {k: float(np.nanmean(v[tune])) for k, v in per[lam].items()}
        print(
            f"lam={lam:<8g} tune: " + "  ".join(f"{k} {v:+.3f}" for k, v in m.items()), flush=True
        )

    report = {"grid": GRID, "selected": {}}
    for crit in METRICS:
        lam = max(GRID, key=lambda g, c=crit: np.nanmean(per[g][c][tune]))
        report["selected"][crit] = {
            "lambda": lam,
            "held_out": {
                k: ci(per[lam][k][held]) for k in ("lds", "loo_pearson", "loo_spearman", "top10")
            },
        }
        print(
            f"selected by {crit:13s}: lambda={lam:<8g} held-out",
            report["selected"][crit]["held_out"],
        )

    # paired difference on held-out: lambda chosen by exact Spearman vs by LDS
    a, b = report["selected"]["loo_spearman"]["lambda"], report["selected"]["lds"]["lambda"]
    for k in ("loo_spearman", "loo_pearson", "top10"):
        diff = per[a][k][held] - per[b][k][held]
        report[f"paired_{k}_exact_minus_lds_choice"] = ci(diff)
        print(f"paired held-out {k}: exact-choice minus LDS-choice = {ci(diff)}")
    (data_root() / "p1_damping.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
