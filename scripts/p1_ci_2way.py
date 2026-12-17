"""Re-derive the MNIST-LR table's LOO intervals with a two-way bootstrap
(training rows and test points), to see how much the one-way intervals
(test points only) understate uncertainty. Held-out test points only.

Usage: uv run python scripts/p1_ci_2way.py
"""

import json

import torch

from blameworthy import grade
from blameworthy.benchmark import data_root, load_ground_truth


def main():
    root = data_root()
    gt = load_ground_truth("mnist_lr")
    base0 = torch.load(root / "loo" / "mnist_lr_seed0.pt")
    truth = (gt.loo_targets - base0["base"]).numpy()
    _, held = grade.tune_held_split()
    tab = json.loads((root / "p1_table_mnist_lr.json").read_text())["methods"]
    report = {}
    for name, row in tab.items():
        knob = "normalized" if name.startswith("tracin") else "regularization"
        sc = torch.load(root / "scores" / f"mnist_lr_{name}_{knob}={row[knob]}.pt")[
            "scores"
        ].numpy()
        report[name] = {}
        for metric in ("spearman", "pearson"):
            two = grade.bootstrap_ci_2way(sc[:, held], truth[:, held], metric)
            one = row[f"loo_{metric}"]
            report[name][metric] = {"one_way": one, "two_way": two}
            print(name, metric, "one-way", one, "two-way", two, flush=True)
    (root / "p1_ci_2way.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
