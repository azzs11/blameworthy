"""Check `blameworthy flag` end to end on Adult with injected flips, and show
why validation harm needs clean validation labels.

5000 random Adult rows, 10% of labels flipped; 2000 other rows (clean) as the
--val file. Runs the CLI both ways and reports precision/recall of the flagged
8%. Then, without a clean set, compares the candidate scores cross-fitted on
the noisy data itself.

Usage: uv run python scripts/p4_cli_check.py
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.datasets import fetch_openml

from blameworthy import lr_exact
from blameworthy.benchmark import data_root
from blameworthy.cli import main as cli_main
from blameworthy.detect import encode_table
from blameworthy.tabular import fit_converged


def main():
    root = data_root()
    full = fetch_openml("adult", version=2, as_frame=True, data_home=str(root / "openml")).frame
    full["class"] = full["class"].astype(str)
    df = full.sample(5000, random_state=1).reset_index(drop=True)
    val = full.drop(index=full.sample(5000, random_state=1).index).sample(2000, random_state=2)
    flips = np.random.default_rng(5).choice(5000, 500, replace=False)
    df.loc[flips, "class"] = np.where(df.loc[flips, "class"] == ">50K", "<=50K", ">50K")
    is_flip = np.zeros(5000, bool)
    is_flip[flips] = True

    report = {"n": 5000, "n_flipped": 500}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        df.to_csv(tmp / "d.csv", index=False)
        val.to_csv(tmp / "v.csv", index=False)
        for name, extra in (("default", []), ("with_val", ["--val", str(tmp / "v.csv")])):
            cli_main(
                ["flag", str(tmp / "d.csv"), "--label", "class", "--out", str(tmp / "f.csv")]
                + extra
            )
            f = pd.read_csv(tmp / "f.csv")
            flagged = f[f.flagged].row.to_numpy()
            report[name] = {
                "flagged": int(len(flagged)),
                "precision": round(float(is_flip[flagged].mean()), 3),
                "recall": round(float(is_flip[flagged].sum() / 500), 3),
                "prec_at_500": round(float(is_flip[f.row.to_numpy()[:500]].mean()), 3),
            }
            print(name, report[name], flush=True)

    # candidate scores with no clean set: validation folds carry the same noise
    x, y, _, _ = encode_table(df, "class")
    n, l2 = len(y), 1e-3
    fold = np.random.default_rng(0).permutation(n) % 5
    acc = {
        k: [np.zeros(n), np.zeros(n)] for k in ("self_influence", "val_harm_noisy", "si+val_noisy")
    }
    oof = np.zeros(n)
    for k_ in range(5):
        tr, va = np.flatnonzero(fold != k_), np.flatnonzero(fold == k_)
        m = fit_converged(x[tr], y[tr], l2=l2)
        si = lr_exact.self_influence(m, x[tr], y[tr], damping=l2).double().numpy()
        harm = (
            -lr_exact.influence(m, x[tr], y[tr], x[va], y[va], damping=l2).double().numpy().sum(1)
        )
        with torch.no_grad():
            oof[va] = torch.nn.functional.cross_entropy(m(x[va]), y[va], reduction="none").numpy()
        combo = (rankdata(si) + rankdata(harm)) / 2
        for key, v in (("self_influence", si), ("val_harm_noisy", harm), ("si+val_noisy", combo)):
            acc[key][0][tr] += rankdata(v) / len(tr)
            acc[key][1][tr] += 1
    scores = {k: t / c for k, (t, c) in acc.items()} | {"oof_loss": oof}
    report["noisy_validation_prec_at_500"] = {
        k: round(float(is_flip[np.argsort(-v)[:500]].mean()), 3) for k, v in scores.items()
    }
    print(report["noisy_validation_prec_at_500"])
    (root / "p4_cli_check.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
