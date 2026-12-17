"""P0 report: agreement of exact LOO effects across init seeds and data orderings.

Each sweep is identified by (seed, order); order None = dattri's natural order.
Pairs are grouped by what differs. Per-test-point agreement is averaged over
the 500 test points; 95% CIs bootstrap over test points.
"""

import itertools
import json
import re
import sys

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from blameworthy.benchmark import data_root, load_ground_truth
from blameworthy.truth import effects


def main():
    rng = np.random.default_rng(0)
    SETTING = sys.argv[1] if len(sys.argv) > 1 else "mnist_lr"
    root = data_root() / "loo"
    runs = {}
    for p in sorted(root.glob(f"{SETTING}_seed*.pt")):
        m = re.match(rf"{SETTING}_seed(\d+)(?:_order(\d+))?$", p.stem)
        st = torch.load(p)
        if torch.isnan(st["loss"]).any():
            continue
        runs[(int(m[1]), None if m[2] is None else int(m[2]))] = effects(st).numpy()

    ref = torch.load(root / f"{SETTING}_seed0.pt")
    gt = load_ground_truth(SETTING)
    dattri = (gt.loo_targets[ref["train_idx"]] - ref["base"]).numpy()

    def per_test(a, b):
        p = np.array([pearsonr(a[:, j], b[:, j])[0] for j in range(a.shape[1])])
        s = np.array([spearmanr(a[:, j], b[:, j])[0] for j in range(a.shape[1])])
        top = []
        for j in range(a.shape[1]):
            ta = set(np.argsort(-np.abs(a[:, j]))[:10])
            tb = set(np.argsort(-np.abs(b[:, j]))[:10])
            top.append(len(ta & tb) / 10)
        return {"pearson": p, "spearman": s, "top10": np.array(top)}

    def summarise(list_of_per_test):
        out = {}
        for k in ("pearson", "spearman", "top10"):
            x = np.nanmean(np.stack([d[k] for d in list_of_per_test]), axis=0)  # avg over pairs
            boots = [np.nanmean(rng.choice(x, len(x))) for _ in range(2000)]
            out[k] = [
                round(float(np.nanmean(x)), 4),
                [round(float(q), 4) for q in np.percentile(boots, [2.5, 97.5])],
            ]
        out["n_pairs"] = len(list_of_per_test)
        return out

    groups = {"seed_differs": [], "order_differs": [], "both_differ": []}
    for a, b in itertools.combinations(runs, 2):
        ds, do = a[0] != b[0], a[1] != b[1]
        key = "both_differ" if ds and do else "seed_differs" if ds else "order_differs"
        groups[key].append(per_test(runs[a], runs[b]))

    rep = {
        "runs": sorted(f"seed{s}_order{o}" for s, o in runs),
        "ours_vs_dattri_release": summarise([per_test(runs[(0, None)], dattri)]),
    }
    rep |= {k: summarise(v) for k, v in groups.items() if v}
    print(json.dumps(rep, indent=1))
    (data_root() / f"p0_seed_noise_{SETTING}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
