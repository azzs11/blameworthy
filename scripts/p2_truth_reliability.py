"""P2: how reliable is exact LOO truth, and how many retrains would make it reliable?

Single-run reliability r = mean agreement (per test point, across the 500 swept
training examples) between two independent exact-LOO runs (init and/or data
order differ). Spearman-Brown then gives the reliability of a truth averaged
over k runs, R(k) = k r / (1 + (k-1) r), and the k needed for a target R.
The prediction is checked empirically with disjoint split-half averages.

Usage: uv run python scripts/p2_truth_reliability.py [SETTING ...]
"""

import itertools
import json
import re
import sys

import numpy as np
import torch

from blameworthy import grade
from blameworthy.benchmark import data_root
from blameworthy.truth import effects


def main():
    def spearman_brown(r, k):
        return k * r / (1 + (k - 1) * r)

    def k_needed(r, target):
        if r <= 0:
            return float("inf")
        return target * (1 - r) / (r * (1 - target))

    def load_runs(setting):
        runs = {}
        for p in sorted((data_root() / "loo").glob(f"{setting}_seed*.pt")):
            m = re.match(rf"{setting}_seed(\d+)(?:_order(\d+))?$", p.stem)
            st = torch.load(p)
            if not torch.isnan(st["loss"]).any():
                runs[(int(m[1]), m[2])] = effects(st).numpy()
        return runs

    def analyse(setting):
        runs = load_runs(setting)
        keys = list(runs)
        groups = {"seed_only": [], "order_only": [], "both": []}
        for a, b in itertools.combinations(keys, 2):
            ds, do = a[0] != b[0], a[1] != b[1]
            g = "both" if ds and do else "seed_only" if ds else "order_only"
            groups[g].append((a, b))

        out = {"n_runs": len(keys)}
        for g, pairs in groups.items():
            if not pairs:
                continue
            res = {}
            for metric, fn in (("pearson", grade.pearson), ("spearman", grade.spearman)):
                per_test = np.nanmean([fn(runs[a], runs[b]) for a, b in pairs], axis=0)
                res[metric] = grade.bootstrap_ci(per_test)
            res["n_pairs"] = len(pairs)
            out[g] = res

        # realistic reliability: runs differ in whatever varies between independent trainings.
        # use 'both' if available, else pool every pair.
        all_pairs = groups["both"] or [p for v in groups.values() for p in v]
        out["reliability_pairs_used"] = "both" if groups["both"] else "all"
        proj = {}
        for metric, fn in (("pearson", grade.pearson), ("spearman", grade.spearman)):
            r = float(np.nanmean([np.nanmean(fn(runs[a], runs[b])) for a, b in all_pairs]))
            proj[metric] = {
                "single_run_r": round(r, 4),
                "k_for_R0.8": round(k_needed(r, 0.8), 1),
                "k_for_R0.9": round(k_needed(r, 0.9), 1),
                "R_at_k": {k: round(spearman_brown(r, k), 3) for k in (1, 3, 5, 10, 50, 100)},
            }
            # empirical split-half check: mean of half the runs vs mean of the other half
            h = len(keys) // 2
            if h >= 2:
                emp = []
                for combo in itertools.combinations(range(len(keys)), h):
                    rest = [i for i in range(len(keys)) if i not in combo]
                    if len(rest) < h:
                        continue
                    a = np.mean([runs[keys[i]] for i in combo], axis=0)
                    b = np.mean([runs[keys[i]] for i in rest[:h]], axis=0)
                    emp.append(np.nanmean(fn(a, b)))
                proj[metric]["split_half_k"] = h
                proj[metric]["split_half_empirical"] = round(float(np.mean(emp)), 4)
                proj[metric]["split_half_predicted"] = round(spearman_brown(r, h), 4)
        out["projection"] = proj
        return out

    settings = sys.argv[1:] or ["mnist_lr", "mnist_mlp"]
    report = {s: analyse(s) for s in settings}
    print(json.dumps(report, indent=1))
    (data_root() / "p2_truth_reliability.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
