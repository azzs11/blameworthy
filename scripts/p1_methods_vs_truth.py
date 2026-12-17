"""P1: grade attribution methods against exact LOO truth, and against LDS.

For each method: per-test-point Pearson / Spearman / top-10 overlap against
  (a) dattri's released single-order LOO truth (all 5000 train examples),
  (b) order-averaged LOO truth on the 500-example subset from P0,
plus dattri's LDS. Answers: does LDS rank the methods the way exact truth does?

Usage: uv run python scripts/p1_methods_vs_truth.py
"""

import json
import time

import numpy as np
import torch
from dattri.metric import lds
from scipy.stats import pearsonr, spearmanr

from blameworthy.benchmark import data_root, load_ground_truth, load_mnist
from blameworthy.methods import attribute
from blameworthy.truth import effects


def main():
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    SETTING = "mnist_lr"
    d = load_mnist()
    gt = load_ground_truth(SETTING)
    out_dir = data_root() / "scores"
    out_dir.mkdir(exist_ok=True)

    CONFIGS = [
        ("if_exact", 1),
        ("tracin", 1),
        ("tracin", 10),
        ("trak", 1),
        ("trak", 10),
        ("trak", 50),
    ]

    def scores_for(method, k):
        path = out_dir / f"{SETTING}_{method}-{k}.pt"
        if path.exists():
            return torch.load(path)
        t0 = time.perf_counter()
        s = attribute(method, SETTING, gt.full_models[:k], d.x_train, d.y_train, d.x_test, d.y_test)
        sec = time.perf_counter() - t0
        torch.save({"scores": s, "seconds": sec}, path)
        return {"scores": s, "seconds": sec}

    def agreement(s, truth):
        s, truth = np.asarray(s), np.asarray(truth)
        p = np.array([pearsonr(s[:, j], truth[:, j])[0] for j in range(s.shape[1])])
        r = np.array([spearmanr(s[:, j], truth[:, j])[0] for j in range(s.shape[1])])
        top = np.array(
            [
                len(set(np.argsort(-s[:, j])[:10]) & set(np.argsort(-truth[:, j])[:10])) / 10
                for j in range(s.shape[1])
            ]
        )
        return {"pearson": p, "spearman": r, "top10": top}

    def ci(x):
        x = x[~np.isnan(x)]
        b = [rng.choice(x, len(x)).mean() for _ in range(1000)]
        return [
            round(float(x.mean()), 4),
            [round(float(q), 4) for q in np.percentile(b, [2.5, 97.5])],
        ]

    # truths
    base0 = torch.load(data_root() / "loo" / "mnist_lr_seed0.pt")
    sub = base0["train_idx"]
    single_full = (gt.loo_targets - base0["base"]).numpy()  # (5000, 500)
    runs = [
        effects(torch.load(p)).numpy() for p in sorted((data_root() / "loo").glob("mnist_lr_*.pt"))
    ]
    order_avg_sub = np.mean(runs, axis=0)  # (500, 500)
    single_sub = single_full[sub.numpy()]

    report = {"n_truth_runs_averaged": len(runs)}
    for method, k in CONFIGS:
        name = f"{method}-{k}"
        st = scores_for(method, k)
        s = st["scores"].numpy()
        a_full = agreement(s, single_full)
        a_sub_single = agreement(s[sub.numpy()], single_sub)
        a_sub_avg = agreement(s[sub.numpy()], order_avg_sub)
        lds_v = lds(torch.tensor(s), (gt.lds_targets, gt.lds_subsets))[0].numpy()
        report[name] = {
            "seconds": round(st["seconds"], 1),
            "lds": ci(lds_v),
            "vs_single_order_truth_5000": {k_: ci(v) for k_, v in a_full.items()},
            "vs_single_order_truth_500": {k_: ci(v) for k_, v in a_sub_single.items()},
            "vs_order_avg_truth_500": {k_: ci(v) for k_, v in a_sub_avg.items()},
        }
        print(
            f"{name:12s} {st['seconds']:6.1f}s  LDS {report[name]['lds'][0]:+.3f}  "
            f"LOO-P {report[name]['vs_single_order_truth_5000']['pearson'][0]:+.3f}  "
            f"LOO-S {report[name]['vs_single_order_truth_5000']['spearman'][0]:+.3f}  "
            f"avg-S {report[name]['vs_order_avg_truth_500']['spearman'][0]:+.3f}  "
            f"top10 {report[name]['vs_single_order_truth_5000']['top10'][0]:.3f}",
            flush=True,
        )

    # ceiling: a single-order truth run graded against the average of the others
    cei = []
    for i in range(len(runs)):
        rest = np.mean([r for j, r in enumerate(runs) if j != i], axis=0)
        cei.append(agreement(runs[i], rest))
    report["ceiling_single_truth_vs_avg_of_rest"] = {
        k: ci(np.mean([c[k] for c in cei], axis=0)) for k in ("pearson", "spearman", "top10")
    }
    print("ceiling", report["ceiling_single_truth_vs_avg_of_rest"])
    (data_root() / "p1_methods_vs_truth.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
