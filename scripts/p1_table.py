"""P1 final table: tuned methods vs exact LOO and LDS, with noise ceilings and cost.

Hyperparameters come from scripts/p1_tune.py (tuning half). For LR they are
the ones chosen by exact-LOO Spearman; for the MLP, by LDS (its single-run LOO
truth is ~noise, see P2). TRAK's regularisation, tuned on TRAK-10, is reused
for the other ensemble sizes (MLP: tuned on TRAK-1, no TRAK-50).
All numbers are on the held-out half of test points.

Usage: uv run python scripts/p1_table.py SETTING
"""

import json
import sys
import time

import numpy as np
import torch

from blameworthy import grade
from blameworthy.benchmark import data_root, load_ground_truth, load_mnist
from blameworthy.methods import attribute


def main():
    torch.set_num_threads(4)
    SETTING = sys.argv[1]
    root = data_root()
    d = load_mnist()
    gt = load_ground_truth(SETTING)
    tune_file = root / ("p1_tune.json" if SETTING == "mnist_lr" else f"p1_tune_{SETTING}.json")
    tuned = json.loads(tune_file.read_text())
    crit = "chosen_by_loo_spearman" if SETTING == "mnist_lr" else "chosen_by_lds"
    _, held = grade.tune_held_split()

    base0 = torch.load(root / "loo" / f"{SETTING}_seed0.pt")
    if SETTING == "mnist_lr":
        rows = np.arange(5000)
        truth = (gt.loo_targets - base0["base"]).numpy()
    else:
        rows = base0["train_idx"].numpy()
        truth = (base0["loss"] - base0["base"]).numpy()

    configs = []
    if "if_exact" in tuned:
        configs.append(
            ("if_exact", 1, "regularization", float(tuned["if_exact"][crit]["regularization"]))
        )
    tracin_norm = str(tuned["tracin"][crit]["normalized"]) == "True"
    configs.append(("tracin", 1, "normalized", tracin_norm))
    trak_reg = float(tuned["trak"][crit]["regularization"])
    trak_sizes = (1, 10, 50) if SETTING == "mnist_lr" else (1, 10)  # TRAK-50 on the MLP: hours
    configs += [("trak", k, "regularization", trak_reg) for k in trak_sizes]

    def scores(method, k, knob, val):
        path = root / "scores" / f"{SETTING}_{method}-{k}_{knob}={val}.pt"
        if path.exists():
            return torch.load(path)
        t0 = time.perf_counter()
        s = attribute(
            method,
            SETTING,
            gt.full_models[:k],
            d.x_train,
            d.y_train,
            d.x_test,
            d.y_test,
            **{knob: val},
        )
        out = {"scores": s, "seconds": time.perf_counter() - t0}
        torch.save(out, path)
        return out

    lds_rel = json.loads((root / "p2_lds_reliability.json").read_text())[SETTING]
    lds_r = lds_rel["run_vs_run_spearman_across_subsets"][0]
    report = {
        "setting": SETTING,
        "selection": crit,
        "lds_noise_ceiling": round(float(np.sqrt(lds_r)), 3),
        "methods": {},
    }
    for method, k, knob, val in configs:
        st = scores(method, k, knob, val)
        sc = st["scores"].numpy()
        g = grade.grade(sc[rows], truth)
        g["lds"] = grade.lds_per_test(sc, gt.lds_targets, gt.lds_subsets)
        name = f"{method}-{k}"
        report["methods"][name] = {
            knob: val,
            "cpu_seconds": round(st["seconds"], 1),
            **{m: grade.bootstrap_ci(g[m][held]) for m in grade.METRICS},
        }
        r = report["methods"][name]
        print(
            f"{name:10s} {knob}={val!s:<7} LDS {r['lds'][0]:+.3f}  "
            f"LOO-P {r['loo_pearson'][0]:+.3f}  "
            f"LOO-S {r['loo_spearman'][0]:+.3f}  top10 {r['top10'][0]:.3f}  {st['seconds']:.0f}s",
            flush=True,
        )
    print(
        "LDS noise ceiling (sqrt of run-vs-run LDS-target reliability):",
        report["lds_noise_ceiling"],
    )
    (root / f"p1_table_{SETTING}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
