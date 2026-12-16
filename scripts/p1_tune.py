"""P1: tune each method's main knob fairly, by LDS and by exact LOO.

Knob per method: IF damping (closed form, cheap), TRAK regularisation (on
TRAK-10; chosen value is then reused for TRAK-1/50), TracIn grad normalisation.
Selection uses the tuning half of test points; reported numbers are on the
held-out half. Scores are cached in data/scores/.
"""

import json
import sys
import time

import numpy as np
import torch

from blameworthy import grade
from blameworthy.benchmark import data_root, load_ground_truth, load_mnist
from blameworthy.methods import attribute

torch.set_num_threads(4)
SETTING = "mnist_lr"
d = load_mnist()
gt = load_ground_truth(SETTING)
base0 = torch.load(data_root() / "loo" / "mnist_lr_seed0.pt")
truth = (gt.loo_targets - base0["base"]).numpy()
tune, held = grade.tune_held_split()
cache = data_root() / "scores"
cache.mkdir(exist_ok=True)

SPACE = {
    "if_exact": ("regularization", 1, [0.0178, 0.0316, 0.0562]),
    "tracin": ("normalized", 1, [False, True]),
    "trak": ("regularization", 10, [0.0, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1.0, 1e2, 1e4]),
}
only = sys.argv[1:] or list(SPACE)


def scores(method, k, val):
    path = cache / f"{SETTING}_{method}-{k}_{SPACE[method][0]}={val}.pt"
    if path.exists():
        return torch.load(path)
    kw = {"normalized": val} if method == "tracin" else {"regularization": val}
    t0 = time.perf_counter()
    s = attribute(
        method, SETTING, gt.full_models[:k], d.x_train, d.y_train, d.x_test, d.y_test, **kw
    )
    out = {"scores": s, "seconds": time.perf_counter() - t0}
    torch.save(out, path)
    return out


report = {}
for method in only:
    knob, k, vals = SPACE[method]
    per = {}
    for v in vals:
        st = scores(method, k, v)
        per[v] = grade.grade(st["scores"].numpy(), truth, gt.lds_targets, gt.lds_subsets)
        print(
            f"{method}-{k} {knob}={v}: tune LDS {np.nanmean(per[v]['lds'][tune]):+.3f} "
            f"LOO-S {np.nanmean(per[v]['loo_spearman'][tune]):+.3f} ({st['seconds']:.0f}s)",
            flush=True,
        )
    report[method] = {}
    for crit in ("lds", "loo_spearman"):
        best = max(vals, key=lambda v, c=crit: np.nanmean(per[v][c][tune]))
        report[method][f"chosen_by_{crit}"] = {
            knob: best,
            "held_out": {m: grade.bootstrap_ci(per[best][m][held]) for m in grade.METRICS},
        }
        print(f"  chosen by {crit}: {knob}={best}", flush=True)
out = data_root() / "p1_tune.json"
prev = json.loads(out.read_text()) if out.exists() else {}
out.write_text(json.dumps(prev | report, indent=1, default=str))
