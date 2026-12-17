"""P3: an operating point for flag-for-review on Adult.

A score is only a tool once it comes with a threshold. The threshold is
expressed as the fraction q of the training set to flag (top-q by score), so it
transfers across datasets of the same size. q is chosen on calibration flip
seeds (maximise F1; and, separately, the largest q whose calibration precision
is >= a target), then precision / recall are reported on held-out flip seeds.

Usage: uv run python scripts/p3_operating_point.py
"""

import json

import numpy as np
import torch
from scipy.stats import rankdata

from blameworthy import lr_exact
from blameworthy.benchmark import data_root
from blameworthy.tabular import fit_converged, load_adult


def main():
    torch.set_num_threads(4)
    L2 = 1e-3
    CALIB, EVAL = (7, 11), (13, 17, 19)
    PRECISION_TARGET = 0.7
    D = load_adult()
    x_val, y_val = D.x_test[:2000], D.y_test[:2000]
    n = len(D.y_train)
    QS = np.round(np.arange(0.01, 0.201, 0.01), 3)

    def scores(fs):
        flip = np.random.default_rng(fs).choice(n, n // 10, replace=False)
        y = D.y_train.clone()
        y[flip] = 1 - y[flip]
        is_flip = np.zeros(n, bool)
        is_flip[flip] = True
        m = fit_converged(D.x_train, y, l2=L2)
        si = lr_exact.self_influence(m, D.x_train, y, damping=L2).double().numpy()
        vh = -lr_exact.influence(m, D.x_train, y, x_val, y_val, damping=L2).double().numpy().sum(1)
        with torch.no_grad():
            tl = torch.nn.functional.cross_entropy(m(D.x_train), y, reduction="none").numpy()
        return is_flip, {"si+val": (rankdata(si) + rankdata(vh)) / 2, "train_loss": tl}

    def pr(is_flip, s, q):
        k = int(q * n)
        top = np.argsort(-s)[:k]
        tp = is_flip[top].sum()
        p, r = tp / k, tp / is_flip.sum()
        return p, r, 2 * p * r / (p + r) if p + r else 0.0

    data = {fs: scores(fs) for fs in CALIB + EVAL}
    report = {"precision_target": PRECISION_TARGET, "calib_seeds": CALIB, "eval_seeds": EVAL}
    for name in ("si+val", "train_loss"):
        calib = {q: np.mean([pr(data[f][0], data[f][1][name], q) for f in CALIB], 0) for q in QS}
        q_f1 = max(QS, key=lambda q: calib[q][2])
        ok = [q for q in QS if calib[q][0] >= PRECISION_TARGET]
        q_p = max(ok) if ok else None
        out = {}
        for label, q in (("max_f1", q_f1), (f"precision>={PRECISION_TARGET}", q_p)):
            if q is None:
                out[label] = None
                continue
            ev = np.array([pr(data[f][0], data[f][1][name], q) for f in EVAL])
            out[label] = {
                "flag_fraction": float(q),
                "calib_precision_recall_f1": np.round(calib[q], 3).tolist(),
                "eval_precision": [
                    round(float(ev[:, 0].mean()), 3),
                    round(float(ev[:, 0].std()), 3),
                ],
                "eval_recall": [round(float(ev[:, 1].mean()), 3), round(float(ev[:, 1].std()), 3)],
                "eval_f1": round(float(ev[:, 2].mean()), 3),
            }
            print(f"{name:10s} {label:15s} {out[label]}", flush=True)
        report[name] = out
    (data_root() / "p3_operating_point.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
