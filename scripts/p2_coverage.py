"""P2: coverage-validated attribution intervals (mnist_lr).

Target: a fresh single-run exact LOO effect (a new training run, new seed /
data order) for each (train example i, test point t), on the 500-example
subset where 10 regenerated truth runs exist.

Point estimate: exact IF averaged over K independently trained checkpoints
(dattri's full-data models), mapped to the truth scale by a least-squares slope
fitted on calibration data. Spread: the across-checkpoint sd of IF.

Intervals compared, nominal level 1 - alpha:
  naive      slope*mean ± z * slope*sd       (ensemble spread only)
  conformal  slope*mean ± q * (slope*sd + eps), q = conformal quantile of the
             normalised residual |truth - slope*mean| / (slope*sd + eps)
             computed on calibration test points vs calibration truth runs.
Evaluation uses held-out test points AND held-out truth runs, so coverage is
for a genuinely new run on genuinely new test points.

Usage: uv run python scripts/p2_coverage.py [K]
"""

import json
import re
import sys

import numpy as np
import torch
from scipy.stats import norm

from blameworthy import grade, lr_exact
from blameworthy.benchmark import data_root, load_ground_truth, load_mnist
from blameworthy.train import make_model
from blameworthy.truth import effects


def main():
    torch.set_num_threads(4)
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    DAMPING = 0.0178
    ALPHAS = (0.2, 0.1, 0.05)
    root = data_root()
    d = load_mnist()
    gt = load_ground_truth("mnist_lr")

    paths = sorted(
        (root / "loo").glob("mnist_lr_seed*.pt"),
        key=lambda p: tuple(
            int(v or -1) for v in re.findall(r"seed(\d+)(?:_order(\d+))?", p.stem)[0]
        ),
    )
    runs = [torch.load(p) for p in paths]
    sub = runs[0]["train_idx"].numpy()
    E = np.stack([effects(r).numpy() for r in runs])  # (R, 500 train, 500 test)
    R = len(E)
    calib_runs, eval_runs = np.arange(R // 2), np.arange(R // 2, R)
    tune, held = grade.tune_held_split()

    cache = root / "scores" / f"mnist_lr_if_exact_K{K}_sub.pt"
    if cache.exists():
        S = torch.load(cache).numpy()
    else:
        S = []
        for k in range(K):
            m = make_model("mnist_lr")
            m.load_state_dict(torch.load(gt.full_models[k], map_location="cpu"))
            m.eval()
            s = lr_exact.influence(m, d.x_train, d.y_train, d.x_test, d.y_test, damping=DAMPING)
            S.append(s.numpy()[sub])
            print(f"checkpoint {k} done", flush=True)
        S = np.stack(S)
        torch.save(torch.tensor(S), cache)
    mu, sd = S.mean(0), S.std(0, ddof=1)

    # slope: truth ≈ a * mu, fitted on calibration test points & calibration runs
    y_cal = E[calib_runs][:, :, tune]
    x_cal = np.broadcast_to(mu[:, tune], y_cal.shape)
    a = float((x_cal * y_cal).sum() / (x_cal * x_cal).sum())
    eps = float(np.median(a * sd[:, tune])) * 0.1 + 1e-12

    def coverage(lo, hi, cols, run_ids):
        y = E[run_ids][:, :, cols]
        return float(((y >= lo[:, cols]) & (y <= hi[:, cols])).mean())

    report = {"K": K, "slope": a, "n_truth_runs": R, "levels": {}}
    resid = np.abs(y_cal - a * mu[:, tune]) / (a * sd[:, tune] + eps)
    for alpha in ALPHAS:
        z = norm.ppf(1 - alpha / 2)
        n_cal = resid.size
        q = np.quantile(
            resid, min(1.0, np.ceil((n_cal + 1) * (1 - alpha)) / n_cal), method="higher"
        )
        naive = (a * mu - z * a * sd, a * mu + z * a * sd)
        conf = (a * mu - q * (a * sd + eps), a * mu + q * (a * sd + eps))
        width_ref = float(np.std(E[eval_runs][:, :, held]))
        row = {
            "nominal": 1 - alpha,
            "naive_coverage_heldout": round(coverage(*naive, held, eval_runs), 4),
            "conformal_coverage_heldout": round(coverage(*conf, held, eval_runs), 4),
            "conformal_coverage_calib": round(coverage(*conf, tune, calib_runs), 4),
            "conformal_q": round(float(q), 3),
            "naive_mean_halfwidth_over_truth_sd": round(
                float(np.mean(z * a * sd[:, held])) / width_ref, 4
            ),
            "conformal_mean_halfwidth_over_truth_sd": round(
                float(np.mean(q * (a * sd[:, held] + eps))) / width_ref, 4
            ),
        }
        report["levels"][f"{1 - alpha:.2f}"] = row
        print(row, flush=True)

    # does the interval carry information? coverage-matched constant-width interval as the baseline
    alpha = 0.1
    c_res = np.abs(y_cal - a * mu[:, tune])
    qc = np.quantile(c_res, 1 - alpha, method="higher")
    const = (a * mu - qc, a * mu + qc)
    report["constant_width_baseline_90"] = {
        "coverage_heldout": round(coverage(*const, held, eval_runs), 4),
        "mean_halfwidth_over_truth_sd": round(
            float(qc) / float(np.std(E[eval_runs][:, :, held])), 4
        ),
    }
    print("constant-width 90%:", report["constant_width_baseline_90"])
    (root / "p2_coverage.json").write_text(json.dumps(report, indent=1))

    # ---- choose the interval's local scale on calibration data, validate on held-out
    # scale families: c + beta*(a*sd) or c + beta*|a*mu|, c = median of the base term (a floor).
    # Calibration runs/test points are split again: half to pick the family, half to conformalise,
    # so the held-out coverage claim is not contaminated by the selection.
    def scale(kind, beta):
        base = a * sd if kind == "sd" else np.abs(a * mu)
        floor = np.median(base[:, tune])
        return floor + beta * base if kind != "const" else np.ones_like(mu)

    sel_runs, conf_runs = calib_runs[: len(calib_runs) // 2], calib_runs[len(calib_runs) // 2 :]
    alpha = 0.1
    cands = [("const", 0.0)] + [(k, b) for k in ("sd", "mu") for b in (0.25, 0.5, 1.0, 2.0, 4.0)]

    def conformal_q(sc, run_ids, cols):
        r = np.abs(E[run_ids][:, :, cols] - a * mu[:, cols]) / sc[:, cols]
        n_ = r.size
        return np.quantile(r, min(1.0, np.ceil((n_ + 1) * (1 - alpha)) / n_), method="higher")

    widths = {}
    for kind, beta in cands:
        sc = scale(kind, beta)
        q_sel = conformal_q(sc, sel_runs, tune)
        widths[(kind, beta)] = float(np.mean(q_sel * sc[:, tune]))
    best = min(widths, key=widths.get)
    sc = scale(*best)
    q_b = conformal_q(sc, conf_runs, tune)
    lo, hi = a * mu - q_b * sc, a * mu + q_b * sc
    truth_sd = float(np.std(E[eval_runs][:, :, held]))
    report["selected_scale_90"] = {
        "family": best[0],
        "beta": best[1],
        "coverage_heldout": round(coverage(lo, hi, held, eval_runs), 4),
        "mean_halfwidth_over_truth_sd": round(float(np.mean(q_b * sc[:, held])) / truth_sd, 4),
        "candidate_widths_on_selection_split": {
            f"{k}:{b}": round(w, 6) for (k, b), w in widths.items()
        },
    }
    print("selected scale 90%:", report["selected_scale_90"])
    (root / "p2_coverage.json").write_text(json.dumps(report, indent=1))

    # diagnostic (not deployable): oracle scale = each pair's run-to-run truth sd,
    # estimated from the calibration runs. If even this barely narrows intervals,
    # truth noise isn't localised.
    oracle = E[calib_runs].std(0, ddof=1) + 1e-12
    oracle = oracle + np.median(oracle[:, tune])
    q_o = conformal_q(oracle, conf_runs, tune)
    lo, hi = a * mu - q_o * oracle, a * mu + q_o * oracle
    report["oracle_scale_diagnostic_90"] = {
        "coverage_heldout": round(coverage(lo, hi, held, eval_runs), 4),
        "mean_halfwidth_over_truth_sd": round(float(np.mean(q_o * oracle[:, held])) / truth_sd, 4),
    }
    print("oracle-scale 90%:", report["oracle_scale_diagnostic_90"])
    (root / "p2_coverage.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
