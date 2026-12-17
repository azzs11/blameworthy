"""Grade attribution methods on ResNet-9 (CIFAR-2) against group truth that is
known to be usable: the strong-recipe half-data retrains of
scripts/p4_resnet9_lds.py (2 runs, averaged).

Full-gradient TRAK/IF on a 4.8M-parameter net is out of reach on a laptop, so
the methods work on the final layer, as the cheap variants used in practice do:

  last-layer IF      exact closed-form influence of the final linear layer on
                     penultimate features (damping tuned)
  last-layer grad    gradient dot product of the final layer (TracIn, one checkpoint)
  feature sim        cosine similarity of penultimate features, signed by label agreement
  random             noise, for the floor

each from one model and averaged over K = 5 independently trained models (the
TRAK-style ensemble). Damping is tuned by LDS on the tuning half of test points;
everything is reported on the held-out half. Also graded against dattri's
released targets (its own, less reliable, recipe).

Usage: uv run python scripts/p4_resnet9_methods.py   (~40 min on Apple GPU)
"""

import json
import time

import numpy as np
import torch

from blameworthy import grade, lr_exact
from blameworthy.benchmark import data_root
from blameworthy.cifar import device, load_cifar2, penultimate, train_resnet9
from blameworthy.tabular import SoftmaxRegression

K = 5
DAMPINGS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def main():
    root = data_root()
    dev = device()
    base = root / "dattri" / "cifar2_resnet9"
    subsets = torch.load(base / "lds/indices_lds.pt", map_location="cpu").long()
    released = torch.load(base / "lds/target_values_lds.pt", map_location="cpu")
    runs = torch.load(root / "lds_runs" / "cifar2_resnet9_strong.pt")
    ours = -(runs[0] + runs[1]) / 2  # negated mean test loss, dattri's convention
    rel = json.loads((root / "p2_lds_reliability.json").read_text())
    r1 = rel["cifar2_resnet9_strong"]["run_vs_run_spearman_across_subsets"][0]
    r2 = 2 * r1 / (1 + r1)  # Spearman-Brown: reliability of the 2-run mean

    x_tr, y_tr = load_cifar2(True, 5000)
    x_te, y_te = load_cifar2(False, 500)
    x_tr_d, y_tr_d, x_te_d = x_tr.to(dev), y_tr.to(dev), x_te.to(dev)

    mdir = root / "resnet9_full"
    mdir.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    per_model = []
    for k in range(K):
        path = mdir / f"strong_{k}.pt"
        if path.exists():
            st = torch.load(path)
        else:
            m = train_resnet9(x_tr_d, y_tr_d, seed=7000 + k, recipe="strong")
            st = {
                "f_tr": penultimate(m, x_tr_d),
                "f_te": penultimate(m, x_te_d),
                "w": m.linear.weight.detach().cpu().double(),
                "b": m.linear.bias.detach().cpu().double(),
            }
            with torch.no_grad():
                st["test_acc"] = float((m(x_te_d).argmax(1).cpu() == y_te).float().mean())
            torch.save(st, path)
        print(f"model {k}: test acc {st['test_acc']:.3f} ({time.perf_counter() - t0:.0f}s)")
        per_model.append(st)

    def head(st):
        lin = SoftmaxRegression(st["f_tr"].shape[1])
        with torch.no_grad():
            lin.linear.weight.copy_(st["w"])
            lin.linear.bias.copy_(st["b"])
        return lin

    def scores(st, method, damping=None):
        lin, f_tr, f_te = head(st), st["f_tr"], st["f_te"]
        if method == "lastlayer_if":
            return lr_exact.influence(lin, f_tr, y_tr, f_te, y_te, damping=damping).double().numpy()
        if method == "lastlayer_grad":
            g_tr, g_te = lr_exact.grads(lin, f_tr, y_tr), lr_exact.grads(lin, f_te, y_te)
            return (g_tr @ g_te.T).numpy()
        if method == "feature_sim":
            a = torch.nn.functional.normalize(f_tr, dim=1)
            b = torch.nn.functional.normalize(f_te, dim=1)
            same = (y_tr[:, None] == y_te[None, :]).double() * 2 - 1
            return ((a @ b.T) * same).numpy()
        raise ValueError(method)

    tune, held = grade.tune_held_split()

    def lds(s, targets, cols):
        return grade.lds_per_test(s[:, cols], targets[:, cols], subsets)

    report = {
        "k_models": K,
        "full_model_test_acc": round(float(np.mean([st["test_acc"] for st in per_model])), 4),
        "truth": "strong recipe, mean of 2 runs x 50 half-data subsets",
        "truth_reliability_2run": round(r2, 4),
        "lds_noise_ceiling": round(float(np.sqrt(r2)), 3),
        "methods": {},
    }
    # tune damping on the tuning half, single model
    tuning = {
        d: float(np.nanmean(lds(scores(per_model[0], "lastlayer_if", d), ours, tune)))
        for d in DAMPINGS
    }
    best = max(tuning, key=tuning.get)
    report["if_damping_tuning_lds"] = {str(d): round(v, 4) for d, v in tuning.items()}
    report["if_damping"] = best
    print("damping tuning", tuning)

    rng = np.random.default_rng(0)
    configs = [("lastlayer_if", best), ("lastlayer_grad", None), ("feature_sim", None)]
    for method, d in configs:
        singles = [scores(st, method, d) for st in per_model]
        for name, s in ((f"{method}-1", singles[0]), (f"{method}-{K}", np.mean(singles, 0))):
            report["methods"][name] = {
                "lds": grade.bootstrap_ci(lds(s, ours, held)),
                "lds_vs_dattri_release": grade.bootstrap_ci(lds(s, released, held)),
            }
            print(name, report["methods"][name], flush=True)
    noise = rng.standard_normal((5000, 500))
    report["methods"]["random"] = {
        "lds": grade.bootstrap_ci(lds(noise, ours, held)),
        "lds_vs_dattri_release": grade.bootstrap_ci(lds(noise, released, held)),
    }
    print(json.dumps(report, indent=1))
    (root / "p4_resnet9_methods.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
