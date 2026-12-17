"""P4 feasibility map: what exact truth costs on a laptop, LR -> MLP -> ResNet-9.

Times one full retrain per model on this machine (same thread count), then
combines it with the measured reliabilities (P2) into CPU-hours for:
  single-run LOO      5000 retrains (what dattri releases)
  reliable LOO        5000 x k retrains, k from Spearman-Brown for R = 0.8
  reliable LDS truth  50 half-data subsets x k retrains (half-data ~ half cost)
ResNet-9 (dattri's cifar2_resnet9: 5000 train, 10 epochs, SGD .01 m .9) is
timed on random tensors of CIFAR shape; its reliabilities are not measured,
so for it the table gives the cost of measuring them: two LOO sweeps, and
three LDS-target runs.

ResNet-9 is also timed on the Apple GPU (MPS) when available.

Usage: uv run python scripts/p4_feasibility.py
"""

import json
import time

import torch
from dattri.benchmark.datasets.cifar.cifar_resnet9 import create_resnet9_model

from blameworthy.benchmark import data_root, load_mnist
from blameworthy.train import make_model, train


def main():
    torch.set_num_threads(4)
    root = data_root()
    d = load_mnist()

    def time_mnist(setting):
        train(setting, d.x_train[:256], d.y_train[:256], seed=0, epochs=1)  # warm-up
        t0 = time.perf_counter()
        train(setting, d.x_train, d.y_train, seed=0)
        return time.perf_counter() - t0

    def time_resnet9(n=5000, epochs=10, bs=64, timed_epochs=1, device="cpu"):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(n, 3, 32, 32, generator=g)
        y = torch.randint(0, 2, (n,), generator=g)
        x, y = x.to(device), y.to(device)
        m = create_resnet9_model(num_classes=2).to(device)
        opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
        m.train()
        t0 = None
        for step, s in enumerate(range(0, n * timed_epochs, bs)):
            if step == 2:  # skip warm-up steps
                if device == "mps":
                    torch.mps.synchronize()
                t0, done = time.perf_counter(), s
            opt.zero_grad()
            xb, yb = x[s % n : s % n + bs], y[s % n : s % n + bs]
            torch.nn.functional.cross_entropy(m(xb), yb).backward()
            opt.step()
        if device == "mps":
            torch.mps.synchronize()
        per_example = (time.perf_counter() - t0) / (n * timed_epochs - done)
        return per_example * n * epochs, sum(p.numel() for p in m.parameters())

    def sb_k(r, target=0.8):
        return float("inf") if r <= 0 else target * (1 - r) / (r * (1 - target))

    rel = json.loads((root / "p2_truth_reliability.json").read_text())
    lds = json.loads((root / "p2_lds_reliability.json").read_text())
    H = 3600
    report = {}
    for setting in ("mnist_lr", "mnist_mlp"):
        t = time_mnist(setting)
        params = sum(p.numel() for p in make_model(setting).parameters())
        k_loo = max(1.0, rel[setting]["projection"]["spearman"]["k_for_R0.8"])
        k_loo_p = max(1.0, rel[setting]["projection"]["pearson"]["k_for_R0.8"])
        r_lds = lds[setting]["run_vs_run_spearman_across_subsets"][0]
        k_lds = max(1.0, sb_k(r_lds))
        report[setting] = {
            "params": params,
            "retrain_s": round(t, 2),
            "single_run_loo_h": round(5000 * t / H, 2),
            "k_loo_spearman_R.8": round(k_loo, 1),
            "k_loo_pearson_R.8": round(k_loo_p, 1),
            "reliable_loo_pearson_h": round(5000 * k_loo_p * t / H, 1),
            "reliable_loo_spearman_h": round(5000 * k_loo * t / H, 1),
            "k_lds_R.8": round(k_lds, 1),
            "reliable_lds_h": round(50 * k_lds * t / 2 / H, 2),
        }
        print(setting, report[setting], flush=True)

    t, params = time_resnet9()
    report["cifar2_resnet9"] = {
        "params": params,
        "retrain_s": round(t, 1),
        "single_run_loo_h": round(5000 * t / H, 1),
        "measure_loo_reliability_h": round(2 * 5000 * t / H, 1),
        "measure_lds_reliability_h": round(3 * 50 * t / 2 / H, 1),
        "note": "timed on random CIFAR-shaped tensors; reliabilities not measured",
    }
    print("cifar2_resnet9", report["cifar2_resnet9"])
    if torch.backends.mps.is_available():
        t, _ = time_resnet9(device="mps")
        report["cifar2_resnet9_mps"] = {
            "retrain_s": round(t, 1),
            "single_run_loo_h": round(5000 * t / H, 1),
            "measure_lds_reliability_h": round(3 * 50 * t / 2 / H, 1),
        }
        print("cifar2_resnet9 (mps)", report["cifar2_resnet9_mps"])
    (root / "p4_feasibility.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
