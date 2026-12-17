"""Render README figures from the result JSONs in data/. Writes figures/*.png.

Usage: uv run python scripts/figures.py
"""

import json
from pathlib import Path

import matplotlib


def main():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402
    import numpy as np  # noqa: E402

    from blameworthy.benchmark import data_root  # noqa: E402

    root = data_root()
    out = Path(__file__).resolve().parents[1] / "figures"
    out.mkdir(exist_ok=True)
    S1, S2, S3 = "#257de0", "#f47230", "#00b894"
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "axes.edgecolor": GRID,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )

    def load(name):
        return json.loads((root / f"{name}.json").read_text())

    # 1. how many retrains make exact LOO truth reliable (Spearman-Brown)
    rel = load("p2_truth_reliability")
    k = np.logspace(0, 4.5, 300)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    series = [
        ("MNIST-LR, values (Pearson)", rel["mnist_lr"]["projection"]["pearson"], S1),
        ("MNIST-LR, ranks (Spearman)", rel["mnist_lr"]["projection"]["spearman"], S2),
    ]
    if "mnist_mlp" in rel:  # absent after `repro.sh quick`
        series.append(
            ("MNIST-MLP, values (Pearson)", rel["mnist_mlp"]["projection"]["pearson"], S3)
        )
    for label, p, c in series:
        r = p["single_run_r"]
        ax.plot(k, k * r / (1 + (k - 1) * r), color=c, label=label)
        kk = p["k_for_R0.8"]
        ax.plot([max(kk, 1)], [0.8], "o", ms=8, color=c, mec="white", mew=2, zorder=3)
        ax.annotate(
            f"{kk:,.0f}" if kk >= 1 else "1",
            (max(kk, 1), 0.8),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            color=INK,
        )
    ax.axhline(0.8, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("retrains averaged per removal")
    ax.set_ylabel("reliability of exact LOO truth")
    ax.set_title("Exact leave-one-out is only exact once you average it", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "truth_reliability.png")
    plt.close(fig)

    # 2. methods vs truth on MNIST-LR, with noise ceilings
    tab = load("p1_table_mnist_lr")
    names = ["if_exact-1", "trak-50", "trak-10", "trak-1", "tracin-1"]
    pretty = ["IF (exact)", "TRAK-50", "TRAK-10", "TRAK-1", "TracIn"]
    ceil = {
        "lds": tab["lds_noise_ceiling"],
        "loo_spearman": float(np.sqrt(rel["mnist_lr"]["both"]["spearman"][0])),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (metric, title) in zip(
        axes, [("lds", "LDS (proxy)"), ("loo_spearman", "Spearman vs exact LOO")], strict=True
    ):
        y = np.arange(len(names))[::-1]
        for yi, n in zip(y, names, strict=True):
            m, (lo, hi) = tab["methods"][n][metric]
            ax.plot([lo, hi], [yi, yi], color=S1, lw=2)
            ax.plot([m], [yi], "o", ms=8, color=S1, mec="white", mew=2)
            ax.annotate(
                f"{m:.2f}",
                (m, yi),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                color=INK,
            )
        ax.axvline(ceil[metric], color=INK2, lw=1, ls=(0, (3, 3)))
        ax.annotate(
            f"noise ceiling {ceil[metric]:.2f}",
            (ceil[metric], len(names) - 0.4),
            xytext=(-4, 0),
            textcoords="offset points",
            ha="right",
            color=INK2,
            fontsize=9,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(names) - 0.1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(names))[::-1], pretty)
    fig.suptitle("MNIST-LR, held-out test points, tuned", x=0.02, y=1.06, ha="left", fontsize=11)
    fig.savefig(out / "methods_vs_truth.png")
    plt.close(fig)

    # 3. coverage of exact-influence intervals
    cov = load("p2_coverage")
    lv = sorted(cov["levels"])
    nom = [cov["levels"][x]["nominal"] for x in lv]
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    ax.plot([0.75, 1], [0.75, 1], color=INK2, lw=1, ls=(0, (3, 3)))
    ax.plot(
        nom,
        [cov["levels"][x]["conformal_coverage_heldout"] for x in lv],
        "-o",
        color=S1,
        ms=8,
        mec="white",
        mew=2,
        label="split conformal",
    )
    ax.set_xlim(0.75, 1)
    ax.set_ylim(0, 1.02)
    ax.plot(
        nom,
        [cov["levels"][x]["naive_coverage_heldout"] for x in lv],
        "-o",
        color=S2,
        ms=8,
        mec="white",
        mew=2,
        label="naive (spread across 20 runs)",
    )
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("held-out coverage of exact LOO")
    ax.set_title("Intervals that cover the truth", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="center right")
    fig.savefig(out / "coverage.png")
    plt.close(fig)

    # 4. remove-and-retrain on MNIST (if results exist)
    # LR: prefer the fresh flip draw (its self-influence damping was picked on draw 7)
    rr = [
        p.with_name(p.stem + "_flip11.json") if p.with_name(p.stem + "_flip11.json").exists() else p
        for p in sorted(root.glob("p3_retrain_mnist_*.json"))
        if "_flip" not in p.name
    ]
    if rr:
        rows = [json.loads(p.read_text()) for p in rr]
        keys = [
            ("oracle", "oracle (true flips)"),
            ("self_influence_avg10", "self-influence, 10 runs"),
            ("self_influence_1run", "self-influence, 1 run"),
            ("train_loss_avg10", "training loss, 10 runs"),
            ("train_loss_1run", "training loss, 1 run"),
        ]
        order = {"mnist_lr": 0, "mnist_mlp": 1}
        rows.sort(key=lambda r: (order[r["setting"]], r["mode"] != "uniform"))
        nr = (len(rows) + 1) // 2
        fig, axes = plt.subplots(
            nr, 2, figsize=(8, 2.8 * nr), sharey=True, sharex=True, squeeze=False
        )
        axes = axes.ravel()
        for ax, r in zip(axes, rows, strict=False):
            y = np.arange(len(keys))[::-1]
            for yi, (kk, _) in zip(y, keys, strict=True):
                m, se = r[kk]["gain_vs_random"]
                m, se = 100 * m, 100 * se
                ax.plot([m - 2 * se, m + 2 * se], [yi, yi], color=S1)
                ax.plot([m], [yi], "o", ms=8, color=S1, mec="white", mew=2)
                ax.annotate(
                    f"{m:+.1f}", (m, yi), xytext=(0, 7), textcoords="offset points", ha="center"
                )
            ax.axvline(0, color=INK2, lw=1)
            model = "LR" if r["setting"] == "mnist_lr" else "MLP"
            ax.set_title(f"MNIST-{model}, {r['mode']} noise", loc="left", fontsize=10)
            ax.set_ylim(-0.6, len(keys) - 0.3)
            ax.grid(axis="y", visible=False)
        for ax in axes[-2:]:
            ax.set_xlabel("accuracy gain vs random removal (pp)")
        axes[0].set_yticks(np.arange(len(keys))[::-1], [lbl for _, lbl in keys])
        fig.tight_layout()
        fig.suptitle(
            "Remove the top 10% flagged, retrain 10x (bars: ±2 SE)",
            x=0.02,
            y=1.03,
            ha="left",
            fontsize=11,
        )
        fig.savefig(out / "remove_and_retrain.png")
        plt.close(fig)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
