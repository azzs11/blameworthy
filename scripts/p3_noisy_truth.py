"""Does attribution still match exact truth when training labels are wrong?

MNIST-LR, 10% uniform label flips (flip seed 11; test labels clean). Exact LOO
truth is regenerated on the usual 500-example training subset under the noisy
labels, over 4 runs (2 init seeds x 2 data orders), and averaged; the same 4
run configurations under clean labels give the matched clean baseline.

Scored on held-out test points:
  1. faithfulness (per-test-point Spearman vs averaged truth) of exact IF and
     TRAK-1, noisy vs clean;
  2. the same restricted to flipped vs clean training rows: is attribution
     worse exactly on the mislabeled examples?
  3. the most harmful examples by truth (most negative LOO effect: removing
     them lowers test loss): what share are flips, and how many does each
     method recover in its own bottom 10?

Needs: data/loo_flip/mnist_lr_*_flip11.pt (scripts/p0_seed_noise.py ... --flip 11)
Usage: uv run python scripts/p3_noisy_truth.py
"""

import json

import numpy as np
import torch

from blameworthy import grade
from blameworthy.benchmark import data_root, load_mnist
from blameworthy.detect import inject_flips
from blameworthy.methods import attribute
from blameworthy.train import train
from blameworthy.truth import effects


def main():
    torch.set_num_threads(4)
    root = data_root()
    CONFIGS = ("seed0", "seed1", "seed0_order1", "seed1_order1")
    FLIP_SEED, IF_DAMPING, TRAK_REG = 11, 0.0178, 0.003  # damping/reg as tuned on clean LR (P1)

    d = load_mnist()
    y_noisy, flip_idx = inject_flips(d.y_train, 0.10, FLIP_SEED, "uniform")
    _, held = grade.tune_held_split()

    def avg_truth(folder, suffix):
        sts = [torch.load(root / folder / f"mnist_lr_{c}{suffix}.pt") for c in CONFIGS]
        for s in sts:
            assert not torch.isnan(s["loss"]).any(), "sweep unfinished"
        return sts[0]["train_idx"].numpy(), np.mean([effects(s).numpy() for s in sts], 0)

    idx, truth = {}, {}
    idx["clean"], truth["clean"] = avg_truth("loo", "")
    idx["noisy"], truth["noisy"] = avg_truth("loo_flip", f"_flip{FLIP_SEED}")
    assert (idx["clean"] == idx["noisy"]).all()
    rows = idx["clean"]
    is_flip = np.isin(rows, flip_idx.numpy())

    scores = {}
    for cond, y in (("clean", d.y_train), ("noisy", y_noisy)):
        m = train("mnist_lr", d.x_train, y, seed=0)
        ck = root / "scores" / f"mnist_lr_seed0_{cond}_flip{FLIP_SEED}_model.pt"
        ck.parent.mkdir(exist_ok=True)
        torch.save(m.state_dict(), ck)
        for method, kw in (
            ("if_exact", {"regularization": IF_DAMPING}),
            ("trak", {"regularization": TRAK_REG}),
        ):
            s = attribute(method, "mnist_lr", [ck], d.x_train, y, d.x_test, d.y_test, **kw)
            scores[(cond, method)] = s.numpy()[rows]

    report = {
        "flip_seed": FLIP_SEED,
        "n_rows": int(len(rows)),
        "n_flipped_rows": int(is_flip.sum()),
        "truth_runs": list(CONFIGS),
    }
    rng = np.random.default_rng(20261216)

    def rowsub_spearman(sc, tr, mask):
        return grade.spearman(sc[mask], tr[mask])[held]

    for (cond, method), sc in scores.items():
        tr = truth[cond]
        r = {"all": grade.bootstrap_ci(grade.spearman(sc, tr)[held])}
        if cond == "noisy":
            r["flipped_rows"] = grade.bootstrap_ci(rowsub_spearman(sc, tr, is_flip))
            r["clean_rows"] = grade.bootstrap_ci(rowsub_spearman(sc, tr, ~is_flip))
            # same-size random subsets of clean rows: is any gap just fewer rows?
            sub = []
            for _ in range(20):
                mask = np.zeros(len(rows), bool)
                mask[rng.choice(np.flatnonzero(~is_flip), is_flip.sum(), replace=False)] = True
                sub.append(rowsub_spearman(sc, tr, mask).mean())
            r["clean_rows_size_matched"] = round(float(np.mean(sub)), 4)
            # harmful: bottom 10 by truth per test point
            hit, flips_in_truth, flips_in_method = [], [], []
            for j in held:
                t_bot = set(np.argsort(tr[:, j])[:10])
                m_bot = set(np.argsort(sc[:, j])[:10])
                hit.append(len(t_bot & m_bot) / 10)
                flips_in_truth.append(is_flip[list(t_bot)].mean())
                flips_in_method.append(is_flip[list(m_bot)].mean())
            r["harmful_bottom10_overlap"] = round(float(np.mean(hit)), 4)
            r["flip_share_truth_bottom10"] = round(float(np.mean(flips_in_truth)), 4)
            r["flip_share_method_bottom10"] = round(float(np.mean(flips_in_method)), 4)
        report[f"{cond}/{method}"] = r
        print(cond, method, r, flush=True)
    report["flip_share_of_rows"] = round(float(is_flip.mean()), 4)
    (root / "p3_noisy_truth.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
