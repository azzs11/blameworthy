# blameworthy

Training-data attribution asks which training examples are responsible for a
prediction. The honest answer is to retrain without each example and look. That
costs thousands of trainings, so the field usually grades its methods against a
proxy (LDS) instead.

This repo works where the honest answer is affordable: the small MNIST settings
from [dattri](https://github.com/TRAIS-Lab/dattri), plus a tabular dataset, on
a laptop CPU. It regenerates exact leave-one-out (LOO) truth, more than once,
and checks both the methods and the truth itself.

The short version: the truth needed checking more than the methods did.

## What came out

**1. "Exact" LOO truth is exact for one training run, not for the model.**
Rerunning dattri's LOO protocol with a different seed or data order:

| how two exact-LOO runs differ | logistic regression | MLP |
|---|---|---|
| init seed only (Spearman) | 0.97 | −0.02 |
| data order only (Spearman) | 0.42 | 0.00 |
| init and order (Pearson) | 0.86 | 0.002 |

For the convex model, init washes out and data order is what's left. For the
MLP, two exact-LOO runs barely agree at all. Grading an MLP attribution method
against single-run LOO is grading it against noise.

**2. How many retrains would fix it.** Treating a single run as a noisy
measurement (Spearman–Brown, checked against split halves: predicted 0.78,
measured 0.81), a rank-level truth with reliability 0.8 needs about **6
retrains per removed example** for logistic regression and about **13,000**
for the MLP. At 3.3 s per MLP retrain that is not a laptop project, or a
cluster one.

**3. The proxy's own targets hold up better than LOO.** Retraining dattri's 50
half-data subsets under new seeds and orders, the LDS targets agree with
themselves at Spearman 0.87 (LR) and 0.60 (MLP). Removing half the data is a
signal that survives training noise; removing one example is not.

**4. Given converged training, the influence function is essentially exact.**
On Adult with L2 logistic regression trained to the optimum (Newton; warm and
cold LOO fits agree to 1e-10), influence functions match exact LOO at Spearman
0.9997. On MNIST with SGD the same estimator gets 0.54. The gap is training
noise, not the approximation.

**5. Methods vs truth, tuned fairly** (MNIST LR; hyperparameters chosen on half
the test points, reported on the other half):

| method | LDS | LOO Pearson | LOO Spearman | top-10 overlap | CPU s |
|---|---|---|---|---|---|
| influence function (exact) | 0.73 | 0.88 | 0.54 | 0.68 | 8 |
| TRAK-50 | 0.65 | 0.79 | 0.38 | 0.58 | 828 |
| TRAK-10 | 0.64 | 0.78 | 0.37 | 0.59 | 254 |
| TRAK-1 | 0.55 | 0.69 | 0.29 | 0.54 | 15 |
| TracIn | 0.18 | 0.16 | 0.05 | 0.11 | 68 |

Truth noise caps what is achievable: a perfect predictor of the expected effect
would reach about 0.64 Spearman against one run. Exact IF gets 85% of that,
TRAK-50 60%. Faithfulness does not depend on example difficulty once class and
per-example truth noise are controlled, so there is no hard stratum to fix.

**6. Attribution uncertainty, checked for coverage.** Intervals from the spread
of IF across 20 independently trained checkpoints cover a fresh exact-LOO run
**7%** of the time at nominal 90%. Split-conformal intervals, calibrated against
truth runs, cover 91% on held-out test points and held-out runs. No
attribution-side signal (ensemble spread, effect size) makes them narrower than
constant width; an oracle that knew each pair's truth noise would be ~30%
narrower. The noise is local; current methods can't see where.

**7. Mislabel detection, as a tool.**

- Ranking: plain training loss beats self-influence on MNIST-LR (precision@k
  0.85 vs 0.79) and on Adult (0.64 vs 0.54). Out-of-fold loss is no better.
- Removal: on Adult with 10% injected flips, removing the top-ranked examples
  by self-influence + validation harm is the only score that reliably helps
  after retraining: **+0.55 pp** held-out accuracy over random removal (s.e.
  0.13, significant in 4/5 seeds), matching an oracle that removes exactly the
  flipped labels. Training loss: +0.27 pp.
- Stability: for the MLP, the top-500 flags of two training runs overlap at
  Jaccard 0.26. Rank-averaging 10 runs lifts precision from 0.51 to 0.67. For
  logistic regression (Jaccard 0.86) it adds 0.01. Train twice, compare flags,
  and only aggregate if they disagree.
- On Adult's own labels (no injection), removing the top 5% by any score
  **lowers** held-out accuracy by ~0.3 pp. The flagged examples are mostly hard,
  not wrong. Operating point: flag for review, don't delete. At a 0.7 precision
  target, flagging 8% of the data recovers 57% of injected flips, and the
  threshold transfers across noise draws (calibration precision 0.73, held-out
  0.71).

## What didn't work, or isn't claimed

- An early result that LDS ranks methods differently from exact LOO was an
  artifact of untuned TRAK. Tuned, they agree.
- Picking IF damping by LDS instead of exact LOO costs 0.027 Spearman. Real,
  small.
- dattri's released MLP truth doesn't reproduce on CPU (best correlation 0.88);
  likely GPU dropout RNG. MLP truth here is regenerated on CPU instead.
- dattri's released LR truth has a position artifact: LOO effect size correlates
  with training index (Spearman −0.47), because the unshuffled protocol shifts
  every later batch.
- dattri 0.3.0's explicit influence function sums per-batch inverse Hessians;
  reported upstream as [TRAIS-Lab/dattri#264](https://github.com/TRAIS-Lab/dattri/issues/264).
  `if_exact` here is the closed-form version for logistic regression.
- Nothing here says anything about large models. The whole point is the regime
  where retraining is cheap.
- Instability of LOO truth in deep nets is already known (Søgaard et al. 2021;
  Nguyen et al. 2023). What's added here is the convex/non-convex split, the
  retrain count, the group-vs-single comparison, and the coverage check.

## Reproduce

```bash
uv sync
uv run pytest                 # unit tests + pinned headline numbers (~10 min)
scripts/repro.sh quick        # every LR and Adult number (~2 h)
scripts/repro.sh              # everything, incl. MLP truth sweeps (~10 h)
```

CPU only, 16 GB RAM, nothing to download by hand. Results land in `data/`.
CI recomputes the headline influence-function numbers and a slice of result 1
from a cold clone on every push.

## Layout

```
src/blameworthy/
  benchmark.py   dattri MNIST artifacts as tensors
  train.py       dattri's training loops, without DataLoader overhead (bit-exact)
  truth.py       resumable exact-LOO sweeps for any seed / data order
  lr_exact.py    closed-form gradients, Hessian, influence, self-influence
  methods.py     IF / TracIn / TRAK wrappers over dattri
  grade.py       Pearson / Spearman / top-k / LDS, bootstrap CIs, tune/held split
  tabular.py     Adult, and L2 logistic regression trained by Newton
scripts/         one script per result, p0 -> p3
tests/           equivalence, property and regression tests
```

## Credit

Built on influence functions (Koh & Liang, 2017), TracIn (Pruthi et al.,
2020), TRAK (Park et al., 2023), datamodels and LDS (Ilyas et al., 2022), and
dattri (Deng et al., 2024) and its released ground truth. Related work on noisy
LOO truth: Søgaard et al. (2021), Basu et al. (2021), Bae et al. (2022),
Nguyen et al. (2023). None of those are mine.
