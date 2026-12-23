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

- **Single-example "exact" truth is a laptop object only for convex models.**
  For logistic regression it settles after ~6 retrains per example; for a
  small MLP it would take ~2,000 (values) to 13,000 (ranks). Group-removal
  truth (what LDS uses) stays reliable and cheap for both. On ResNet-9 it
  depends on training: Spearman 0.07 run to run with dattri's recipe, 0.41
  with a better-trained one.
- **On the convex model, the influence function is the best method on every
  yardstick**, and LDS ranks methods the same way exact LOO does once
  each is tuned. On the MLP, methods get ~13% of what the group truth allows.
- **For cleaning labels, rank by loss, then aggregate and confirm by
  retraining.** Loss finds the most flips; self-influence plus a clean
  validation set removes the most harmful ones; averaging over runs is what
  matters for non-convex models. On real labels, flag for review, don't
  delete.

Who this is for: anyone grading a data-attribution method, choosing one for
data cleaning, or deciding how much retraining a ground truth needs.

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

It isn't an MNIST quirk. On Adult, the converged logistic regression's LOO
truth is deterministic, while a small MLP on the same data (one hidden layer,
SGD, same test accuracy) agrees with itself run to run at Pearson 0.09: about
40 retrains per example for reliability 0.8.

**2. How many retrains would fix it.** Treating a single run as a noisy
measurement (Spearman–Brown, checked against split halves: predicted 0.78,
measured 0.81), a rank-level truth with reliability 0.8 needs about **6
retrains per removed example** for logistic regression and about **13,000**
for the MLP. At 3.3 s per MLP retrain that is not a laptop project, or a
cluster one.

![reliability of exact LOO vs number of retrains](figures/truth_reliability.png)

**3. The proxy's own targets hold up better than LOO.** Retraining dattri's 50
half-data subsets under new seeds and orders, the LDS targets agree with
themselves at Spearman 0.87 (LR) and 0.60 (MLP). Removing half the data is a
signal that survives training noise; removing one example is not. On a
ResNet-9 (CIFAR-2, cat vs dog) it depends on how well the model is trained.
With dattri's recipe (10 epochs, lr 0.01; 61% test accuracy), two independent
sets of 50 half-data retrains agree at Spearman 0.07, about 57 retrains per
subset for reliability 0.8. With a better recipe (20 epochs, one-cycle lr,
horizontal flips; 73%), they agree at 0.41, about 6. Most of the noise was
undertraining, and the released targets inherit it: ours match dattri's at
0.05 (their recipe) and 0.24 (ours). A ground truth is only as reliable as the
training run behind it, so measure that before grading against it.

Graded against that better-trained group truth (two runs averaged: reliability
0.58, so a perfect method would reach about 0.76), the influence function on
the final layer (exact, on penultimate features, damping tuned on the other
half of test points) gets LDS 0.25 from one model and 0.32 averaged over five.
Last-layer gradient dot products (TracIn) and feature similarity get 0.03–0.05.
Full-gradient methods weren't run: 4.8M parameters is past this laptop.
Against dattri's released targets the same scores read 0.19 and 0.24, close
to the roughly 0.26 those targets allow, and the two weak methods swap places
(gradient 0.09, similarity 0.01). Graded against noisy truth, a method looks
nearly as good as it can get, and the order of weak methods is noise.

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

![methods vs LDS and exact LOO](figures/methods_vs_truth.png)

On the MLP (hyperparameters picked by LDS, since its single-run LOO is noise):

| method | LDS | LOO Spearman | top-10 overlap | CPU s |
|---|---|---|---|---|
| TracIn | 0.10 | 0.01 | 0.03 | 587 |
| TRAK-10 | 0.10 | −0.00 | 0.03 | 3278 |
| TRAK-1 | 0.04 | 0.01 | 0.03 | 320 |

Against single-run LOO everything is at chance (top-10 chance is 0.02), which
is what result 2 predicts: there is nothing stable there to match. Against the
group truth, which is reliable (noise ceiling 0.77), the best method reaches
0.10. The MLP failure is the methods', not only the truth's.
The MLP has no hard stratum either. TracIn's LDS dips on the most confidently
classified fifth of test points (−0.06 vs the least confident fifth), but
that is where the group truth itself is least reliable (0.49 vs 0.69);
controlling for it, the dip is −0.03 and not significant.

When IF and TRAK-50 disagree about a test point's top 10 (about 4 of the 10
examples), the truth sides with IF: its disputed picks sit at the 96th
percentile of the 10-run averaged LOO effect, TRAK's at the 79th. Averaging the
two methods' ranks scores below IF alone (0.54 vs 0.60 against averaged truth).
How much two methods agree on a test point predicts whether the weaker one is
right there (Spearman 0.47), and says nothing about the stronger one (−0.03).
Agreement between methods is not a confidence signal for the best method.

**6. Attribution uncertainty, checked for coverage.** Intervals from the spread
of IF across 20 independently trained checkpoints cover a fresh exact-LOO run
**7%** of the time at nominal 90%. Split-conformal intervals, calibrated against
truth runs, cover 91% on held-out test points and held-out runs. No
attribution-side signal (ensemble spread, effect size) makes them narrower than
constant width; an oracle that knew each pair's truth noise would be ~30%
narrower. The noise is local; current methods can't see where.

<img src="figures/coverage.png" alt="coverage of naive vs conformal intervals" width="420">

Moving to where truth is reliable fixes that. For the test loss after
retraining on one of dattri's half-data subsets, predicted from summed
attribution scores, split-conformal intervals (fitted, calibrated and checked
on disjoint subsets and independent retrains) cover 81/91/95% at nominal
80/90/95. On logistic regression the influence function makes the 90%
intervals 25% narrower than a no-attribution baseline at the same coverage.
On the MLP, TracIn makes them no narrower: whatever it knows about group
effects, the baseline already knew.

**7. Mislabel detection, as a tool.**

- Ranking: plain training loss beats self-influence on MNIST-LR (precision@k
  0.85 vs 0.79) and on Adult (0.64 vs 0.54). Out-of-fold loss is no better.
- Removal: on Adult with 10% injected flips, removing the top-ranked examples
  by self-influence + validation harm helps most after retraining: **+0.55 pp**
  held-out accuracy over random removal (s.e. 0.13, significant in 4/5 seeds).
  Training loss: +0.27 pp. That score was picked after looking at those seeds,
  so it was re-tested on five fresh ones: +0.60 pp (s.e. 0.09, 4/5), about
  three quarters of what removing exactly the flipped labels gets (+0.78).
  Out-of-fold loss + validation harm does as well (+0.63), so the
  validation-harm term carries it; self-influence alone gets +0.19. Tested
  across the five seeds with Holm's correction over the six scores compared,
  self-influence + validation harm (p = 0.013) and validation harm alone
  (+0.44, p = 0.011) clear 0.05; out-of-fold loss + validation harm, with
  more spread between seeds, just misses (p = 0.055), and the loss scores and
  self-influence don't.
- Stability: for the MLP, the top-500 flags of two training runs overlap at
  Jaccard 0.26. Rank-averaging 10 runs lifts precision from 0.51 to 0.67. For
  logistic regression (Jaccard 0.86) it adds 0.01. Train twice, compare flags,
  and only aggregate if they disagree.
  The Adult MLP is the case where they agree (Jaccard 0.77): averaging 10
  runs moves training-loss precision from 0.64 to 0.65 and the retrain gain
  not at all (+0.45 pp vs random; oracle +0.70). Gradient-norm
  self-influence is again the weaker ranker (0.55).
- Removal on MNIST (10% flips, remove the top 500, retrain 10 times, score on
  9,500 test images nothing else touches): for the MLP, averaging the detector
  over 10 runs nearly doubles the gain (self-influence +1.8 → +3.4 pp over
  random removal; the oracle gets +5.2). For logistic regression it barely
  matters, and self-influence beats training loss after retraining (+0.2 to
  +0.3 pp, paired, s.e. ≤0.1) despite lower precision (0.79 vs 0.83). Same
  pattern as Adult: the score that finds the most flips is not the score whose
  removal helps most. On the LR with uniform flips, self-influence removal
  matches the oracle; some of what it removes is clean but harmful. (LR numbers
  are on a fresh flip draw, since the self-influence damping was picked on the
  first one; the first draw gave a larger, optimistic gap.)

![remove-and-retrain on MNIST](figures/remove_and_retrain.png)
- On Adult's own labels (no injection), removing the top 5% by any score
  **lowers** held-out accuracy by ~0.3 pp. The flagged examples are mostly hard,
  not wrong. Operating point: flag for review, don't delete. At a 0.7 precision
  target, flagging 8% of the data recovers 57% of injected flips, and the
  threshold transfers across noise draws (calibration precision 0.73, held-out
  0.71).

**8. Attribution when the labels are wrong.** Exact LOO truth regenerated on
MNIST-LR with 10% of training labels flipped (4 runs, averaged; test labels
clean), against the same 4 run configurations on clean labels:

| | exact IF | TRAK-1 |
|---|---|---|
| Spearman vs truth, clean labels | 0.57 | 0.30 |
| Spearman vs truth, noisy labels | 0.61 | 0.30 |
| … on the flipped examples only | 0.84 | 0.43 |
| … on clean examples, same count | 0.55 | 0.28 |
| truly most-harmful 10 per test point, recovered | 0.76 | 0.47 |

Label noise does not make attribution less faithful; the mislabeled examples
are where it is most faithful. Flips are 11% of training rows but 48% of each
test point's ten truly most harmful examples, and their effects are large
enough to rank. The methods over-flag them a little (53–56% of their own
bottom ten). The worry that attribution breaks exactly when you need it for
data cleaning doesn't hold here.

## What exact truth costs

Measured retrain time on this laptop (4 CPU threads, other work running),
times the retrain counts from result 2. "Reliable" means reliability 0.8.

| | params | one retrain | single-run LOO | reliable LOO | reliable group truth (LDS) |
|---|---|---|---|---|---|
| MNIST logistic regression | 8k | 0.9 s | 1.2 h | 7 h (ranks) | under a minute |
| MNIST MLP | 109k | 3 s | 4 h | 8,000 h (values), 55,000 h (ranks) | 4 min |
| CIFAR-2 ResNet-9 | 4.8M | 28 min CPU, 4 min Apple GPU | 330 h on GPU | unknown, ≥ MLP | ~12 h on GPU (6 runs × 50 subsets, well trained); ~70 h with dattri's recipe |

Single-example truth stops being a laptop object between the first two rows.
Group truth stays cheap through the second and costs an overnight GPU run at
the third, if the model is trained well. That's the practical argument for
grading on group removals, and for checking their reliability before trusting
them.

## Use it

To rank the rows of a CSV by how likely their label is wrong:

```bash
uv run blameworthy flag data.csv --label income --out flags.csv
uv run blameworthy flag data.csv --label income --val trusted.csv --out flags.csv
```

The output is the input, sorted most suspect first, with `suspicion` (0–1) and
`flagged` (top 8% by default; `--frac` to change). Without `--val` the score
is out-of-fold loss of a converged logistic regression; with a validation file
whose labels you trust, it is self-influence + validation harm. On Adult with
10% injected flips the default flags 8% of rows at precision 0.73, recall 0.58.
Validation harm only works if the validation labels are clean: computed
against noisy folds instead, it finds flips at 0.24 precision (chance 0.10),
so the tool doesn't pretend otherwise.

Against [cleanlab](https://github.com/cleanlab/cleanlab) on six OpenML tables
(10% flips, 3 flip seeds each; cleanlab given 5-fold logistic-regression
probabilities), the default score is the same signal and performs the same.
"Gain" is clean-test accuracy after dropping the top 8% and refitting, minus
dropping a random 8%, in points:

| table | rows | classes | AUROC flag / cleanlab | gain flag / cleanlab | gain, drop exactly the flips |
|---|---|---|---|---|---|
| adult | 5000 | 2 | 0.924 / 0.924 | +0.08 / +0.14 | +0.26 |
| bank-marketing | 5000 | 2 | 0.966 / 0.966 | +0.07 / +0.17 | −0.13 |
| spambase | 2760 | 2 | 0.958 / 0.957 | +1.45 / +1.53 | +1.78 |
| credit-g | 600 | 2 | 0.812 / 0.809 | +0.88 / +0.72 | +1.22 |
| segment | 1386 | 7 | 0.992 / 0.993 | +2.89 / +2.68 | +1.59 |
| letter | 5000 | 26 | 0.971 / 0.972 | +2.67 / +2.82 | +2.28 |

So `flag` is a small, dependency-light version of the standard recipe, not an
improvement on it. Two things it adds: a fixed review budget instead of
cleanlab's own cut (which flags 1.2–2.4× the number of flips, at precision
0.26–0.73), and `--val`, which ranks flips worse (AUROC 0.79–0.98) but gave the
largest gain on the two tables where removing flips barely matters (adult
+0.23, bank-marketing +0.57). Where the oracle is near zero, a logistic
regression simply isn't hurt much by 10% symmetric noise.

To grade your own attribution method on the benchmark, save a (5000, 500)
train-by-test score matrix (positive = the training example helps that test
prediction, as with influence functions) and run:

```bash
uv run blameworthy grade scores.npy --setting mnist_lr
```

```
mnist_lr, held-out test half               lds  loo_spearman         top10
yours                                      0.643         0.366         0.591
influence function (exact)                 0.734         0.542         0.681
TRAK-50                                    0.652         0.383         0.584
TracIn                                     0.183         0.048         0.106
noise ceiling                              0.934         0.640             -
95% CI, yours: lds [0.6314, 0.6552], loo_spearman [0.3578, 0.3733], top10 [0.5732, 0.6092]
```

(That one is TRAK-10.) It downloads only dattri's truth tables (~10 MB), grades
on the same held-out half as the tables above, and puts your numbers next to
the tuned methods and what a perfect method could reach given the noise in
each truth. On `mnist_mlp` it reports LOO too but tells you to go by LDS.

The same question shows up in retrieval, where training labels are
query–document relevance judgments, and noisy ones (click-derived, crowd, or
LLM-assigned) are the norm. Tested on SciFact (BEIR): 809 training claims, the
top 20 abstracts by TF-IDF plus the judged ones as candidates (13,091 training
pairs, 5.6% relevant; a fifth of the claims held out as the clean `--val` set), eight lexical features (TF-IDF, BM25, LSA, title overlap, rank,
lengths) and a logistic-regression reranker. 20% of the relevant pairs were
relabelled non-relevant and as many non-relevant pairs relevant (294 corrupted
pairs; 3 seeds). `flag` finds them about as well as on the tables: AUROC 0.88,
72% of the corrupted pairs in the top 8% (cleanlab: 0.88, 71%). But the
reranker doesn't care: nDCG@10 on the 300 test claims is 0.674 with clean
labels and 0.674 with noisy ones, removing exactly the corrupted pairs gains
0.001, and removing the flagged 8% *costs* 0.003, because the flags also take
out real but hard relevant pairs. With a few strong features the model
shrugs off this noise, so here `flag` is a way to audit the judgments, not to
improve the ranker; a higher-capacity reranker may be different (not tested).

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
- Intervals in the tables resample test points. Resampling training rows as
  well widens them 1.3–2× (exact IF LOO Spearman: [0.533, 0.553] instead of
  [0.534, 0.551]); no comparison in this README changes.
- Nothing here says anything about large models. The whole point is the regime
  where retraining is cheap.
- Instability of LOO truth in deep nets is already known (Søgaard et al. 2021;
  Nguyen et al. 2023), and averaging truth over retrains, for single and group
  removals, is standard practice (Bae et al. 2024, "expected LOO"). What's
  added here is the convex/non-convex split, a measured retrain count, the
  reliability of single vs group truth side by side, and the coverage check.

## Reproduce

```bash
uv sync
uv run pytest                 # unit tests + pinned headline numbers (~10 min)
scripts/repro.sh quick        # every LR and Adult number (~2 h)
scripts/repro.sh              # everything, incl. MLP truth sweeps (~10 h)
```

CPU only, 16 GB RAM, nothing to download by hand. Working files land in
`data/`; the result JSONs every README number comes from are committed in
`results/`, and a test fails if the two drift apart. Figures in `figures/`.

As a library: `pip install git+https://github.com/azzs11/blameworthy`. That
covers `flag` and `grade`; running the attribution methods also needs dattri:
`pip install "blameworthy[methods] @ git+https://github.com/azzs11/blameworthy"`.
Data then goes to `~/.cache/blameworthy`, or wherever `BLAMEWORTHY_DATA` points.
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
Nguyen et al. (2023), Bae et al. (2024). None of those are mine.
