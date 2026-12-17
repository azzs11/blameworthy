#!/usr/bin/env bash
# Regenerate every number in the README, in dependency order.
# Times are wall-clock on a 16 GB Apple Silicon laptop (CPU only).
# Everything is cached under data/; re-running skips finished work.
#
#   scripts/repro.sh          # everything (~10 h, mostly the MLP truth sweeps)
#   scripts/repro.sh quick    # logistic regression only (~2 h)
set -euo pipefail
cd "$(dirname "$0")/.."
run() { echo "==> $*"; uv run python -u "$@"; }

uv sync --locked

# P0: exact LOO truth, regenerated across init seeds and data orders (LR: ~8 min each, 4 in parallel)
for s in 0 1 2 3 4; do run scripts/p0_seed_noise.py mnist_lr "$s" & done; wait
for so in "0 1" "0 2" "0 3" "1 1" "1 2"; do run scripts/p0_seed_noise.py mnist_lr $so & done; wait
run scripts/p0_seed_noise_report.py mnist_lr

# P1: methods vs truth (LR)
run scripts/p1_damping.py
run scripts/p1_tune.py mnist_lr            # ~45 min (TRAK-10 grid)
run scripts/p1_table.py mnist_lr           # ~20 min (TRAK-50)
run scripts/p1_strata.py
run scripts/p1_disagreement.py
run scripts/p1_ci_2way.py                 # ~10 min

# P2: truth reliability, LDS-target reliability, coverage (LR)
run scripts/p2_lds_reliability.py mnist_lr 3
run scripts/p2_coverage.py 20

# P3: mislabel detection (LR, Adult)
run scripts/p3_mislabel_lr.py 10 uniform
run scripts/p3_mislabel_lr.py 10 pairflip
run scripts/p3_retrain_mnist.py mnist_lr uniform    # ~3 min each
run scripts/p3_retrain_mnist.py mnist_lr pairflip
run scripts/p3_retrain_mnist.py mnist_lr uniform 11  # fresh flip draw (damping picked on 7)
run scripts/p3_retrain_mnist.py mnist_lr pairflip 11
run scripts/p3_adult.py                    # ~15 min
run scripts/p3_adult.py confirm            # fresh flip seeds for the picked score
run scripts/p3_holm.py                     # Holm correction over the six scores
run scripts/p3_operating_point.py
run scripts/p4_cli_check.py
run scripts/p4_retrieval.py                # ~5 min, SciFact noisy relevance labels
run scripts/p4_cli_bench.py               # ~5 min, vs cleanlab on 6 OpenML tables
run scripts/p3_adult_mlp.py                # ~10 min
# exact truth under 10% label flips (4 sweeps, ~9 min each in parallel)
for so in "0" "1" "0 1" "1 1"; do run scripts/p0_seed_noise.py mnist_lr $so --flip 11 & done; wait
run scripts/p3_noisy_truth.py

if [[ "${1:-}" == "quick" ]]; then
  run scripts/p2_truth_reliability.py mnist_lr
  run scripts/figures.py
  exit 0
fi

# MLP: truth sweeps (~30 min each, 3 in parallel), then everything that depends on them
for so in "0" "1" "2" "0 1" "0 2" "1 1"; do run scripts/p0_seed_noise.py mnist_mlp $so & done; wait
run scripts/p0_seed_noise_report.py mnist_mlp
run scripts/p2_truth_reliability.py mnist_lr mnist_mlp
run scripts/p2_lds_reliability.py mnist_mlp 3
run scripts/p1_tune.py mnist_mlp           # ~45 min
run scripts/p1_table.py mnist_mlp          # ~1 h (TRAK-10)
run scripts/p1_strata.py mnist_mlp
run scripts/p2_group_coverage.py
run scripts/p3_mislabel_mlp.py 10 uniform
run scripts/p3_mislabel_mlp.py 10 pairflip
run scripts/p3_retrain_mnist.py mnist_mlp uniform   # ~10 min each
run scripts/p3_retrain_mnist.py mnist_mlp pairflip
run scripts/p4_feasibility.py
run scripts/p4_resnet9_lds.py 2      # ~2.5 h on Apple GPU (MPS); resumable
run scripts/p4_resnet9_lds.py 2 strong   # ~4.5 h on MPS: better-trained recipe
run scripts/p4_resnet9_methods.py        # ~40 min on MPS: last-layer methods vs that truth
run scripts/collect_results.py
run scripts/figures.py
