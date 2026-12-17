"""Copy result JSONs from data/ (gitignored) to results/ (tracked), so every
number in the README can be traced without re-running anything.

Usage: uv run python scripts/collect_results.py
"""

import shutil
from pathlib import Path

from blameworthy.benchmark import data_root


def main():
    # superseded: untuned first table (retracted), pre-damping-sweep detector run
    STALE = {"p1_methods_vs_truth.json", "p3_mislabel_lr.json", "p0_seed_noise.json"}
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    for p in sorted(data_root().glob("*.json")):
        if p.name not in STALE:
            shutil.copy2(p, out / p.name)
    print(sorted(q.name for q in out.glob("*.json")))


if __name__ == "__main__":
    main()
