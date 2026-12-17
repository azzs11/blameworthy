"""Multiple-comparison check for the Adult detector comparison.

Six scores were compared on the five fresh flip seeds (p3_adult_confirm.json).
For each: one-sample t-test of the gain over random removal across seeds
(t = mean / s.e., df = 4), then Holm's step-down correction over the six.
Post-processing only.

Usage: uv run python scripts/p3_holm.py
"""

import json

import numpy as np
from scipy import stats

from blameworthy.benchmark import data_root


def main():
    root = data_root()
    d = json.loads((root / "p3_adult_confirm.json").read_text())["injected_10pct"]
    n = len(d["flip_seeds"])
    names = [k for k, v in d.items() if isinstance(v, dict) and "gain_vs_random" in v]
    p = {}
    for k in names:
        mean, se = d[k]["gain_vs_random"]
        p[k] = float(2 * stats.t.sf(abs(mean / se), df=n - 1))
    order = sorted(names, key=p.get)
    holm, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * p[k]))
        holm[k] = running
    rep = {
        k: {
            "gain_pp": round(100 * d[k]["gain_vs_random"][0], 2),
            "p": round(p[k], 4),
            "p_holm": round(holm[k], 4),
            "significant_at_05_holm": bool(holm[k] < 0.05),
        }
        for k in order
    }
    print(json.dumps(rep, indent=1))
    assert np.isfinite(list(p.values())).all()
    (root / "p3_holm.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
