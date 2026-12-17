"""blameworthy flag: rank rows of a CSV by how likely their label is wrong.

    blameworthy flag data.csv --label income [--val clean.csv] [--frac 0.08] [--out flags.csv]
    blameworthy grade scores.npy --setting mnist_lr

Writes the input rows with two extra columns, `suspicion` (0-1, higher = more
suspect) and `flagged` (top `frac`), sorted most suspect first. Without
--val the score is out-of-fold loss; with a validation CSV whose labels you
trust, it is self-influence + validation harm. Flagged rows
are for review, not deletion: on real data most of them are hard, not wrong.

`grade` scores an attribution method on dattri's MNIST slice against exact
leave-one-out and LDS truth (held-out half of test points), next to tuned
reference methods and the noise ceiling of each truth.
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="blameworthy")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("flag", help="rank CSV rows by label suspicion")
    f.add_argument("csv")
    f.add_argument("--label", required=True, help="label column")
    f.add_argument("--val", help="CSV with trusted labels, same columns")
    f.add_argument("--frac", type=float, default=0.08, help="share of rows to flag")
    f.add_argument("--l2", type=float, default=1e-3)
    f.add_argument("--out", help="output CSV (default: stdout)")
    g = sub.add_parser("grade", help="grade a (5000, 500) score matrix against exact truth")
    g.add_argument("scores", help=".npy, or .pt holding a tensor (or {'scores': tensor})")
    g.add_argument("--setting", choices=("mnist_lr", "mnist_mlp"), default="mnist_lr")
    g.add_argument("--json", action="store_true", help="print JSON instead of a table")
    a = p.parse_args(argv)
    if a.cmd == "grade":
        return _grade(a)

    import pandas as pd

    from blameworthy.detect import encode_table, suspicion_scores

    df = pd.read_csv(a.csv, skipinitialspace=True)
    if a.label not in df.columns:
        p.error(f"no column {a.label!r}; have {list(df.columns)}")
    x, y, classes, state = encode_table(df, a.label)
    x_val = y_val = None
    if a.val:
        vdf = pd.read_csv(a.val, skipinitialspace=True)
        x_val, y_val, _, _ = encode_table(vdf, a.label, classes=classes, like=state)
    s = suspicion_scores(x, y, x_val, y_val, l2=a.l2)
    out = df.assign(suspicion=s.round(4), flagged=s > 1 - a.frac)
    out = out.sort_values("suspicion", ascending=False)
    out.to_csv(a.out or sys.stdout, index_label="row")
    print(f"flagged {int(out.flagged.sum())} of {len(out)} rows", file=sys.stderr)
    return 0


def _grade(a) -> int:
    import json

    import numpy as np

    from blameworthy.grade import CEILING, REFERENCE, grade_against_benchmark

    if a.scores.endswith(".npy"):
        s = np.load(a.scores)
    else:
        import torch

        s = torch.load(a.scores, map_location="cpu", weights_only=True)
        s = s["scores"] if isinstance(s, dict) else s
        s = s.numpy()
    res = grade_against_benchmark(s, a.setting)
    if a.json:
        print(json.dumps({"setting": a.setting, "yours": res}, indent=1))
        return 0
    metrics = ("lds", "loo_spearman", "top10")

    def cell(v):
        return "-" if v is None else f"{v:.3f}"

    rows = [("yours", {m: res[m][0] for m in metrics})]
    rows += list(REFERENCE[a.setting].items())
    rows.append(("noise ceiling", CEILING[a.setting]))
    print(f"{a.setting}, held-out test half    " + "".join(f"{m:>14}" for m in metrics))
    for name, r in rows:
        print(f"{name:34}" + "".join(f"{cell(r.get(m)):>14}" for m in metrics))
    print("95% CI, yours: " + ", ".join(f"{m} [{res[m][1][0]}, {res[m][1][1]}]" for m in metrics))
    if a.setting == "mnist_mlp":
        print("LOO truth here is single-run and ~noise (README result 2); go by LDS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
