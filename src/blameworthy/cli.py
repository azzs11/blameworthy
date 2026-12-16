"""blameworthy flag: rank rows of a CSV by how likely their label is wrong.

    blameworthy flag data.csv --label income [--val clean.csv] [--frac 0.08] [--out flags.csv]

Writes the input rows with two extra columns, `suspicion` (0-1, higher = more
suspect) and `flagged` (top `frac`), sorted most suspect first. Without
--val the score is out-of-fold loss; with a validation CSV whose labels you
trust, it is self-influence + validation harm. Flagged rows
are for review, not deletion: on real data most of them are hard, not wrong.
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
    a = p.parse_args(argv)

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


if __name__ == "__main__":
    raise SystemExit(main())
