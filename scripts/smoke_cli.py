"""Smoke test for an installed `blameworthy` executable.

Writes a separable table with 60 flipped labels, runs `blameworthy flag` as a
subprocess, and fails unless the flagged rows are mostly the flipped ones.
Uses only numpy/pandas/sklearn, which the package depends on.

Usage: python scripts/smoke_cli.py [path/to/blameworthy]
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else "blameworthy"
    x, y = make_classification(600, 6, n_informative=4, class_sep=4.0, flip_y=0.0, random_state=0)
    df = pd.DataFrame(x, columns=[f"f{i}" for i in range(6)])
    df["colour"] = np.where(x[:, 0] > 0, "red", "blue")
    df["label"] = np.where(y == 1, "yes", "no")
    flips = np.random.default_rng(0).choice(600, 60, replace=False)
    df.loc[flips, "label"] = np.where(df.loc[flips, "label"] == "yes", "no", "yes")

    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "d.csv", Path(tmp) / "f.csv"
        df.to_csv(src, index=False)
        subprocess.run([exe, "flag", str(src), "--label", "label", "--out", str(out)], check=True)  # noqa: S603
        f = pd.read_csv(out)
    flagged = f[f.flagged].row.to_numpy()
    prec = np.isin(flagged, flips).mean()
    print(f"flagged {len(flagged)}, precision {prec:.2f}")
    assert len(flagged) == 48, len(flagged)
    assert prec > 0.5, prec


if __name__ == "__main__":
    main()
