import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from blameworthy.cli import main
from blameworthy.detect import encode_table


def _table(n, seed, flip=0.0):
    x, y = make_classification(n, 6, n_informative=4, random_state=0, class_sep=4.0, flip_y=0.0)
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(x, columns=[f"f{i}" for i in range(6)])
    df["colour"] = rng.choice(["red", "blue", "green"], n)
    lab = np.where(y == 1, "yes", "no")
    flips = rng.choice(n, int(flip * n), replace=False)
    lab[flips] = np.where(lab[flips] == "yes", "no", "yes")
    df["label"] = lab
    return df, flips


@pytest.mark.parametrize("with_val", [False, True])
def test_flag_finds_injected_flips(tmp_path, with_val, capsys):
    full, _ = _table(900, 1)  # one draw: train and validation share a distribution
    df, val = full.iloc[:600].copy(), full.iloc[600:]
    rng = np.random.default_rng(3)
    flips = rng.choice(600, 60, replace=False)
    lab = df["label"].to_numpy().copy()
    lab[flips] = np.where(lab[flips] == "yes", "no", "yes")
    df["label"] = lab
    df.to_csv(tmp_path / "d.csv", index=False)
    args = ["flag", str(tmp_path / "d.csv"), "--label", "label", "--frac", "0.1"]
    args += ["--out", str(tmp_path / "f.csv")]
    if with_val:
        val.to_csv(tmp_path / "v.csv", index=False)
        args += ["--val", str(tmp_path / "v.csv")]
    assert main(args) == 0
    out = pd.read_csv(tmp_path / "f.csv")
    assert len(out) == 600 and {"suspicion", "flagged"} <= set(out.columns)
    assert out.suspicion.is_monotonic_decreasing
    precision = out[out.flagged].row.isin(flips).mean()
    assert precision > 0.5  # chance is 0.1


def test_encode_table_val_matches_train_columns():
    tr, _ = _table(100, 1)
    va = tr.iloc[:10].copy()
    va["colour"] = "red"  # fewer categories than train
    x, y, classes, state = encode_table(tr, "label")
    xv, yv, _, _ = encode_table(va, "label", classes=classes, like=state)
    assert xv.shape[1] == x.shape[1]
    assert np.allclose(xv[:, :6].numpy(), x[:10, :6].numpy())
    assert (yv == y[:10]).all()


def test_unknown_label_rejected():
    tr, _ = _table(50, 1)
    va = tr.iloc[:5].copy()
    va["label"] = "maybe"
    _, _, classes, state = encode_table(tr, "label")
    with pytest.raises(ValueError):
        encode_table(va, "label", classes=classes, like=state)


def test_encode_table_numeric_only_and_categorical_only():
    tr, _ = _table(40, 1)
    x, _, _, _ = encode_table(tr.drop(columns=["colour"]), "label")
    assert x.shape == (40, 6)
    x, _, _, _ = encode_table(tr[["colour", "label"]], "label")
    assert x.shape == (40, 3)
