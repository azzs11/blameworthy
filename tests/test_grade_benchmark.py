"""`blameworthy grade`: reference numbers stay in sync with results/, and the
grader gives truth a perfect score and noise a zero."""

import json
from pathlib import Path

import numpy as np
import pytest

from blameworthy import grade
from blameworthy.cli import main

RESULTS = Path(__file__).resolve().parents[1] / "results"
NAMES = {
    "influence function (exact)": "if_exact-1",
    "TRAK-50": "trak-50",
    "TRAK-10": "trak-10",
    "TracIn": "tracin-1",
}


@pytest.mark.parametrize("setting", ["mnist_lr", "mnist_mlp"])
def test_reference_matches_results(setting):
    table = json.loads((RESULTS / f"p1_table_{setting}.json").read_text())
    for name, ref in grade.REFERENCE[setting].items():
        for metric, value in ref.items():
            assert table["methods"][NAMES[name]][metric][0] == value, (name, metric)
    assert grade.CEILING[setting]["lds"] == table["lds_noise_ceiling"]


def test_loo_ceiling_matches_truth_reliability():
    rel = json.loads((RESULTS / "p2_truth_reliability.json").read_text())
    r = rel["mnist_lr"]["both"]["spearman"][0]
    assert grade.CEILING["mnist_lr"]["loo_spearman"] == round(np.sqrt(r), 2)


def test_wrong_shape_rejected():
    with pytest.raises(ValueError, match="train x test"):
        grade.grade_against_benchmark(np.zeros((500, 5000)), "mnist_lr")


@pytest.mark.data
def test_truth_scores_perfect_and_noise_scores_zero(tmp_path, capsys):
    from blameworthy.benchmark import load_targets

    t = load_targets("mnist_lr")
    perfect = grade.grade_against_benchmark(t.loo_targets.numpy(), "mnist_lr")
    assert perfect["loo_spearman"][0] == 1.0
    assert perfect["top10"][0] == 1.0
    noise = np.random.default_rng(0).standard_normal((5000, 500))
    np.save(tmp_path / "noise.npy", noise)
    assert main(["grade", str(tmp_path / "noise.npy"), "--json"]) == 0
    res = json.loads(capsys.readouterr().out)["yours"]
    for m in ("lds", "loo_spearman", "top10"):
        lo, hi = res[m][1]
        assert lo < 0.02 and hi > -0.02, (m, res[m])
