"""The README quotes numbers; results/ holds the JSONs they came from.
If a re-run moves a number, this fails until the README is updated."""

import json
from functools import reduce
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def get(file, *path):
    d = json.loads((ROOT / "results" / f"{file}.json").read_text())
    return reduce(lambda x, k: x[k], path, d)


def _r(key):  # run-vs-run reliability of group truth
    return get("p2_lds_reliability", key, "run_vs_run_spearman_across_subsets", 0)


def _k(r):  # Spearman-Brown: retrains per subset for reliability 0.8
    return 4 * (1 - r) / r


# (phrase in README with {} placeholders, [(value, format spec)])
CLAIMS = [
    (
        "| init seed only (Spearman) | {} | {} |",
        [
            (get("p2_truth_reliability", "mnist_lr", "seed_only", "spearman", 0), ".2f"),
            (get("p2_truth_reliability", "mnist_mlp", "seed_only", "spearman", 0), ".2f"),
        ],
    ),
    (
        "| data order only (Spearman) | {} | {} |",
        [
            (get("p2_truth_reliability", "mnist_lr", "order_only", "spearman", 0), ".2f"),
            (get("p2_truth_reliability", "mnist_mlp", "order_only", "spearman", 0), ".2f"),
        ],
    ),
    (
        "| init and order (Pearson) | {} | {} |",
        [
            (get("p2_truth_reliability", "mnist_lr", "both", "pearson", 0), ".2f"),
            (get("p2_truth_reliability", "mnist_mlp", "both", "pearson", 0), ".3f"),
        ],
    ),
    (
        "themselves at Spearman {} (LR) and {} (MLP)",
        [
            (get("p2_lds_reliability", "mnist_lr", "run_vs_run_spearman_across_subsets", 0), ".2f"),
            (
                get("p2_lds_reliability", "mnist_mlp", "run_vs_run_spearman_across_subsets", 0),
                ".2f",
            ),
        ],
    ),
    (
        "sets of 50 half-data retrains agree at Spearman {}, about {} retrains per\nsubset",
        [(_r("cifar2_resnet9"), ".2f"), (_k(_r("cifar2_resnet9")), ".0f")],
    ),
    (
        "horizontal flips; {}%), they agree at {}, about {}.",
        [
            (
                100
                * get("p2_lds_reliability", "cifar2_resnet9_strong", "test_acc_mean_over_subsets"),
                ".0f",
            ),
            (_r("cifar2_resnet9_strong"), ".2f"),
            (_k(_r("cifar2_resnet9_strong")), ".0f"),
        ],
    ),
    (
        "ours match dattri's at\n{} (their recipe) and {} (ours)",
        [
            (
                get("p2_lds_reliability", "cifar2_resnet9", "ours_vs_dattri_release_spearman", 0),
                ".2f",
            ),
            (
                get(
                    "p2_lds_reliability",
                    "cifar2_resnet9_strong",
                    "ours_vs_dattri_release_spearman",
                    0,
                ),
                ".2f",
            ),
        ],
    ),
    (
        "| influence function (exact) | {} | {} | {} | {} |",
        [
            (get("p1_table_mnist_lr", "methods", "if_exact-1", m, 0), ".2f")
            for m in ("lds", "loo_pearson", "loo_spearman", "top10")
        ],
    ),
    (
        "| TRAK-50 | {} | {} | {} | {} |",
        [
            (get("p1_table_mnist_lr", "methods", "trak-50", m, 0), ".2f")
            for m in ("lds", "loo_pearson", "loo_spearman", "top10")
        ],
    ),
    (
        "| TracIn | {} | {} | {} | {} |",
        [
            (get("p1_table_mnist_lr", "methods", "tracin-1", m, 0), ".2f")
            for m in ("lds", "loo_pearson", "loo_spearman", "top10")
        ],
    ),
    (
        "| TRAK-10 | {} | -0.00 | {} |",
        [
            (get("p1_table_mnist_mlp", "methods", "trak-10", "lds", 0), ".2f"),
            (get("p1_table_mnist_mlp", "methods", "trak-10", "top10", 0), ".2f"),
        ],
    ),
    (
        "(noise ceiling {}), the best method reaches",
        [(get("p1_table_mnist_mlp", "lds_noise_ceiling"), ".2f")],
    ),
    (
        "Split-conformal intervals, calibrated against\ntruth runs, cover {}%",
        [(100 * get("p2_coverage", "levels", "0.90", "conformal_coverage_heldout"), ".0f")],
    ),
    (
        "cover a fresh exact-LOO run\n**{}%**",
        [(100 * get("p2_coverage", "levels", "0.90", "naive_coverage_heldout"), ".0f")],
    ),
    (
        "so it was re-tested on five fresh ones: +{} pp (s.e. {}, 4/5)",
        [
            (100 * get("p3_adult_confirm", "injected_10pct", "si+val", "gain_vs_random", 0), ".2f"),
            (100 * get("p3_adult_confirm", "injected_10pct", "si+val", "gain_vs_random", 1), ".2f"),
        ],
    ),
    (
        "picks sit at the {}th\npercentile of the 10-run averaged LOO effect, TRAK's at the {}th",
        [
            (100 * get("p1_disagreement", "top10_disputes_truth_percentile", "only_if", 0), ".0f"),
            (
                100 * get("p1_disagreement", "top10_disputes_truth_percentile", "only_trak50", 0),
                ".0f",
            ),
        ],
    ),
    (
        "(self-influence +{} → +{} pp over\n  random removal; the oracle gets +{})",
        [
            (100 * get("p3_retrain_mnist_mlp_uniform", k, "gain_vs_random", 0), ".1f")
            for k in ("self_influence_1run", "self_influence_avg10", "oracle")
        ],
    ),
    (
        "| Spearman vs truth, noisy labels | {} | {} |",
        [
            (get("p3_noisy_truth", "noisy/if_exact", "all", 0), ".2f"),
            (get("p3_noisy_truth", "noisy/trak", "all", 0), ".2f"),
        ],
    ),
    (
        "| … on the flipped examples only | {} | {} |",
        [
            (get("p3_noisy_truth", "noisy/if_exact", "flipped_rows", 0), ".2f"),
            (get("p3_noisy_truth", "noisy/trak", "flipped_rows", 0), ".2f"),
        ],
    ),
    (
        "| truly most-harmful 10 per test point, recovered | {} | {} |",
        [
            (get("p3_noisy_truth", "noisy/if_exact", "harmful_bottom10_overlap"), ".2f"),
            (get("p3_noisy_truth", "noisy/trak", "harmful_bottom10_overlap"), ".2f"),
        ],
    ),
    (
        "(exact IF LOO Spearman: [{}, {}] instead of\n  [{}, {}])",
        [
            (get("p1_ci_2way", "if_exact-1", "spearman", "two_way", 1, 0), ".3f"),
            (get("p1_ci_2way", "if_exact-1", "spearman", "two_way", 1, 1), ".3f"),
            (get("p1_ci_2way", "if_exact-1", "spearman", "one_way", 1, 0), ".3f"),
            (get("p1_ci_2way", "if_exact-1", "spearman", "one_way", 1, 1), ".3f"),
        ],
    ),
    (
        "the default flags 8% of rows at precision {}, recall {}.",
        [
            (get("p4_cli_check", "default", "precision"), ".2f"),
            (get("p4_cli_check", "default", "recall"), ".2f"),
        ],
    ),
    (
        "it finds flips at {} precision (chance 0.10)",
        [(get("p4_cli_check", "noisy_validation_prec_at_500", "val_harm_noisy"), ".2f")],
    ),
    (
        "group truth itself is least reliable ({} vs {})",
        [
            (get("p1_strata_mnist_mlp", "truth_reliability_by_quintile", 4), ".2f"),
            (get("p1_strata_mnist_mlp", "truth_reliability_by_quintile", 0), ".2f"),
        ],
    ),
    (
        "intervals {}% narrower than a no-attribution baseline",
        [(100 * get("p2_group_coverage", "mnist_lr", "width_reduction_at_90"), ".0f")],
    ),
    (
        "cover {}/{}/{}% at nominal\n80/90/95",
        [
            (
                100 * get("p2_group_coverage", "mnist_lr", "if_exact-1", lv)["coverage_fresh_runs"],
                ".0f",
            )
            for lv in ("0.80", "0.90", "0.95")
        ],
    ),
    (
        "agrees with itself run to run at Pearson {}",
        [(get("p3_adult_mlp", "truth_reliability_run_vs_run", "pearson", 0), ".2f")],
    ),
    (
        "(Jaccard {}): averaging 10\n  runs moves training-loss precision from {} to {}",
        [
            (
                get(
                    "p3_adult_mlp", "injected_10pct_flip43", "train_loss_topk_jaccard_between_runs"
                ),
                ".2f",
            ),
            (get("p3_adult_mlp", "injected_10pct_flip43", "train_loss_1run", "precision"), ".2f"),
            (get("p3_adult_mlp", "injected_10pct_flip43", "train_loss_avg10", "precision"), ".2f"),
        ],
    ),
]

CLAIMS.append(
    (
        "self-influence + validation harm (p = {}) and validation harm alone\n  (+{}, p = {})",
        [
            (get("p3_holm", "si+val", "p_holm"), ".3f"),
            (get("p3_holm", "val_harm", "gain_pp"), ".2f"),
            (get("p3_holm", "val_harm", "p_holm"), ".3f"),
        ],
    )
)
CLAIMS.append(("just misses (p = {})", [(get("p3_holm", "oof+val", "p_holm"), ".3f")]))
_m = get("p4_retrieval", "mean_over_seeds")
CLAIMS.append(
    (
        "AUROC {},\n{}% of the corrupted pairs in the top 8% (cleanlab: {}, {}%)",
        [
            (_m["oof"]["auroc"], ".2f"),
            (100 * _m["oof"]["recall"], ".0f"),
            (_m["cleanlab"]["auroc"], ".2f"),
            (100 * _m["cleanlab"]["recall"], ".0f"),
        ],
    )
)
CLAIMS.append(
    (
        "is {} with clean\nlabels and {} with noisy ones, removing exactly the corrupted pairs"
        " gains\n{}, and removing the flagged 8% *costs* {}",
        [
            (_m["ndcg_clean_labels"], ".3f"),
            (_m["ndcg_noisy"], ".3f"),
            (_m["ndcg_drop_flips"] - _m["ndcg_noisy"], ".3f"),
            (_m["ndcg_noisy"] - _m["oof"]["ndcg_after_drop"], ".3f"),
        ],
    )
)
_rm = get("p4_resnet9_methods", "methods")
CLAIMS.append(
    (
        "(two runs averaged: reliability\n{}, so a perfect method would reach about {})",
        [
            (get("p4_resnet9_methods", "truth_reliability_2run"), ".2f"),
            (get("p4_resnet9_methods", "lds_noise_ceiling"), ".2f"),
        ],
    )
)
CLAIMS.append(
    (
        "gets LDS {} from one model and {} averaged over five",
        [(_rm["lastlayer_if-1"]["lds"][0], ".2f"), (_rm["lastlayer_if-5"]["lds"][0], ".2f")],
    )
)
CLAIMS.append(
    (
        "the same scores read {} and {}",
        [
            (_rm["lastlayer_if-1"]["lds_vs_dattri_release"][0], ".2f"),
            (_rm["lastlayer_if-5"]["lds_vs_dattri_release"][0], ".2f"),
        ],
    )
)
CLAIMS.append(
    (
        "(gradient {}, similarity {})",
        [
            (_rm["lastlayer_grad-1"]["lds_vs_dattri_release"][0], ".2f"),
            (_rm["feature_sim-1"]["lds_vs_dattri_release"][0], ".2f"),
        ],
    )
)
for _t in ("adult", "bank-marketing", "spambase", "credit-g", "segment", "letter"):
    _b = get("p4_cli_bench", _t)
    CLAIMS.append(
        (
            f"| {_t} | {_b['n_train']} | {_b['n_classes']} | {{}} / {{}} | {{}} / {{}} | {{}} |",
            [
                (_b["oof"]["auroc"], ".3f"),
                (_b["cleanlab"]["auroc"], ".3f"),
                (100 * _b["oof"]["gain"], "+.2f"),
                (100 * _b["cleanlab"]["gain"], "+.2f"),
                (100 * _b["oracle_gain"], "+.2f"),
            ],
        )
    )


def _norm(s):
    return " ".join(s.replace("\u2212", "-").split())


@pytest.mark.parametrize("template,values", CLAIMS, ids=[c[0][:40] for c in CLAIMS])
def test_readme_quotes_results(template, values):
    phrase = template.format(*(format(v, spec) for v, spec in values))
    assert _norm(phrase) in _norm(README), phrase
