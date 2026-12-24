import numpy as np
import pandas as pd
import pytest

import short_form as S
import short_form_comparison as M
from conftest import ROOT


@pytest.fixture(scope="module")
def predictions(cohort):
    Xtr, Xte, y_tr, _ = cohort
    return M.predict_all(Xtr, y_tr, Xte)


def test_T1_performance_by_hand():
    y = np.array([1, 1, 0, 0, 0])
    m = M.performance(y, np.array([.9, .4, .5, .2, .1]),
                      np.array([True, False, True, False, False]))
    assert m["AUC"] == pytest.approx(5 / 6)
    assert (m["Sensitivity"], m["Specificity"]) == pytest.approx((1 / 2, 2 / 3))
    assert m["Share flagged"] == pytest.approx(2 / 5)


def test_T2_paired_differences_recover_known_truth():
    rng = np.random.default_rng(3)
    y = (rng.random(2000) < .3).astype(int)
    good = y + rng.normal(0, .8, y.size)
    worse = good + rng.normal(0, 1.5, y.size)
    names = list(M.ALTERNATIVES)
    preds = {M.SHORT_FORM: (20, good, good > .5), names[0]: (1, good.copy(), good > .5),
             names[1]: (1, worse, worse > .5)}
    _, diff = M.compare(y, preds, M.paired_bootstrap(y, preds, n_boot=200))
    auc = diff[diff["Metric"] == "AUC"].set_index("Short form minus")
    same, lower = auc.loc[names[0]], auc.loc[names[1]]
    assert (same[["Difference", "CI95 low", "CI95 high"]] == 0).all() and not same["Excludes 0"]
    assert lower["CI95 low"] > 0 and lower["Excludes 0"]


def test_T3_alternatives_match_published_auc(cohort, predictions):
    y_te = cohort[3]
    totals = pd.read_csv(ROOT / "results/P1E9_scale_totals.csv")["AUC"]
    published = {
        "PHQ-8 + GAD-7, items":
            pd.read_csv(ROOT / "results/P1E2_criterion_sensitivity.csv")["AUC"].iloc[3],
        "BHS, total": totals.iloc[1],
        "PHQ-8 + GAD-7 + BHS, totals": totals.iloc[2],
        "Seven scales, totals": totals.iloc[3]}
    for name, auc in published.items():
        _, p, flag = predictions[name]
        assert M.performance(y_te, p, flag)["AUC"] == pytest.approx(auc, abs=1e-6), name


def test_T5_cuts_do_not_use_the_holdout(cohort):
    Xtr, Xte, y_tr, _ = cohort
    half = M.predict_all(Xtr, y_tr, Xte.iloc[:200])
    full = M.predict_all(Xtr, y_tr, Xte)
    for name in full:
        assert np.array_equal(half[name][2], full[name][2][:200]), name


def test_T6_contrasts_follow_the_decision(predictions):
    primary = [n for n, a in M.ALTERNATIVES.items() if a[2] == "primary"]
    assert primary == ["PHQ-8 + GAD-7, items", "PHQ-8 + GAD-7 + BHS, totals"]
    assert [v[0] for v in predictions.values()] == [20, 15, 35, 15, 20, 99]


def test_T8_paired_draws_are_reproducible(cohort, predictions):
    y_te = cohort[3]
    a, b = (M.paired_bootstrap(y_te, predictions, n_boot=10) for _ in range(2))
    for name in predictions:
        pd.testing.assert_frame_equal(a[name], b[name])
        assert a[name].to_numpy().min() >= 0 and a[name].to_numpy().max() <= 1
