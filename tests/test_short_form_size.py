import numpy as np
import pandas as pd
import pytest

import short_form as S
import short_form_size as Z


def test_T1_corrected_interval_by_hand():
    # mean 0.02, variance 0.0001, n = 4, 2 folds: se = 0.01 * sqrt(1/4 + 1/1)
    d = .02 + np.array([-1, -1, 1, 1]) * .01 * np.sqrt(3 / 4)
    mean, low, high = Z.corrected_interval(d, folds=2)
    half = 3.182446 * .01 * np.sqrt(1.25)
    assert (mean, low, high) == pytest.approx((.02, .02 - half, .02 + half), abs=1e-6)


def test_T1_coverage():
    items = ["phq9_1_0", "gad7_1_0", "cape-p15_1_0", "beck_1_0", "rps_1_0", "erq_1_0"]
    assert Z.covers(items) == (True, False)
    assert Z.covers(items[1:] + ["suicidio_familiar", "tto_previo"]) == (False, True)


def test_T2_informative_items_are_enough():
    """15 informative columns among 40: the size holding them all beats a truncated one."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(1500, 40)), columns=[f"v{i}" for i in range(40)])
    lp = X.iloc[:, :15].sum(axis=1) * .6
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-lp))).astype(int).to_numpy()
    auc = Z.cross_validate(X, y, sizes=[5, 15, 20], folds=5, repeats=1).groupby("size")["AUC"].mean()
    assert auc[15] - auc[5] > .05
    assert abs(auc[20] - auc[15]) < .01


def test_T4_T8_reproducible_and_in_range(cohort):
    X, _, y, _ = cohort
    a, b = (Z.cross_validate(X, y, sizes=[15, 20], repeats=1) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    assert a[["AUC", "PR AUC"]].to_numpy().min() >= 0 and a[["AUC", "PR AUC"]].to_numpy().max() <= 1
    assert (a["used"] <= a["size"].where(a["size"] > 0, X.shape[1])).all()


def test_T6_design_follows_the_decision():
    assert list(Z.SIZES) == list(range(15, 31)) and (Z.FOLDS, Z.REPEATS) == (10, 10)
    assert S.N_ITEMS == 20
