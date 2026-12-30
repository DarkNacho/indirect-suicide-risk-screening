from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import final_form as F
import short_form as S


@pytest.fixture(scope="module")
def table(cohort):
    Xtr, _, y_tr, _ = cohort
    return F.scoring_table(Xtr, y_tr, F.final_items(Xtr, y_tr), F.answer_ranges(Xtr))[0]


def test_T1_points_and_cuts_by_hand():
    table = pd.DataFrame({"Column": ["a", "b"], "Points per unit": [4, -3],
                          "Zero-point answer": [0, 4]})
    X = pd.DataFrame({"a": [0, 3], "b": [4, 1]})
    assert F.total_points(X, table).tolist() == [0, 21]
    assert F.levels(np.array([1, 3, 6]), 5, 3).tolist() == [3, 2, 1]


def curve_with(intercept, slope):
    return SimpleNamespace(coef_=np.array([[slope]]), intercept_=np.array([intercept]))


def test_T1_cuts_in_points_are_the_first_total_that_reaches_the_probability(monkeypatch):
    monkeypatch.setattr(S, "derive_cutpoints", lambda y, p: (.80, .20))
    # logit(.80) = 1.386 -> (1.386 + 5) / .1 = 63.9; logit(.20) = -1.386 -> 36.1
    assert F.point_cuts(None, None, curve_with(-5, .1)) == (64, 37)


def test_T1_criteria_are_not_relaxed():
    with pytest.raises(ValueError, match="No cut-point"):
        F.point_cuts(np.array([1, 0, 1, 0]), np.array([.1, .2, .3, .4]), curve_with(-5, .1))


def test_T2_cuts_keep_their_meaning_with_a_known_truth():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.integers(0, 4, (20000, 4)).astype(float), columns=list("abcd"))
    logit = 1.2 * X.sum(axis=1) - 10
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-logit))).astype(int).to_numpy()
    items, ranges = list("abcd"), F.answer_ranges(X)
    points = F.total_points(X, F.scoring_table(X, y, items, ranges)[0])
    curve = F.points_to_probability(y, points)
    high, middle = F.point_cuts(y, F.out_of_fold_probability(X, y, items, ranges), curve)
    # the target is reached, and not by referring everyone: the next total falls short
    assert (points[y == 1] >= middle).mean() >= .90 and y[points >= high].mean() >= .80
    following = np.unique(points[points > middle])[0]
    assert (points[y == 1] >= following).mean() < .90


def test_T2_points_recover_known_weights():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.integers(0, 4, (60000, 3)).astype(float), columns=list("abc"))
    logit = 0.6 * X["a"] - 0.4 * X["b"] + 0.2 * X["c"] - 1
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-logit))).astype(int).to_numpy()
    out, _ = F.scoring_table(X, y, list("abc"), F.answer_ranges(X))
    assert out["Points per unit"].tolist() == [6, -4, 2]
    assert out["Zero-point answer"].tolist() == [0, 3, 0]


def test_T3_ranking_matches_the_published_one(cohort):
    Xtr, _, y_tr, _ = cohort
    published = [i for i in S.rank_items(Xtr, y_tr).index if i != F.OMITTED]
    assert F.ranked_items(Xtr, y_tr) == published


def test_T5_the_holdout_does_not_change_the_table(cohort, table):
    Xtr, _, y_tr, _ = cohort
    again, _ = F.scoring_table(Xtr.copy(), y_tr, F.final_items(Xtr, y_tr), F.answer_ranges(Xtr))
    pd.testing.assert_frame_equal(table, again)


def test_T6_D11_only_replaces_the_omitted_question(cohort):
    Xtr, _, y_tr, _ = cohort
    old, new = S.top_items(Xtr, y_tr), F.final_items(Xtr, y_tr)
    assert set(old) - set(new) == {"suicidio_familiar"}
    assert set(new) - set(old) == {"beck_18_0"} and len(new) == 20
    assert F.LOG_ODDS_PER_POINT == 0.1


def test_T8_points_are_whole_and_not_negative(cohort, table):
    Xtr, *_ = cohort
    points = F.total_points(Xtr, table)
    assert points.min() >= 0 and (points == np.rint(points)).all()


def test_T1_scoring_methods_agree_with_the_table():
    """The worked examples of the supplement are those of the scoring table."""
    import make_supplementary as M
    text = M.scoring_methods()
    assert "0.423/1.046 = 0.405" in text and "-0.331/1.158 = -0.285" in text
    assert "46 for the intermediate level and 72 for the high level" in text
