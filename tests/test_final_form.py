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
    # from 5 upwards, 4 of 5 are cases (0.80); every case is at 1 or above
    y = np.array([0, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    assert F.point_cuts(y, np.arange(10)) == (5, 1)
    assert F.levels(np.array([1, 3, 6]), 5, 3).tolist() == [3, 2, 1]


def test_T1_criteria_are_not_relaxed():
    with pytest.raises(ValueError, match="no ordered cut-points"):
        F.point_cuts(np.array([1, 0, 1, 0]), np.array([0, 1, 2, 3]))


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
