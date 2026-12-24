import numpy as np
import pandas as pd
import pytest

import short_form as S
import unknown_answer_coding as U


def test_T1_separate_by_hand():
    X = pd.DataFrame({"a": [5., 6., 7.], "q": [0., 1., 2.]})
    out = U.separate(X, ["q"])
    assert list(out.columns) == ["a", "q=1", "q=2"]
    assert out[["q=1", "q=2"]].to_numpy().tolist() == [[0, 0], [1, 0], [0, 1]]


def test_T1_answer_table_by_hand():
    X = pd.DataFrame({U.QUESTION: [0., 0., 1., 2.]})
    t = U.answer_table(X, pd.Series([True, False, True, False])).set_index("Answer")
    assert t["n"].to_dict() == {"No": 2, "Yes": 1, "Don't know": 1}
    assert t["Share"].to_dict() == {"No": .5, "Yes": 1., "Don't know": 0.}
    with pytest.raises(ValueError):
        U.answer_table(pd.DataFrame({U.QUESTION: [4.]}), pd.Series([True]))


def test_T1_compare_selection_by_hand():
    t = U.compare_selection(["a", "b"], ["b", "c"]).set_index("Item")
    assert t["Rank as published"].fillna(0).tolist() == [1, 2, 0]
    assert t["Rank with indicators"].fillna(0).tolist() == [0, 1, 2]


def test_T2_finds_which_answer_carries_the_risk():
    """Only "don't know" raises the risk: the indicators must show it."""
    rng = np.random.default_rng(0)
    q = rng.integers(0, 3, 4000).astype(float)
    X = pd.DataFrame({"x": rng.normal(size=4000), U.QUESTION: q})
    y = (rng.random(4000) < 1 / (1 + np.exp(-(X["x"] + 1.5 * (q == 2) - 1)))).astype(int).to_numpy()
    coef = U.coefficients(U.separate(X, [U.QUESTION]), y)
    assert coef[f"{U.QUESTION}=2"] > .4 and abs(coef[f"{U.QUESTION}=1"]) < .1


def test_T4_T8_reproducible_and_in_range(cohort):
    X, _, y, _ = cohort
    designs = U.variants(X, list(S.top_items(X, y)))
    a, b = (U.cross_validate(designs, y, repeats=1) for _ in range(2))
    pd.testing.assert_frame_equal(a, b)
    assert a.to_numpy().min() >= 0 and a.to_numpy().max() <= 1


def test_T6_design_follows_the_decision(cohort):
    X, _, y, _ = cohort
    designs = U.variants(X, list(S.top_items(X, y)))
    assert (U.FOLDS, U.REPEATS) == (10, 10)
    assert [d.shape[1] for d in designs.values()] == [20, 21, 19]
