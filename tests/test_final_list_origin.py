"""Tests of the origin of the final list (decision D20)."""
import pandas as pd
import pytest

import final_form as F
import final_list_origin as O


def test_T1_usual_items_are_those_of_more_than_half_of_the_rounds():
    rounds = pd.DataFrame({"Column": ["x", "y", "z"], "Schools left out": [11, 10, 21]})
    assert O.usual_items(rounds) == ["x", "z"]


@pytest.mark.parametrize("b, c, d, expected", [
    (17, 17, 20, "either factor is enough"), (17, 16, 20, "regularisation"),
    (16, 17, 20, "participants"), (16, 16, 17, "both factors are needed"),
    (16, 16, 16, "not explained")])
def test_T6_reading_of_D20(b, c, d, expected):
    assert O.reading({"b": b, "c": c, "d": d}) == expected


def test_T3_list_a_is_the_final_one(cohort):
    Xtr, _, ytr, _ = cohort
    items, table = O.one_list(Xtr, ytr, O.FINAL_C)
    assert items == F.final_items(Xtr, ytr)
    assert table.loc[items, "Position"].tolist() == list(range(1, 21))
