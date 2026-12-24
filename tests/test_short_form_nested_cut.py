import numpy as np
import pandas as pd
import pytest

import short_form as S
import short_form_nested_cut as N


@pytest.fixture(scope="module")
def main_analysis(cohort):
    Xtr, Xte, y_tr, _ = cohort
    items = S.top_items(Xtr, y_tr)
    return items, S.fit_and_predict(Xtr, y_tr, Xte, items)


def test_T3_fixed_items_reproduce_the_main_analysis(cohort, main_analysis):
    """Same folds as cross_val_predict. The scaler is refitted per fold here, so the
    probabilities may differ slightly, but the cut-points must be the published ones."""
    Xtr, _, y_tr, _ = cohort
    items, pred = main_analysis
    oof, _ = N.out_of_fold(Xtr, y_tr, lambda X, y: items)
    assert np.corrcoef(oof, pred["oof_train"])[0, 1] > .995
    assert S.derive_cutpoints(y_tr, oof) == pytest.approx(
        S.derive_cutpoints(y_tr, pred["oof_train"]), abs=.011)


def test_T3_fit_calibrated_matches_fit_and_predict(cohort, main_analysis):
    Xtr, Xte, y_tr, _ = cohort
    items, pred = main_analysis
    assert np.array_equal(S.fit_calibrated(Xtr, y_tr, Xte, items), pred["calibrated"])


def test_T5_items_never_see_their_held_out_fold():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    y = np.tile([0, 0, 1, 0], 50)
    seen = []
    p, chosen = N.out_of_fold(X, y, lambda Xf, yf: seen.append(set(Xf.index)) or list("ab"))
    assert np.isfinite(p).all() and len(chosen) == S.CV_FOLDS
    held = [set(X.index) - s for s in seen]
    assert set().union(*held) == set(X.index) and sum(map(len, held)) == len(X)


def test_T6_twenty_items_in_every_fold(cohort):
    _, chosen = N.out_of_fold(cohort[0], cohort[2], S.top_items)
    assert [len(set(c)) for c in chosen] == [S.N_ITEMS] * S.CV_FOLDS
