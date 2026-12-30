import numpy as np
import pandas as pd
import pytest
from joblib import Parallel, delayed
from sklearn.metrics import roc_curve

import _cohort as C
import school_validation as V
from conftest import ROOT


def test_T1_rates_by_hand():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([.9, .3, .8, .2, .1, .05])
    assert V.specificity_at(y, p, .5) == 1
    assert V.specificity_at(y, p, .9) == pytest.approx(3 / 4)
    assert V.sensitivity_at(y, p, 1 / 3) == pytest.approx(1 / 2)
    # 2 true and 1 false positive of 6 at 0.25
    assert V.net_benefit(y, p, .25) == pytest.approx(2 / 6 - 1 / 6 * .25 / .75)
    assert V.jaccard([["a", "b"], ["b", "c"]]) == pytest.approx(1 / 3)


def test_T1_ties_are_shared_out():
    assert V.refer_share(np.array([.9, .5, .5, .1]), .5).tolist() == [1, .5, .5, 0]


def test_T3_specificity_matches_the_roc_curve():
    rng = np.random.default_rng(5)
    y = (rng.random(3000) < .2).astype(int)
    p = np.round(y * .7 + rng.normal(0, 1, y.size), 2)
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    for s in V.FIXED_SENSITIVITY:
        assert V.specificity_at(y, p, s) == pytest.approx(1 - fpr[tpr >= s - 1e-9][0])


def test_T2_identical_models_show_no_difference():
    rng = np.random.default_rng(2)
    y, groups = (rng.random(900) < .3).astype(int), np.repeat(np.arange(9), 100)
    d = {"raw": rng.random(900) + .4 * y}
    preds = {"a": d, "b": {"raw": d["raw"].copy()}, "c": {"raw": rng.random(900)}}
    draws = V.draw(y, preds, V.removal, V.school_resamples(groups, 60), jobs=1)
    out = V.differences(y, preds, V.removal, draws, "a", ["b", "c"], "x").set_index(["x", "Metric"])
    assert out.loc[("b", "AUC"), "Difference"] == 0 and not out.loc[("b", "AUC"), "Excludes 0"]
    assert out.loc[("c", "AUC"), "CI95 low"] > 0


def test_T8_resamples_take_whole_schools():
    groups = np.repeat(["a", "b", "c"], [2, 3, 4])
    for idx in V.school_resamples(groups, 20):
        counts = pd.Series(idx).value_counts()
        assert all(counts.reindex(np.flatnonzero(groups == g), fill_value=0).nunique() == 1
                   for g in "abc")


def test_T5_the_school_left_out_does_not_change_what_is_fitted(cohort):
    X, y, _, clusters = C.load_cohort(ROOT / "datos.csv")
    y, groups = y.astype(int).to_numpy(), clusters.to_numpy()
    school = sorted(set(groups))[0]
    held = groups == school
    changed, y2 = X.copy(), y.copy()
    changed.loc[held] = changed.loc[held].to_numpy()[::-1]
    y2[held] = 1 - y2[held]
    (a, fa), (b, fb) = Parallel(n_jobs=2)(delayed(V.one_school)(*data, groups, school)
                                          for data in [(X, y), (changed, y2)])
    assert fa == fb
    assert np.allclose(a[V.FORM]["raw"], b[V.FORM]["raw"][::-1])
    assert "suicidio_familiar" not in fa["items"] and len(fa["items"]) == 20


def test_T6_D12_settings():
    assert len(V.C_GRID) == 13 and V.C_GRID[0] == pytest.approx(.01) and V.C_GRID[-1] == 1
    assert (V.INNER_FOLDS, V.CLIP, V.MIN_CASES) == (5, .001, 50)
    assert V.FIXED_SENSITIVITY == (.85, .90, .95) and V.FIXED_REFERRAL == (.2, .3, .4)
    assert V.NET_BENEFIT_TESTED == (.10, .15, .20, .30) and len(V.PRIMARY) == 2


def test_T1_undefined_calibration_index_is_reported_as_an_error():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    out = V.calibration_index(y, {"calibrated": np.array([0.] * 7 + [.7, .8, .9])})
    assert out["status"] == "error" and "tied" in out["Reason"] and np.isnan(out["Estimate"])


def test_T1_items_of_the_final_form_never_chosen_are_shown():
    """Table S17 lists every item of the final index, with 0 if no round chose it."""
    import make_supplementary as M
    table = M.fold_items_table()
    table = "\n".join(table) if isinstance(table, list) else str(table)
    assert "SPSI-R, 6 & 0 & Yes" in table
    assert "BHS, 14 & 0 & Yes" in table
    assert table.count("& Yes") == 20
