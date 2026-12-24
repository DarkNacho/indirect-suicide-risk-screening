import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, roc_auc_score

import short_form as S
from conftest import ROOT


@pytest.fixture(scope="module")
def predictions(cohort):
    Xtr, Xte, y_tr, _ = cohort
    return S.fit_and_predict(Xtr, y_tr, Xte, S.top_items(Xtr, y_tr))


def test_T1_tier_metrics_by_hand():
    y = np.array([1, 1, 0, 1, 0, 0, 0, 1])
    p = np.array([.9, .8, .8, .5, .4, .3, .1, .1])
    m = S.tier_metrics(y, p, .8, .3)          # tiers: 3 (2 cases), 3 (1 case), 2 (1 case)
    assert m["Tier 1 precision"] == pytest.approx(2 / 3)
    assert m["Tier 1 recall"] == pytest.approx(2 / 4)
    assert m["Tier 1 NNS"] == pytest.approx(3 / 2)
    assert m["Tier 2 precision"] == pytest.approx(1 / 3)
    assert m["Tier 3 case rate"] == pytest.approx(1 / 2)
    assert m["Tiers 1+2 recall"] == pytest.approx(3 / 4)
    assert m["Tiers 1+2 NNS"] == pytest.approx(6 / 3)
    assert [c[1:] for c in S.tier_counts(y, p, .8, .3)] == [(3, 2), (3, 1), (2, 1)]


def test_T1_cutpoints_by_hand():
    y = np.array([1] + [1] * 4 + [1] * 5 + [0] * 16 + [0] * 4)
    p = np.array([.055] + [.255] * 4 + [.805] * 5 + [.055] * 16 + [.255] * 4)
    # precision: 10/30, then 9/13 from 0.06, then 5/5 from 0.26; recall is 9/10 up to 0.25
    assert S.derive_cutpoints(y, p) == pytest.approx((.26, .25))


def test_T1_unordered_tiers_are_rejected():
    y = np.array([0] * 10 + [1] * 10)
    p = np.array([.105] * 9 + [.705] + [.305] + [.605] * 5 + [.905] * 4)
    with pytest.raises(ValueError, match="not ordered"):
        S.derive_cutpoints(y, p)


def test_T1_cutpoints_are_not_relaxed():
    y = np.array([0, 0, 0, 1])
    with pytest.raises(ValueError, match="not relaxed"):
        S.derive_cutpoints(y, np.full(4, .5))


def test_T1_smoothing_with_a_tied_group():
    p = np.r_[np.zeros(40), np.linspace(.1, .9, 60)]
    y = np.r_[np.zeros(40, int), (np.arange(60) % 2)]
    assert np.all(S.smoothed_calibration(y, p)[:40] == 0)
    y[0] = 1
    with pytest.raises(ValueError, match="mixed outcomes"):
        S.smoothed_calibration(y, p)


def test_T2_calibration_recovers_known_truth():
    rng = np.random.default_rng(0)
    lp = rng.normal(-1, 1.5, 200_000)
    y = (rng.random(lp.size) < 1 / (1 + np.exp(-lp))).astype(int)
    good = S.calibration_metrics(y[:20_000], 1 / (1 + np.exp(-lp[:20_000])))
    assert good["Intercept"] == pytest.approx(0, abs=.07)
    assert good["Slope"] == pytest.approx(1, abs=.07)
    assert good["ICI"] < .02
    # predictions distorted as logit = 2 * truth + 1  ->  slope 0.5, intercept -0.5
    bad = S.calibration_metrics(y[:20_000], 1 / (1 + np.exp(-(2 * lp[:20_000] + 1))))
    assert bad["Slope"] == pytest.approx(.5, abs=.05)
    assert bad["Intercept"] == pytest.approx(-.5, abs=.07)


def test_T3_matches_the_original_20_item_model(cohort, predictions):
    """Reference: row n_features = 20 of the original notebook's step-down benchmark."""
    y_te = cohort[3]
    tn, fp, fn, tp = confusion_matrix(y_te, predictions["raw"] >= .5).ravel()
    assert (tp, fp, fn, tn) == (72, 66, 16, 308)
    assert roc_auc_score(y_te, predictions["raw"]) == pytest.approx(.9104581915410792, abs=1e-6)


def test_T3_same_procedure_as_the_108_feature_model(cohort):
    """With every column, the functions must return the published P1-E7 and P1-E10 figures."""
    Xtr, Xte, y_tr, y_te = cohort
    pred = S.fit_and_predict(Xtr, y_tr, Xte, list(Xtr.columns))
    ref = pd.read_csv(ROOT / "results/P1E7_calibration_advanced.csv")
    for key, row in [("raw", 0), ("calibrated", 1)]:
        got = S.calibration_metrics(y_te, pred[key])
        expected = ref.iloc[row, 1:].to_numpy(dtype=float)
        assert list(got.values()) == pytest.approx(expected, abs=1e-6)
    t1, t2 = S.derive_cutpoints(y_tr, pred["oof_train"])
    assert (round(t1, 2), round(t2, 2)) == (.78, .15)
    ref = pd.read_csv(ROOT / "results/P1E10_triage_thresholds.csv")
    counts = S.tier_counts(y_te, pred["calibrated"], t1, t2)
    assert [c[1:] for c in counts] == list(zip(ref["n"], ref["True cases"]))


def test_T4_same_result_in_two_processes(cohort):
    code = ("import sys; sys.path.insert(0, 'src')\n"
            "import json, _cohort as C, short_form as S\n"
            "X, y, s, c = C.load_cohort(); a, b, ya, yb, *_ = C.split(X, y, s, c)\n"
            "ya, yb = ya.astype(int).to_numpy(), yb.astype(int).to_numpy()\n"
            "items = S.top_items(a, ya); p = S.fit_and_predict(a, ya, b, items)\n"
            "ci = S.bootstrap_ci(yb, p['calibrated'], S.model_metrics, n_boot=20)\n"
            "print(json.dumps([items, p['calibrated'].tolist(), p['oof_train'].tolist(), ci]))")
    out = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, text=True,
                          capture_output=True, env={**os.environ, "PYTHONHASHSEED": s}).stdout
           for s in ("1", "2")]
    assert json.loads(out[0]) and out[0] == out[1]


def test_T5_holdout_does_not_affect_items_or_cutpoints(cohort, predictions):
    Xtr, Xte, y_tr, _ = cohort
    items = S.top_items(Xtr, y_tr)
    noise = pd.DataFrame(np.random.default_rng(1).normal(size=Xte.shape),
                         index=Xte.index, columns=Xte.columns)
    altered = S.fit_and_predict(Xtr, y_tr, noise, items)
    assert np.array_equal(altered["oof_train"], predictions["oof_train"])
    assert not np.array_equal(altered["calibrated"], predictions["calibrated"])


def test_T6_prespecified_values_and_coverage(cohort):
    assert (S.N_ITEMS, S.CV_FOLDS, S.TIER1_MIN_PRECISION, S.TIER2_MIN_RECALL) == (20, 5, .80, .90)
    items = S.top_items(cohort[0], cohort[2])
    assert len(set(items)) == 20
    for prefix in ("phq", "gad", "cape", "beck", "rps", "erq"):
        assert any(i.startswith(prefix) for i in items), prefix
    assert {"suicidio_familiar", "tto_previo"} <= set(items)


def test_T8_invariants(cohort, predictions):
    y_te = cohort[3]
    for p in predictions.values():
        assert np.all((p >= 0) & (p <= 1))
    t1, t2 = S.derive_cutpoints(cohort[2], predictions["oof_train"])
    counts = S.tier_counts(y_te, predictions["calibrated"], t1, t2)
    assert sum(c[1] for c in counts) == 462 and sum(c[2] for c in counts) == 88
