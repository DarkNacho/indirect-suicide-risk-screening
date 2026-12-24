"""Tests of the scripts recovered in decision D8."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, fbeta_score, recall_score, roc_auc_score

import case_explanations as E
import make_paper_tables as T
import model_comparison as M
import odds_ratios as O


def test_T3_bootstrap_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    score = np.round(rng.normal(y, 1.5), 1)          # rounded, so there are ties
    flag = (score > 0.5).astype(int)
    idx = M.bootstrap_indices(len(y), 50)
    got = M.bootstrap_metrics(y, flag, score, idx)
    for b, i in enumerate(idx):
        want = {"Recall": recall_score(y[i], flag[i]), "F2": fbeta_score(y[i], flag[i], beta=2),
                "AUC": roc_auc_score(y[i], score[i]), "PR AUC": average_precision_score(y[i], score[i])}
        for metric, value in want.items():
            assert got[metric][b] == pytest.approx(value, abs=1e-12)


def test_T2_paired_p_value_known_cases():
    assert M.two_sided_p(np.ones(100)) == 0
    assert M.two_sided_p(np.r_[np.ones(50), -np.ones(50)]) == 1


def test_T2_odds_ratio_recovers_a_known_effect():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4000, 1))
    y = (rng.random(4000) < 1 / (1 + np.exp(-0.8 * x[:, 0]))).astype(int)
    draws = O.bootstrap_coefficients(x, y, 30)
    assert draws.mean() == pytest.approx(0.8, abs=0.12)


def test_T1_changed_published_values_are_detected():
    cols = ["Coefficient", "Odds_Ratio", "OR_CI_95_low", "OR_CI_95_high"]
    a = pd.DataFrame(np.ones((3, 4)), columns=cols)
    assert O.largest_difference(a, a) == 0
    assert O.largest_difference(a, a + 0.1) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        O.largest_difference(a, a.iloc[:2])


def test_T1_profile_follows_the_registered_rule():
    train = pd.DataFrame({"phq9_1_0": [0, 1, 3], "rps_5_0": [0, 2, 4], "rps_6_0": [0, 2, 4],
                          "beck_2_0": [0, 0, 1], "tto_previo": [0, 1, 2]})
    assert E.build_profile(train).iloc[0].to_dict() == {
        "phq9_1_0": 3, "rps_5_0": 4, "rps_6_0": 0, "beck_2_0": 0, "tto_previo": 1}
    with pytest.raises(ValueError):
        E.build_profile(train.assign(phq9_1_0=[0, 1, 2]))


def test_T1_alert_level_boundaries():
    levels = [E.alert_level(p, 0.72, 0.14) for p in (0.72, 0.7199, 0.14, 0.1399)]
    assert [x[0] for x in levels] == ["1", "2", "2", "3"]


def test_T1_bars_keep_the_total():
    table = pd.read_csv(E.OUT)
    shown = E.bars(table)
    assert len(table) == 20 and len(shown) == 7
    assert shown["Contribution"].sum() == pytest.approx(table["Contribution"].sum())


def test_T1_contributions_add_up_to_the_prediction():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(2)
    Z = rng.normal(size=(300, 4))
    y = (Z[:, 0] - Z[:, 1] + rng.normal(size=300) > 0).astype(int)
    model = LogisticRegression().fit(Z, y)
    base, phi = E.contributions(model, Z, Z)
    np.testing.assert_allclose(base + phi.sum(axis=1), model.decision_function(Z), atol=1e-8)


def test_T8_reference_model_reproduces_the_published_row(cohort):
    Xtr, Xte, y_tr, y_te = cohort
    model = M.models(y_tr)[M.REFERENCE].fit(Xtr, y_tr)
    table, _ = M.evaluate({n: model for n in (M.REFERENCE, *M.CONTRASTS)}, Xte, y_te,
                          M.bootstrap_indices(len(y_te), 200))
    row = table.set_index("Model").loc[M.REFERENCE]
    assert (row["TP"], row["FP"]) == (74, 62)
    assert row["AUC"] == pytest.approx(0.915, abs=6e-4)


@pytest.mark.parametrize("name", sorted(T.TABLES))
def test_T1_paper_tables_are_well_formed(name):
    text = T.TABLES[name]()
    body = text.split(r"\midrule")[1].split(r"\bottomrule")[0]
    header = text.split(r"\toprule")[1].split(r"\midrule")[0]
    rows = [r for r in body.split(r"\\") if r.strip()]
    assert rows and all(r.count("&") == header.count("&") for r in rows)
    assert "nan" not in text.lower() and text.count("{") == text.count("}")


def test_T1_negative_numbers_use_a_minus_sign():
    assert T.num(-0.0239, 4) == "$-0.0239$" and T.num(0.5) == "0.500"
