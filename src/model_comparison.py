"""
Comparison of the six algorithms on the 108 variables (decision D8).

Hyperparameters are read from results/best_hyperparameters.json; the Bayesian search that
produced them is not repeated here. Point estimates come from the hold-out, intervals from
10,000 bootstrap resamples shared by all models, and the cross-validation uses the training
partition only.

Usage (from the repository root):  python src/model_comparison.py
"""

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, fbeta_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import _cohort as C
from _audit import Run

SCRIPT = "src/model_comparison.py"
PARAMS = "results/best_hyperparameters.json"
INPUTS = ["datos.csv", "src/_cohort.py", PARAMS]
OUT_HOLDOUT = "results/M1_model_comparison.csv"
OUT_TESTS = "results/M1_paired_tests.csv"
OUT_CV = "results/M1_cross_validation.csv"
N_BOOT = 10_000
REFERENCE = "Logistic Regression"
CONTRASTS = ("SVM", "Random Forest")          # the two models with a higher F2


def models(y_train):
    with open(PARAMS, encoding="utf-8") as handle:
        p = json.load(handle)
    seed = {"random_state": C.RANDOM_STATE}
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    assert p[REFERENCE]["C"] == C.L1_PARAMS["C"]
    estimators = {
        "SVM": SVC(class_weight="balanced", **seed, **p["SVM"]),
        "Random Forest": RandomForestClassifier(class_weight="balanced", **seed, **p["Random Forest"]),
        REFERENCE: LogisticRegression(**C.L1_PARAMS),
        "XGBoost": XGBClassifier(eval_metric="logloss", scale_pos_weight=ratio, **seed, **p["XGBoost"]),
        "KNN": KNeighborsClassifier(**p["KNN"]),
        "Gradient Boosting": GradientBoostingClassifier(**seed, **p["Gradient Boosting"]),
    }
    return {name: make_pipeline(StandardScaler(), est) for name, est in estimators.items()}


def scores(model, X):
    """Continuous score; the SVM ranks by its margin, which needs no probability model."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def bootstrap_indices(n, n_boot=N_BOOT, seed=C.RANDOM_STATE):
    rng = np.random.RandomState(seed)
    return np.array([rng.choice(n, size=n, replace=True) for _ in range(n_boot)])


def bootstrap_metrics(y, flag, score, idx):
    """Recall, F2, AUC and PR AUC of every resample, computed from resampling counts."""
    n = len(y)
    w = np.array([np.bincount(row, minlength=n) for row in idx], dtype=float)
    pos, tp, flagged = w @ (y == 1), w @ ((y == 1) & (flag == 1)), w @ (flag == 1)
    # cumulative counts at each distinct threshold, from the highest score down
    order = np.argsort(-score, kind="stable")
    last = np.append(np.flatnonzero(np.diff(score[order])), n - 1)
    ctp = np.cumsum(w[:, order] * (y[order] == 1), axis=1)[:, last]
    cfp = np.cumsum(w[:, order] * (y[order] == 0), axis=1)[:, last]
    dtp, dfp = np.diff(ctp, prepend=0), np.diff(cfp, prepend=0)
    auc = (dfp * (ctp - dtp / 2)).sum(axis=1) / (pos * (n - pos))
    seen = ctp + cfp
    precision = np.divide(ctp, seen, out=np.zeros_like(ctp), where=seen > 0)
    return {"Recall": tp / pos, "F2": 5 * tp / (4 * pos + flagged), "AUC": auc,
            "PR AUC": (dtp * precision).sum(axis=1) / pos}


def two_sided_p(differences):
    return min(1.0, 2 * min((differences <= 0).mean(), (differences > 0).mean()))


def evaluate(fitted, X, y, idx):
    rows, draws = [], {}
    for name, model in fitted.items():
        flag, score = np.asarray(model.predict(X)).astype(int), scores(model, X)
        draws[name] = bootstrap_metrics(y, flag, score, idx)
        point = {"Recall": recall_score(y, flag), "F2": fbeta_score(y, flag, beta=2),
                 "AUC": roc_auc_score(y, score), "PR AUC": average_precision_score(y, score)}
        row = {"Model": name, "Precision": precision_score(y, flag)}
        for metric, value in point.items():
            low, high = np.percentile(draws[name][metric], [2.5, 97.5])
            row |= {metric: value, f"{metric} CI95 low": low, f"{metric} CI95 high": high}
        rows.append(row | {"TP": int(((flag == 1) & (y == 1)).sum()),
                           "FP": int(((flag == 1) & (y == 0)).sum())})
    tests = [{"Contrast": f"{name} minus {REFERENCE}", "Metric": "F2",
              "p": two_sided_p(draws[name]["F2"] - draws[REFERENCE]["F2"]),
              "Bonferroni alpha": 0.05 / len(CONTRASTS)} for name in CONTRASTS]
    table = pd.DataFrame(rows).sort_values("F2", ascending=False, ignore_index=True)
    return table, pd.DataFrame(tests)


def cross_validation(pipelines, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.RANDOM_STATE)
    metrics = {"Recall": "recall", "F2": make_scorer(fbeta_score, beta=2), "PR AUC": "average_precision"}
    rows = []
    for name, pipe in pipelines.items():
        s = cross_validate(pipe, X, y, cv=cv, scoring=metrics, n_jobs=-1, error_score="raise")
        rows.append({"Model": name} | {f"{m} {stat}": getattr(s[f"test_{m}"], stat.lower())()
                                       for m in metrics for stat in ("Mean", "Std")})
    return pd.DataFrame(rows).sort_values("F2 Mean", ascending=False, ignore_index=True)


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, Xte, ytr, yte, *_ = C.split(X, y, siq, clusters)
    y_tr, y_te = ytr.astype(int).to_numpy(), yte.astype(int).to_numpy()
    run = Run("M1", "Comparison of the six algorithms", SCRIPT, C.RANDOM_STATE, INPUTS,
              "Decision D8. Hyperparameters fixed; the Bayesian search is not repeated.")
    cv = cross_validation(models(y_tr), Xtr, y_tr)
    fitted = {name: m.fit(Xtr, y_tr) for name, m in models(y_tr).items()}
    table, tests = evaluate(fitted, Xte, y_te, bootstrap_indices(len(y_te)))
    for frame, path, what in ((table, OUT_HOLDOUT, "Hold-out performance with 95% CI"),
                              (tests, OUT_TESTS, "Paired bootstrap tests on F2"),
                              (cv, OUT_CV, "Five-fold cross-validation in training")):
        frame.to_csv(path, index=False)
        run.output(path, what)
        print(frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "\n")
    for _, t in tests.iterrows():
        run.finding(f"p, {t['Contrast']}", round(t["p"], 4), "F2, paired bootstrap")
    run.close()


if __name__ == "__main__":
    main()
