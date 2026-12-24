"""
Shapley contributions of the three illustrative cases (decision D8).

These are individual-level data: contributions are printed and never written to disk, and
answers are not shown. The background is the 100-participant subsample that shap draws by
default, the one used in the published figure.

Usage (from the repository root):  python src/case_explanations.py
"""

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import _cohort as C

N_SHOWN = 8


def pick_cases(y, p):
    """Highest-risk true positive, case closest to 0.5, lowest-risk true negative."""
    flag = p > 0.5
    tp, tn = np.flatnonzero((y == 1) & flag), np.flatnonzero((y == 0) & ~flag)
    if not len(tp) or not len(tn):
        raise ValueError("No true positive or no true negative to illustrate.")
    return {"A": tp[p[tp].argmax()], "B": np.abs(p - 0.5).argmin(), "C": tn[p[tn].argmin()]}


def contributions(model, background, Z):
    """(base value, matrix of contributions in log-odds)"""
    explainer = shap.LinearExplainer(model, shap.maskers.Independent(background, max_samples=100))
    return float(explainer.expected_value), explainer.shap_values(Z)


def main():
    X, y, siq, clusters = C.load_cohort()
    Xtr, Xte, ytr, yte, *_ = C.split(X, y, siq, clusters)
    scaler = StandardScaler().fit(Xtr)
    Ztr, Zte = scaler.transform(Xtr), scaler.transform(Xte)
    model = LogisticRegression(**C.L1_PARAMS).fit(Ztr, ytr.astype(int))
    p = model.predict_proba(Zte)[:, 1]
    base, phi = contributions(model, Ztr, Zte)
    print(f"Base value {base:.3f} (log-odds)")
    for case, i in pick_cases(yte.astype(int).to_numpy(), p).items():
        s = pd.Series(phi[i], index=X.columns)
        top = s.reindex(s.abs().sort_values(ascending=False).index)[:N_SHOWN]
        print(f"\nCase {case}: uncalibrated probability {p[i]:.4f}; contributions: "
              f"{s[s > 0].sum():+.2f} upward, {s[s < 0].sum():+.2f} downward")
        print(top.round(2).to_string())


if __name__ == "__main__":
    main()
