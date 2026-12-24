"""
Calibration and triage tiers of the 20-item short form (decision D4).

The short form is the 20 features with the largest absolute coefficient in the
L1 model fitted on the TRAINING partition, refitted on those columns alone with
the same hyperparameters. Calibration and tier boundaries follow exactly the
procedure already used for the 108-feature model (P1-E7 and P1-E10): isotonic
calibration with 5-fold CV, and cut-points taken from out-of-fold predictions on
the training partition. The hold-out is only used to evaluate.

Confidence intervals are percentile bootstrap over hold-out participants with the
model and the cut-points held fixed: they carry the sampling error of the
evaluation, not the variability of selecting the items or fitting the model.

Usage (from the repository root):  python src/short_form.py
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

import _cohort as C
from _audit import Run

# Prespecified in context/DECISIONES.md (D3, D4) before this script was run.
N_ITEMS = 20
CV_FOLDS = 5
TIER1_MIN_PRECISION = 0.80
TIER2_MIN_RECALL = 0.90
N_BOOT = 2000

SCRIPT = "src/short_form.py"
INPUTS = ["datos.csv", "src/_cohort.py"]
OUT_ITEMS = "results/S1_short_form_items.csv"
OUT_METRICS = "results/S1_short_form_calibration.csv"
OUT_TIERS = "results/S1_short_form_triage_tiers.csv"


# ------------------------------------------------------------------ model
def new_classifier():
    return LogisticRegression(**C.L1_PARAMS)


def rank_items(X_train, y_train):
    """Features with a non-zero L1 coefficient, by decreasing absolute value."""
    A = StandardScaler().fit_transform(X_train)
    coef = pd.Series(new_classifier().fit(A, y_train).coef_.ravel(), index=X_train.columns)
    order = np.argsort(-coef.abs().to_numpy(), kind="stable")
    ranked = coef.iloc[order]
    return ranked[ranked != 0]


def top_items(X_train, y_train, k=N_ITEMS):
    ranked = rank_items(X_train, y_train)
    if len(ranked) < k:
        raise ValueError(f"The L1 model kept {len(ranked)} features; {k} were requested.")
    return list(ranked.index[:k])


def fit_calibrated(X_train, y_train, X_new, items):
    """Isotonic-calibrated probabilities for `X_new` from a model fitted on `X_train`."""
    scaler = StandardScaler().fit(X_train[items])
    model = CalibratedClassifierCV(estimator=new_classifier(), method="isotonic", cv=CV_FOLDS)
    return model.fit(scaler.transform(X_train[items]), y_train).predict_proba(
        scaler.transform(X_new[items]))[:, 1]


def fit_and_predict(X_train, y_train, X_test, items, classifier=new_classifier):
    """Raw and calibrated hold-out probabilities, plus calibrated out-of-fold ones on training."""
    scaler = StandardScaler().fit(X_train[items])
    A_train, A_test = scaler.transform(X_train[items]), scaler.transform(X_test[items])
    raw = classifier().fit(A_train, y_train)

    def calibrated():
        return CalibratedClassifierCV(estimator=classifier(), method="isotonic", cv=CV_FOLDS)

    return {"raw": raw.predict_proba(A_test)[:, 1],
            "calibrated": calibrated().fit(A_train, y_train).predict_proba(A_test)[:, 1],
            "oof_train": cross_val_predict(calibrated(), A_train, y_train, cv=CV_FOLDS,
                                           method="predict_proba")[:, 1]}


# ------------------------------------------------------------ calibration
def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def smoothed_calibration(y, p, frac=.2):
    """LOWESS calibration curve, as in P1-E7.

    Isotonic calibration gives many participants the same probability. When one such
    group fills the whole smoothing window the local weights are 0/0 and LOWESS returns
    the observed value itself. That is exact if the group has a single outcome (here,
    participants with p = 0 and no cases) and wrong otherwise, so the latter fails.
    """
    window = int(frac * len(p))
    for value, n in zip(*np.unique(p, return_counts=True)):
        if n >= window and np.ptp(y[p == value]) != 0:
            raise ValueError(f"{n} tied probabilities at {value:.4f} with mixed outcomes: "
                             "the smoothed curve is undefined there.")
    with np.errstate(invalid="ignore"):
        curve = sm.nonparametric.lowess(y, p, frac=frac, it=0)
    if not np.isfinite(curve).all():
        raise ValueError("The smoothed calibration curve has undefined values.")
    return np.interp(p, curve[:, 0], curve[:, 1])


def calibration_metrics(y, p):
    """Same definitions as P1-E7. The intercept is the one fitted jointly with the slope."""
    fit = sm.Logit(y, sm.add_constant(_logit(p))).fit(disp=0)
    if not fit.mle_retvals["converged"]:
        raise RuntimeError("The logistic recalibration fit did not converge.")
    return {"Intercept": float(fit.params[0]), "Slope": float(fit.params[1]),
            "ICI": float(np.mean(np.abs(p - smoothed_calibration(y, p)))),
            "Brier": float(brier_score_loss(y, p))}


def model_metrics(y, p):
    return {"AUC": float(roc_auc_score(y, p)),
            "PR AUC": float(average_precision_score(y, p)), **calibration_metrics(y, p)}


# ------------------------------------------------------------ triage tiers
def _first_cut(grid, p, criterion):
    for t in grid:
        if criterion((p >= t).astype(int)):
            return float(t)
    raise ValueError("No cut-point meets the prespecified criterion; it is not relaxed.")


def sensitivity_cut(y, p):
    """Highest cut with recall >= 0.90: the boundary above which the protocol flags."""
    return _first_cut(np.arange(0.99, 0.0, -0.01), p,
                      lambda f: recall_score(y, f, zero_division=0) >= TIER2_MIN_RECALL)


def derive_cutpoints(y, p):
    """Lowest cut with precision >= 0.80, and the sensitivity cut."""
    t1 = _first_cut(np.arange(0.01, 1.0, 0.01), p,
                    lambda f: precision_score(y, f, zero_division=0) >= TIER1_MIN_PRECISION)
    t2 = sensitivity_cut(y, p)
    if t2 >= t1:
        raise ValueError(f"Tiers are not ordered: tier 2 cut {t2:.2f} >= tier 1 cut {t1:.2f}.")
    return t1, t2


def tier_metrics(y, p, t1, t2):
    high, flagged = p >= t1, p >= t2
    middle, low = flagged & ~high, ~flagged
    if not (high.any() and middle.any() and low.any() and y[high].any()):
        raise ValueError("A tier is empty or the high tier has no cases.")
    cases = y.sum()
    return {"Tier 1 precision": y[high].mean(), "Tier 1 recall": y[high].sum() / cases,
            "Tier 1 NNS": high.sum() / y[high].sum(),
            "Tier 2 precision": y[middle].mean(),
            "Tier 3 case rate": y[low].mean(),
            "Tiers 1+2 recall": y[flagged].sum() / cases,
            "Tiers 1+2 precision": y[flagged].mean(),
            "Tiers 1+2 NNS": flagged.sum() / y[flagged].sum(),
            "Tiers 1+2 share flagged": flagged.mean()}


def tier_counts(y, p, t1, t2):
    high, flagged = p >= t1, p >= t2
    masks = [("1: High alert", high), ("2: Elevated", flagged & ~high), ("3: Standard", ~flagged)]
    return [(name, int(m.sum()), int(y[m].sum())) for name, m in masks]


# --------------------------------------------------------------- bootstrap
def bootstrap_ci(y, p, statistic, n_boot=N_BOOT, seed=C.RANDOM_STATE):
    """Percentile 95% CI for every entry of the dict returned by `statistic(y, p)`."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        draws.append(statistic(y[idx], p[idx]))
    df = pd.DataFrame(draws)
    return {c: tuple(np.percentile(df[c], [2.5, 97.5])) for c in df.columns}


def with_ci(point, ci, **labels):
    return [{**labels, "Metric": k, "Estimate": v, "CI95 low": ci[k][0], "CI95 high": ci[k][1]}
            for k, v in point.items()]


# -------------------------------------------------------------------- main
def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, Xte, ytr, yte, *_ = C.split(X, y, siq, clusters)
    y_tr, y_te = ytr.astype(int).to_numpy(), yte.astype(int).to_numpy()

    run = Run("S1", "Calibration and triage tiers of the 20-item short form", SCRIPT,
              C.RANDOM_STATE, INPUTS,
              "Decision D4. Same procedure and criteria as P1-E7 and P1-E10. Preliminary tiers: "
              "the hold-out has 88 cases and had already been used to compare subset sizes (D3).")

    ranked = rank_items(Xtr, y_tr)
    items = top_items(Xtr, y_tr)
    pd.DataFrame({"Rank": range(1, N_ITEMS + 1), "Column": items,
                  "Coefficient": ranked[items].to_numpy()}).to_csv(OUT_ITEMS, index=False)

    pred = fit_and_predict(Xtr, y_tr, Xte, items)
    rows = []
    for name, key in [("Uncalibrated", "raw"), ("Isotonic", "calibrated")]:
        rows += with_ci(model_metrics(y_te, pred[key]),
                        bootstrap_ci(y_te, pred[key], model_metrics), Model=name)
    raw_flag = lambda yy, pp: {"Recall at 0.5": recall_score(yy, pp >= .5),
                               "Precision at 0.5": precision_score(yy, pp >= .5)}
    rows += with_ci(raw_flag(y_te, pred["raw"]), bootstrap_ci(y_te, pred["raw"], raw_flag),
                    Model="Uncalibrated")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT_METRICS, index=False)

    t1, t2 = derive_cutpoints(y_tr, pred["oof_train"])
    stat = lambda yy, pp: tier_metrics(yy, pp, t1, t2)
    tiers = pd.DataFrame(with_ci(stat(y_te, pred["calibrated"]),
                                 bootstrap_ci(y_te, pred["calibrated"], stat)))
    tiers.insert(0, "Cut tier 1", round(t1, 2))
    tiers.insert(1, "Cut tier 2", round(t2, 2))
    counts = tier_counts(y_te, pred["calibrated"], t1, t2)
    for i, (_, n, cases) in enumerate(counts, 1):
        tiers[f"n tier {i}"], tiers[f"Cases tier {i}"] = n, cases
    tiers.to_csv(OUT_TIERS, index=False)

    fmt = {"index": False, "float_format": lambda v: f"{v:.4f}"}
    print("\nItems:", ", ".join(items), "\n")
    print(metrics.to_string(**fmt))
    print(f"\nCut-points from training: tier 1 p >= {t1:.2f}, tier 2 p >= {t2:.2f}")
    for name, n, cases in counts:
        print(f"  {name:15s} n={n:3d} cases={cases}")
    print(tiers[["Metric", "Estimate", "CI95 low", "CI95 high"]].to_string(**fmt))

    for _, row in metrics.iterrows():
        run.finding(f"{row['Model']} {row['Metric']}", round(row["Estimate"], 4),
                    f"95% CI {row['CI95 low']:.4f} to {row['CI95 high']:.4f}")
    run.finding("cut_tier1", round(t1, 2), "precision >= 0.80 on training out-of-fold")
    run.finding("cut_tier2", round(t2, 2), "recall >= 0.90 on training out-of-fold")
    for _, row in tiers.iterrows():
        run.finding(row["Metric"], round(row["Estimate"], 4),
                    f"95% CI {row['CI95 low']:.4f} to {row['CI95 high']:.4f}")
    run.output(OUT_ITEMS, "The 20 items, by absolute L1 coefficient on training")
    run.output(OUT_METRICS, "Discrimination and calibration with 95% CI")
    run.output(OUT_TIERS, "Triage tiers with 95% CI")
    run.close()


if __name__ == "__main__":
    main()
