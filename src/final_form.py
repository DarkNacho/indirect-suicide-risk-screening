"""
Final 20-item form and its paper-and-pencil scoring table (decisions D11, D13 and D16).

The ranking is that of the 108-variable model, unchanged. The question on death by suicide
in the family is skipped and the next variable enters. Weights, calibration and cut-points
are fitted on the training partition with the procedure and criteria of S1.

Points: each weight is expressed per unit of the answer, in steps of 0.1 log-odds, and
rounded to an integer. The least risky answer scores 0. Cut-points are set on
the probability of each total and converted to points.

Usage (from the repository root):  python src/final_form.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import _cohort as C
import short_form as S
import short_form_comparison as M
from _audit import Run

OMITTED = "suicidio_familiar"
LOG_ODDS_PER_POINT = 0.1

SCRIPT = "src/final_form.py"
INPUTS = ["datos.csv", "src/_cohort.py", "src/short_form.py", "src/short_form_comparison.py"]
OUT_ITEMS = "results/S6_final_form_items.csv"
OUT_METRICS = "results/S6_final_form_calibration.csv"
OUT_TIERS = "results/S6_final_form_triage_tiers.csv"
OUT_PERFORMANCE = "results/S6_comparison_performance.csv"
OUT_DIFFERENCES = "results/S6_comparison_differences.csv"
OUT_POINTS = "results/S6_scoring_table.csv"
OUT_TOTALS = "results/S6_scoring_totals.csv"


# ------------------------------------------------------------------ items
def classifier(c=C.L1_PARAMS["C"]):
    return LogisticRegression(**{**C.L1_PARAMS, "C": c})


def ranked_items(X, y, c=C.L1_PARAMS["C"]):
    """Variables kept by the L1 model on all of them, by |coefficient|, without the omitted one."""
    coef = classifier(c).fit(StandardScaler().fit_transform(X), y).coef_.ravel()
    order = np.argsort(-np.abs(coef), kind="stable")
    return [X.columns[i] for i in order if coef[i] != 0 and X.columns[i] != OMITTED]


def final_items(X, y, k=S.N_ITEMS, c=C.L1_PARAMS["C"]):
    items = ranked_items(X, y, c)
    if len(items) < k:
        raise ValueError(f"The L1 model kept {len(items)} usable variables; {k} were requested.")
    return items[:k]


# ----------------------------------------------------------------- points
def scoring_table(X, y, items, ranges, c=C.L1_PARAMS["C"]):
    """Points per unit of each answer, and the answer that scores 0."""
    scaler = StandardScaler().fit(X[items])
    model = classifier(c).fit(scaler.transform(X[items]), y)
    per_unit = model.coef_.ravel() / scaler.scale_
    low, high = ranges.loc[items, "low"].to_numpy(), ranges.loc[items, "high"].to_numpy()
    return pd.DataFrame({"Column": items, "Mean": scaler.mean_, "SD": scaler.scale_,
                         "Coefficient": model.coef_.ravel(), "Log-odds per unit": per_unit,
                         "Points per unit": np.rint(per_unit / LOG_ODDS_PER_POINT).astype(int),
                         "Lowest answer": low, "Highest answer": high,
                         "Zero-point answer": np.where(per_unit >= 0, low, high)}
                        ), float(model.intercept_[0])


def answer_ranges(X):
    return pd.DataFrame({"low": X.min(), "high": X.max()})


def total_points(X, table):
    diff = X[table["Column"]].to_numpy() - table["Zero-point answer"].to_numpy()
    return (diff * table["Points per unit"].to_numpy()).sum(axis=1)


def out_of_fold_probability(X, y, items, ranges, c=C.L1_PARAMS["C"]):
    """Probability from a table and curve that had not seen the person (D16).

    Every fold has its own table, on its own scale: totals cannot be pooled, probabilities can.
    """
    out = np.full(len(y), np.nan)
    for fit, held in StratifiedKFold(S.CV_FOLDS).split(X, y):
        table, _ = scoring_table(X.iloc[fit], y[fit], items, ranges, c)
        curve = points_to_probability(y[fit], total_points(X.iloc[fit], table))
        out[held] = curve.predict_proba(total_points(X.iloc[held], table).reshape(-1, 1))[:, 1]
    return out


def point_cuts(y, probability, curve):
    """(high, intermediate): D4 cut-points on the probability, as whole points of `curve`."""
    slope, intercept = float(curve.coef_[0, 0]), float(curve.intercept_[0])
    if slope <= 0:
        raise ValueError("The risk does not increase with the points.")
    high, middle = (int(np.ceil((np.log(t / (1 - t)) - intercept) / slope - 1e-9))
                    for t in S.derive_cutpoints(y, probability))
    if middle >= high:
        raise ValueError(f"The cut-points are not ordered: high={high}, middle={middle}.")
    return high, middle


def points_to_probability(y, points):
    """Unpenalised logistic regression of the outcome on the total."""
    return LogisticRegression(C=np.inf, max_iter=1000).fit(points.reshape(-1, 1), y)


def levels(score, high, middle):
    return np.where(score >= high, 1, np.where(score >= middle, 2, 3))


# ------------------------------------------------------------------- main
def tiers_frame(y, score, high, middle, name):
    stat = lambda yy, pp: S.tier_metrics(yy, pp, high, middle)
    out = pd.DataFrame(S.with_ci(stat(y, score), S.bootstrap_ci(y, score, stat), Scoring=name))
    out["Cut tier 1"], out["Cut tier 2"] = high, middle
    for i, (_, n, cases) in enumerate(S.tier_counts(y, score, high, middle), 1):
        out[f"n tier {i}"], out[f"Cases tier {i}"] = n, cases
    return out


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, Xte, ytr, yte, *_ = C.split(X, y, siq, clusters)
    y_tr, y_te = ytr.astype(int).to_numpy(), yte.astype(int).to_numpy()
    run = Run("S6", "Final 20-item form and its scoring table", SCRIPT, C.RANDOM_STATE, INPUTS,
              "Decisions D11, D13 and D16. Preliminary cut-points; the hold-out had been used before.")

    items = final_items(Xtr, y_tr)
    pred = S.fit_and_predict(Xtr, y_tr, Xte, items)
    metrics = pd.DataFrame(S.with_ci(S.model_metrics(y_te, pred["calibrated"]),
                                     S.bootstrap_ci(y_te, pred["calibrated"], S.model_metrics),
                                     Model="Isotonic"))
    metrics.to_csv(OUT_METRICS, index=False)
    t1, t2 = S.derive_cutpoints(y_tr, pred["oof_train"])

    ranges = answer_ranges(Xtr)
    table, intercept = scoring_table(Xtr, y_tr, items, ranges)
    points_tr, points_te = total_points(Xtr, table), total_points(Xte, table)
    curve = points_to_probability(y_tr, points_tr)
    high, middle = point_cuts(y_tr, out_of_fold_probability(Xtr, y_tr, items, ranges), curve)
    table["Intercept"] = intercept
    table.to_csv(OUT_POINTS, index=False)
    grid = np.arange(0, int(((table["Highest answer"] - table["Lowest answer"])
                             * table["Points per unit"].abs()).sum()) + 1)
    pd.DataFrame({"Points": grid, "Level": levels(grid, high, middle),
                  "Probability": curve.predict_proba(grid.reshape(-1, 1))[:, 1]}
                 ).to_csv(OUT_TOTALS, index=False)

    tiers = pd.concat([tiers_frame(y_te, pred["calibrated"], t1, t2, "Exact model"),
                       tiers_frame(y_te, points_te, high, middle, "Points")])
    tiers.to_csv(OUT_TIERS, index=False)
    pd.DataFrame({"Rank": range(1, len(items) + 1), "Column": items}).to_csv(OUT_ITEMS, index=False)

    predictions = M.predict_all(Xtr, y_tr, Xte)
    predictions[M.SHORT_FORM] = (S.N_ITEMS, pred["raw"], pred["calibrated"] >= t2)
    perf, diff = M.compare(y_te, predictions, M.paired_bootstrap(y_te, predictions))
    perf.to_csv(OUT_PERFORMANCE, index=False)
    diff.to_csv(OUT_DIFFERENCES, index=False)

    moved = (levels(pred["calibrated"], t1, t2) != levels(points_te, high, middle)).mean()
    fmt = {"index": False, "float_format": lambda v: f"{v:.4f}"}
    for frame in (metrics, table.drop(columns="Intercept"), tiers, perf, diff):
        print(frame.to_string(**fmt), "\n")
    findings = {"AUC exact": roc_auc_score(y_te, pred["raw"]),
                "AUC points": roc_auc_score(y_te, points_te),
                "Share that changes level": moved, "Cut tier 1 exact": t1, "Cut tier 2 exact": t2,
                "Cut tier 1 points": high, "Cut tier 2 points": middle,
                "Maximum points": int(grid[-1]),
                "Items rounded to 0 points": int((table["Points per unit"] == 0).sum())}
    for key, value in findings.items():
        run.finding(key, round(float(value), 4))
        print(f"{key}: {value:.4f}")
    for path, text in [(OUT_ITEMS, "The 20 items"), (OUT_METRICS, "Calibration on the hold-out"),
                       (OUT_TIERS, "Tiers with the exact model and with points"),
                       (OUT_PERFORMANCE, "Performance against existing scales"),
                       (OUT_DIFFERENCES, "Paired differences"),
                       (OUT_POINTS, "Weights and points of each item"),
                       (OUT_TOTALS, "Level and probability of each total")]:
        run.output(path, text)
    run.close()


if __name__ == "__main__":
    main()
