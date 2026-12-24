"""
Subset size of the short form, by cross-validation inside the training partition
(decisions D3 and D7).

The step-down from 30 to 15 items had only been examined on the hold-out. Here the
hold-out is not used: in every fold the items are ranked again and each size is
refitted and evaluated on the held-out fold. This is reported as a check; the number of
items (20) is a pragmatic choice and does not depend on it.

Usage (from the repository root):  python src/short_form_size.py
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

import _cohort as C
import short_form as S
from _audit import Run

SIZES = range(15, 31)
FOLDS, REPEATS = 10, 10
DIMENSIONS = ("phq", "gad", "cape", "beck", "rps", "erq")
HISTORY = {"suicidio_familiar", "tto_previo"}

SCRIPT = "src/short_form_size.py"
INPUTS = ["datos.csv", "src/_cohort.py", "src/short_form.py"]
OUT = "results/S4_size_cross_validation.csv"


def covers(items):
    """(all six psychological dimensions, both history indicators)"""
    return (all(any(i.startswith(d) for i in items) for d in DIMENSIONS), HISTORY <= set(items))


def cross_validate(X, y, sizes=SIZES, folds=FOLDS, repeats=REPEATS, seed=C.RANDOM_STATE):
    """One row per fold and size; size 0 is the model with every feature."""
    rows = []
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    for fold, (fit, held) in enumerate(splitter.split(X, y)):
        X_fit, X_held = X.iloc[fit], X.iloc[held]
        ranked = list(S.rank_items(X_fit, y[fit]).index)
        for size in [0, *sizes]:
            items = list(X.columns) if size == 0 else ranked[:size]
            scaler = StandardScaler().fit(X_fit[items])
            model = S.new_classifier().fit(scaler.transform(X_fit[items]), y[fit])
            p = model.predict_proba(scaler.transform(X_held[items]))[:, 1]
            dimensions, history = covers(items)
            rows.append({"fold": fold, "size": size, "used": len(items),
                         "AUC": roc_auc_score(y[held], p),
                         "PR AUC": average_precision_score(y[held], p),
                         "dimensions": dimensions, "history": history})
    return pd.DataFrame(rows)


def corrected_interval(differences, folds=FOLDS):
    """Mean and 95% CI with the Nadeau-Bengio variance correction for overlapping folds."""
    d = np.asarray(differences, dtype=float)
    se = np.sqrt(d.var(ddof=1) * (1 / len(d) + 1 / (folds - 1)))
    half = stats.t.ppf(.975, len(d) - 1) * se
    return d.mean(), d.mean() - half, d.mean() + half


def summarise(results, folds=FOLDS):
    auc = results.pivot(index="fold", columns="size", values="AUC")
    rows = []
    for size, part in results.groupby("size", sort=True):
        row = {"Items": "All 108" if size == 0 else size,
               "AUC": part["AUC"].mean(), "PR AUC": part["PR AUC"].mean()}
        if size == S.N_ITEMS:
            row.update({"Minus 20 items": 0.0, "CI95 low": 0.0, "CI95 high": 0.0})
        else:
            row.update(zip(("Minus 20 items", "CI95 low", "CI95 high"),
                           corrected_interval(auc[size] - auc[S.N_ITEMS], folds)))
        row.update({"Folds with six dimensions": part["dimensions"].mean(),
                    "Folds with both history items": part["history"].mean(),
                    "Folds with fewer items": int((part["used"] < size).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, _, ytr, *_ = C.split(X, y, siq, clusters)
    run = Run("S4", "Subset size by cross-validation inside training", SCRIPT, C.RANDOM_STATE,
              INPUTS, "Decisions D3 and D7. A check on the pragmatic choice of 20 items; the "
              "hold-out is not used.")
    table = summarise(cross_validate(Xtr, ytr.astype(int).to_numpy()))
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for _, row in table.iterrows():
        run.finding(f"AUC, items = {row['Items']}", round(row["AUC"], 4),
                    f"minus 20 items: {row['Minus 20 items']:+.4f} "
                    f"({row['CI95 low']:+.4f} to {row['CI95 high']:+.4f})")
    run.output(OUT, "Cross-validated performance by subset size")
    run.close()


if __name__ == "__main__":
    main()
