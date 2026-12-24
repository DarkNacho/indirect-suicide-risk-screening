"""
Sensitivity analysis of the short-form cut-points (decision D6).

In the main analysis (S1) the 20 items are chosen on the whole training partition, so
the out-of-fold predictions that set the cut-points come from items that had already
seen the held-out fold. Here the items are chosen again inside every fold. The final
model and its hold-out probabilities are those of S1; only the cut-points change. This
does not replace S1.

Usage (from the repository root):  python src/short_form_nested_cut.py
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import _cohort as C
import short_form as S
from _audit import Run

SCRIPT = "src/short_form_nested_cut.py"
INPUTS = ["datos.csv", "src/_cohort.py", "src/short_form.py"]
OUT_CUTS = "results/S3_nested_cutpoints.csv"
OUT_TIERS = "results/S3_nested_triage_tiers.csv"


def out_of_fold(X_train, y_train, choose):
    """Calibrated out-of-fold probabilities; `choose(X, y)` picks the items in each fold.

    Same folds as S1: `cross_val_predict(cv=5)` uses an unshuffled StratifiedKFold.
    """
    p, chosen = np.full(len(y_train), np.nan), []
    for fit, held in StratifiedKFold(S.CV_FOLDS).split(X_train, y_train):
        X_fit, y_fit = X_train.iloc[fit], y_train[fit]
        items = choose(X_fit, y_fit)
        chosen.append(items)
        p[held] = S.fit_calibrated(X_fit, y_fit, X_train.iloc[held], items)
    return p, chosen


def describe_cuts(name, y_train, oof):
    t1, t2 = S.derive_cutpoints(y_train, oof)
    return {"Item selection": name, "OOF AUC": roc_auc_score(y_train, oof),
            "Cut tier 1": round(t1, 2), "Cut tier 2": round(t2, 2)}, (t1, t2)


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, Xte, ytr, yte, *_ = C.split(X, y, siq, clusters)
    y_tr, y_te = ytr.astype(int).to_numpy(), yte.astype(int).to_numpy()
    run = Run("S3", "Short-form cut-points with the items chosen inside each fold", SCRIPT,
              C.RANDOM_STATE, INPUTS, "Decision D6. Sensitivity analysis; does not replace S1.")

    items = S.top_items(Xtr, y_tr)
    pred = S.fit_and_predict(Xtr, y_tr, Xte, items)
    nested, chosen = out_of_fold(Xtr, y_tr, S.top_items)
    p_te = pred["calibrated"]

    cuts, tiers = [], []
    for name, oof in [("Whole training (S1)", pred["oof_train"]), ("Inside each fold", nested)]:
        row, (t1, t2) = describe_cuts(name, y_tr, oof)
        cuts.append(row)
        stat = lambda yy, pp: S.tier_metrics(yy, pp, t1, t2)
        part = pd.DataFrame(S.with_ci(stat(y_te, p_te), S.bootstrap_ci(y_te, p_te, stat),
                                      **{"Item selection": name}))
        for i, (_, n, cases) in enumerate(S.tier_counts(y_te, p_te, t1, t2), 1):
            part[f"n tier {i}"], part[f"Cases tier {i}"] = n, cases
        tiers.append(part)
    cuts, tiers = pd.DataFrame(cuts), pd.concat(tiers, ignore_index=True)
    # Training recall of the S1 cut (as derived, unrounded) under each set of predictions
    s1_cut = S.sensitivity_cut(y_tr, pred["oof_train"])
    cuts["Training recall at the S1 cut"] = [(oof[y_tr == 1] >= s1_cut).mean()
                                             for oof in (pred["oof_train"], nested)]
    cuts["Items shared with the final form, by fold"] = [
        "", " ".join(str(len(set(c) & set(items))) for c in chosen)]
    cuts.to_csv(OUT_CUTS, index=False)
    tiers.to_csv(OUT_TIERS, index=False)

    print(cuts.T.to_string(), "\n")
    print(tiers.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for _, row in cuts.iterrows():
        for key in cuts.columns[1:5]:
            run.finding(f"{row['Item selection']}: {key}", round(float(row[key]), 4))
    for _, row in tiers[tiers["Metric"] == "Tiers 1+2 recall"].iterrows():
        run.finding(f"{row['Item selection']}: hold-out recall", round(row["Estimate"], 4),
                    f"95% CI {row['CI95 low']:.4f} to {row['CI95 high']:.4f}")
    run.output(OUT_CUTS, "Cut-points under both ways of choosing the items")
    run.output(OUT_TIERS, "Hold-out triage tiers under both sets of cut-points")
    run.close()


if __name__ == "__main__":
    main()
