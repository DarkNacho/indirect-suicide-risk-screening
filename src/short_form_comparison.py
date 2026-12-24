"""
The 20-item short form against the scales a clinician could use instead (decision D5).

Every alternative is fitted on the training partition and evaluated on the same
hold-out. Differences are paired: each bootstrap resample draws participants once and
evaluates all the alternatives on them. An interval that includes 0 means that no
difference was demonstrated; it does not establish equivalence.

Usage (from the repository root):  python src/short_form_comparison.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import _cohort as C
import short_form as S
from _audit import Run

SCRIPT = "src/short_form_comparison.py"
INPUTS = ["datos.csv", "src/_cohort.py", "src/short_form.py"]
OUT_PERFORMANCE = "results/S2_comparison_performance.csv"
OUT_DIFFERENCES = "results/S2_comparison_differences.csv"

SHORT_FORM = "Short form (20 items)"
# name: (scales, use total scores, role of the contrast)
ALTERNATIVES = {
    "PHQ-8 + GAD-7, items": (["PHQ-8", "GAD-7"], False, "primary"),
    "PHQ-8 + GAD-7 + BHS, totals": (["PHQ-8", "GAD-7", "BHS"], True, "primary"),
    "PHQ-8 + GAD-7, totals": (["PHQ-8", "GAD-7"], True, "secondary"),
    "BHS, total": (["BHS"], True, "secondary"),
    "Seven scales, totals": (list(C.SCALE_PREFIXES), True, "secondary"),
}


def totals_classifier():
    """The unselected logistic regression used for total scores in P1-E9."""
    return LogisticRegression(class_weight="balanced", random_state=C.RANDOM_STATE)


def scale_columns(X, scale):
    return [c for c in X.columns if c.startswith(C.SCALE_PREFIXES[scale])]


def scale_totals(X, scales):
    return pd.DataFrame({s: X[scale_columns(X, s)].sum(axis=1) for s in scales})


def predict_all(Xtr, y_tr, Xte):
    """{name: (questions asked, raw probability, flagged by the protocol cut)}"""
    out = {}

    def add(name, n_questions, *args, **kwargs):
        p = S.fit_and_predict(*args, **kwargs)
        cut = S.sensitivity_cut(y_tr, p["oof_train"])
        out[name] = (n_questions, p["raw"], p["calibrated"] >= cut)

    add(SHORT_FORM, S.N_ITEMS, Xtr, y_tr, Xte, S.top_items(Xtr, y_tr))
    for name, (scales, use_totals, _) in ALTERNATIVES.items():
        cols = [c for s in scales for c in scale_columns(Xtr, s)]
        if use_totals:
            add(name, len(cols), scale_totals(Xtr, scales), y_tr, scale_totals(Xte, scales),
                scales, classifier=totals_classifier)
        else:
            # original column order: liblinear depends on it
            add(name, len(cols), Xtr, y_tr, Xte, [c for c in Xtr.columns if c in set(cols)])
    return out


def performance(y, p, flag):
    case = y == 1
    return {"AUC": roc_auc_score(y, p), "PR AUC": average_precision_score(y, p),
            "Sensitivity": flag[case].mean(), "Specificity": (~flag[~case]).mean(),
            "Share flagged": flag.mean()}


def paired_bootstrap(y, predictions, n_boot=S.N_BOOT, seed=C.RANDOM_STATE):
    """{name: DataFrame of draws}; row b of every frame uses the same participants."""
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in predictions}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for name, (_, p, flag) in predictions.items():
            draws[name].append(performance(y[idx], p[idx], flag[idx]))
    return {name: pd.DataFrame(d) for name, d in draws.items()}


def compare(y, predictions, draws):
    perf, diff = [], []
    reference = performance(y, *predictions[SHORT_FORM][1:])
    for name, (n_questions, p, flag) in predictions.items():
        point = performance(y, p, flag)
        for metric, value in point.items():
            low, high = np.percentile(draws[name][metric], [2.5, 97.5])
            perf.append({"Alternative": name, "Questions": n_questions, "Metric": metric,
                         "Estimate": value, "CI95 low": low, "CI95 high": high})
            if name == SHORT_FORM:
                continue
            low, high = np.percentile(draws[SHORT_FORM][metric] - draws[name][metric],
                                      [2.5, 97.5])
            diff.append({"Short form minus": name, "Role": ALTERNATIVES[name][2],
                         "Metric": metric, "Difference": reference[metric] - value,
                         "CI95 low": low, "CI95 high": high,
                         "Excludes 0": bool(low > 0 or high < 0)})
    return pd.DataFrame(perf), pd.DataFrame(diff)


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, Xte, ytr, yte, *_ = C.split(X, y, siq, clusters)
    y_tr, y_te = ytr.astype(int).to_numpy(), yte.astype(int).to_numpy()
    run = Run("S2", "20-item short form against existing scales", SCRIPT, C.RANDOM_STATE, INPUTS,
              "Decision D5. Paired bootstrap on the hold-out. An interval including 0 does not "
              "establish equivalence.")
    predictions = predict_all(Xtr, y_tr, Xte)
    perf, diff = compare(y_te, predictions, paired_bootstrap(y_te, predictions))
    perf.to_csv(OUT_PERFORMANCE, index=False)
    diff.to_csv(OUT_DIFFERENCES, index=False)

    fmt = {"index": False, "float_format": lambda v: f"{v:.4f}"}
    print(perf.to_string(**fmt), "\n")
    print(diff.to_string(**fmt))
    for _, row in diff[diff["Metric"] == "AUC"].iterrows():
        run.finding(f"delta AUC vs {row['Short form minus']}", round(row["Difference"], 4),
                    f"{row['Role']}; 95% CI {row['CI95 low']:.4f} to {row['CI95 high']:.4f}")
    run.output(OUT_PERFORMANCE, "Performance of each alternative with 95% CI")
    run.output(OUT_DIFFERENCES, "Paired differences with 95% CI")
    run.close()


if __name__ == "__main__":
    main()
