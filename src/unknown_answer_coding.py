"""
How the answer "don't know" is coded in the family-history questions (decision D10).

The family questions entered the models with their numeric codes. For death by suicide in
the family these are no = 0, yes = 1, don't know = 2, so "don't know" counts twice as much
as "yes". This check compares the short form as published with two alternatives, inside the
training partition only: one indicator per answer, and the question left out. The published
model and its cut-points do not depend on it.

Usage (from the repository root):  python src/unknown_answer_coding.py
"""

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

import _cohort as C
import short_form as S
from _audit import Run
from short_form_size import corrected_interval

QUESTION = "suicidio_familiar"
ANSWERS = {0: "No", 1: "Yes", 2: "Don't know"}
FAMILY = ["tto_familiar_previo", "sui_familia", QUESTION]
FOLDS, REPEATS = 10, 10
PUBLISHED, SEPARATE, WITHOUT = "As published", "Separate indicators", "Without the question"

SCRIPT = "src/unknown_answer_coding.py"
INPUTS = ["datos.csv", "src/_cohort.py", "src/short_form.py", "src/short_form_size.py"]
OUT_ANSWERS = "results/S5_family_death_answers.csv"
OUT_VARIANTS = "results/S5_family_death_coding.csv"
OUT_SELECTION = "results/S5_selection_with_indicators.csv"


def separate(X, columns):
    """Replace each coded question by one 0/1 column per answer, the lowest code as reference."""
    parts = [X.drop(columns=columns)]
    for column in columns:
        for code in sorted(X[column].unique())[1:]:
            parts.append((X[column] == code).astype(float).rename(f"{column}={code:.0f}"))
    return pd.concat(parts, axis=1)


def answer_table(X, y):
    unexpected = set(X[QUESTION].unique()) - set(ANSWERS)
    if unexpected:
        raise ValueError(f"Unexpected codes in {QUESTION}: {sorted(unexpected)}")
    rows = [{"Answer": name, "n": int((X[QUESTION] == code).sum()),
             "High risk": int(y[X[QUESTION] == code].sum())} for code, name in ANSWERS.items()]
    return pd.DataFrame(rows).assign(Share=lambda t: t["High risk"] / t["n"])


def variants(X, items):
    return {PUBLISHED: X[items], SEPARATE: separate(X[items], [QUESTION]),
            WITHOUT: X[items].drop(columns=QUESTION)}


def cross_validate(designs, y, folds=FOLDS, repeats=REPEATS, seed=C.RANDOM_STATE):
    """AUC per fold (rows) and design (columns), on the same folds."""
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    rows = []
    for fit, held in splitter.split(y, y):
        row = {}
        for name, X in designs.items():
            scaler = StandardScaler().fit(X.iloc[fit])
            model = S.new_classifier().fit(scaler.transform(X.iloc[fit]), y[fit])
            row[name] = roc_auc_score(y[held], model.decision_function(scaler.transform(X.iloc[held])))
        rows.append(row)
    return pd.DataFrame(rows)


def coefficients(X, y):
    model = S.new_classifier().fit(StandardScaler().fit_transform(X), y)
    return pd.Series(model.coef_.ravel(), index=X.columns)


def summarise(designs, y, folds=FOLDS, repeats=REPEATS):
    auc = cross_validate(designs, y, folds, repeats)
    rows = []
    for name, X in designs.items():
        coef = coefficients(X, y)
        diff = (0., 0., 0.) if name == PUBLISHED else corrected_interval(auc[name] - auc[PUBLISHED], folds)
        rows.append({"Coding": name, "AUC": auc[name].mean(),
                     **dict(zip(("Minus published", "CI95 low", "CI95 high"), diff)),
                     "Coefficient, single code": coef.get(QUESTION),
                     "Coefficient, yes": coef.get(f"{QUESTION}=1"),
                     "Coefficient, don't know": coef.get(f"{QUESTION}=2")})
    return pd.DataFrame(rows)


def compare_selection(before, after):
    """Items of either list with their position in each (empty when absent)."""
    before, after = list(before), list(after)
    every = before + [i for i in after if i not in before]
    return pd.DataFrame({"Item": every,
                         "Rank as published": pd.array([before.index(i) + 1 if i in before else pd.NA for i in every], "Int64"),
                         "Rank with indicators": pd.array([after.index(i) + 1 if i in after else pd.NA for i in every], "Int64")})


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, _, ytr, *_ = C.split(X, y, siq, clusters)
    ytr = ytr.astype(int).to_numpy()
    items = S.top_items(Xtr, ytr)
    run = Run("S5", "Coding of the answer don't know in the family-history questions", SCRIPT,
              C.RANDOM_STATE, INPUTS, "Decision D10. Sensitivity analysis inside training; the published "
              "model does not change. The items were chosen on the whole training partition, so the "
              "AUC values are optimistic and only their differences are of interest.")

    answers = answer_table(X, y)
    answers.to_csv(OUT_ANSWERS, index=False)
    table = summarise(variants(Xtr, list(items)), ytr)
    table.to_csv(OUT_VARIANTS, index=False)
    print(answers.to_string(index=False), "\n\n", table.to_string(index=False), sep="")
    for _, r in table.iterrows():
        run.finding(f"AUC, {r['Coding']}", round(r["AUC"], 4), f"minus published: {r['Minus published']:+.4f} "
                    f"({r['CI95 low']:+.4f} to {r['CI95 high']:+.4f})")

    selection = compare_selection(items, S.top_items(separate(Xtr, FAMILY), ytr))
    selection.to_csv(OUT_SELECTION, index=False)
    changed = selection[selection.isna().any(axis=1)]
    kept = len(selection) - len(changed)
    print(f"\nSelection with indicators: {kept} of {len(items)} items kept\n{changed.to_string(index=False)}")
    run.finding("Items kept when the family questions enter as indicators", kept,
                "changed: " + ", ".join(changed["Item"]))
    run.output(OUT_ANSWERS, "Answers to the question on death by suicide in the family")
    run.output(OUT_VARIANTS, "Short form under three codings of that question")
    run.output(OUT_SELECTION, "The 20 items when the three family questions enter as indicators")
    run.close()


if __name__ == "__main__":
    main()
