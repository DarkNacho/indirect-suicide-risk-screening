"""
Why the final list differs from the lists of the validation by school (decision D20).

The 20 items are chosen, with the rule of D11, under the four combinations of participants
(training partition or whole sample) and regularisation (final C, or C chosen as in D12).
Each list is compared with the variables chosen in more than half of the 21 rounds.
No performance is computed and the index does not change.

Usage (from the repository root):  python src/final_list_origin.py
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

import _cohort as C
import final_form as F
import school_validation as V
import short_form as S
from _audit import Run

EXPLAINED = 17          # items shared with the usual list, out of 20
WATCHED = ["rps_6_0", "beck_14_0", "cape-p15_10_0", "cape-p15_12_0", "erq_3_0",
           "cape-p15_15_0", "gad7_5_0"]
FINAL_C = C.L1_PARAMS["C"]

SCRIPT = "src/final_list_origin.py"
ROUNDS = "results/S7_items.csv"
INPUTS = ["datos.csv", "src/_cohort.py", "src/final_form.py", "src/school_validation.py", ROUNDS]
OUT_LISTS = "results/S9_final_list_origin.csv"
OUT_ITEMS = "results/S9_watched_items.csv"


def usual_items(rounds, schools=21):
    """Variables chosen in more than half of the rounds."""
    return sorted(rounds.loc[rounds["Schools left out"] > schools / 2, "Column"])


def reading(shared):
    """The reading fixed in D20, from the items shared by lists b, c and d."""
    by_c, by_people, by_both = (shared[k] >= EXPLAINED for k in "bcd")
    if by_c and by_people:
        return "either factor is enough"
    if by_c:
        return "regularisation"
    if by_people:
        return "participants"
    return "both factors are needed" if by_both else "not explained"


def one_list(X, y, c):
    """(20 items, table with position and coefficient of every variable)"""
    coef = F.classifier(c).fit(StandardScaler().fit_transform(X), y).coef_.ravel()
    ranked = F.ranked_items(X, y, c)
    table = pd.DataFrame({"Column": X.columns, "Coefficient": coef})
    table["Position"] = table["Column"].map({v: i for i, v in enumerate(ranked, 1)})
    return F.final_items(X, y, c=c), table.set_index("Column")


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, _, ytr, _, *_ = C.split(X, y, siq, clusters)
    clusters = pd.Series(np.asarray(clusters), index=X.index)
    people = {"Training partition": (Xtr, ytr.astype(int).to_numpy(), clusters.loc[Xtr.index].to_numpy()),
              "Whole sample": (X, y.astype(int).to_numpy(), clusters.to_numpy())}
    run = Run("S9", "Origin of the final list", SCRIPT, C.RANDOM_STATE, INPUTS,
              "Decision D20. Describes the selection; no performance is computed and the index "
              "does not change.")
    chosen = dict(zip(people, Parallel(n_jobs=2)(
        delayed(V.choose_c)(A, b, g, min_kept=S.N_ITEMS) for A, b, g in people.values())))
    usual = usual_items(pd.read_csv(ROUNDS))
    combos = {"a": ("Training partition", FINAL_C),
              "b": ("Training partition", chosen["Training partition"]),
              "c": ("Whole sample", FINAL_C),
              "d": ("Whole sample", chosen["Whole sample"])}
    results = {k: one_list(*people[who][:2], c) for k, (who, c) in combos.items()}
    final = results["a"][0]
    if final != pd.read_csv("results/S6_final_form_items.csv")["Column"].tolist():
        raise ValueError("List (a) is not the final list of S6.")
    shared = {k: len(set(items) & set(usual)) for k, (items, _) in results.items()}
    lists = pd.DataFrame([{"List": k, "Participants": who, "C": c, "Usual items": len(usual),
                           "Shared with the usual items": shared[k],
                           "Shared with the final list": len(set(results[k][0]) & set(final)),
                           "Enter": "; ".join(sorted(set(results[k][0]) - set(final))),
                           "Leave": "; ".join(sorted(set(final) - set(results[k][0])))}
                          for k, (who, c) in combos.items()])
    watched = pd.DataFrame([{"Column": v, "List": k, "Position": t.loc[v, "Position"],
                             "Coefficient": t.loc[v, "Coefficient"],
                             "Chosen": v in items}
                            for v in WATCHED for k, (items, t) in results.items()])
    lists.to_csv(OUT_LISTS, index=False)
    watched.to_csv(OUT_ITEMS, index=False)
    print(lists.to_string(index=False))
    print(watched.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("Reading:", reading(shared))
    for k in combos:
        run.finding(f"List {k}: items shared with the usual ones", shared[k],
                    f"{combos[k][0]}, C = {combos[k][1]:.4f}")
    run.finding("Reading fixed in D20", reading(shared), f"threshold of {EXPLAINED} of 20")
    run.output(OUT_LISTS, "D20: the four lists")
    run.output(OUT_ITEMS, "D20: position and coefficient of the seven items examined")
    run.close()


if __name__ == "__main__":
    main()
