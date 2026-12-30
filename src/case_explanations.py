"""
Worked example of the final 20-item form: a fictitious profile (decisions D9 and D17).

No participant is shown. The profile follows a rule written before computing its result:
the four PHQ-8 items at their maximum, the two problem-solving items at the favourable
extreme, and the other fourteen at the median of the training partition. Shapley values
decompose the uncalibrated log-odds; the alert level uses the calibrated probability and
the cut-points of S6.

Usage (from the repository root):  python src/case_explanations.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler

import _cohort as C
import final_form as F
import short_form as S
from _audit import Run
from make_supplementary import EN, RAW

SCRIPT = "src/case_explanations.py"
INPUTS = ["datos.csv", "src/_cohort.py", "src/short_form.py", "src/final_form.py", F.OUT_TIERS]
OUT = "results/M3_fictitious_profile.csv"
FIGURE = "results/M3_fictitious_profile"
RANGES = {"phq9": (0, 3), "rps": (0, 4)}         # response scale of the items the rule fixes
FAVOURABLE = {"rps_5_0": "max", "rps_6_0": "min"}
RAISES, LOWERS, INK, MUTED = "#ec4647", "#257de0", "#191919", "#666666"


def build_profile(train):
    """One-row frame with the answers fixed by the rule. `train` holds the 20 items."""
    profile = train.median()
    for column in train.columns:
        prefix = column.split("_")[0]
        if prefix not in RANGES:
            continue
        low, high = RANGES[prefix]
        if train[column].min() != low or train[column].max() != high:
            raise ValueError(f"{column} does not span the expected range {low}-{high}.")
        profile[column] = high if prefix == "phq9" or FAVOURABLE[column] == "max" else low
    return profile.to_frame().T


def contributions(model, background, z):
    """(base value, contributions in log-odds). The whole background is used."""
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.LinearExplainer(model, masker)
    return float(explainer.expected_value), explainer.shap_values(z)


def alert_level(p, cut1, cut2):
    return "1: High" if p >= cut1 else "2: Intermediate" if p >= cut2 else "3: Low"


def explain(Xtr, y_tr, cut1, cut2):
    items = F.final_items(Xtr, y_tr)
    profile = build_profile(Xtr[items])
    scaler = StandardScaler().fit(Xtr[items])
    Z, z = scaler.transform(Xtr[items]), scaler.transform(profile[items])
    model = S.new_classifier().fit(Z, y_tr)
    base, phi = contributions(model, Z, z)
    p = float(S.fit_calibrated(Xtr, y_tr, profile, items)[0])
    names = {raw: EN[label] for label, raw in RAW.items() if label in EN}
    table = pd.DataFrame({"Column": items, "Content": [names[c] for c in items],
                          "Answer": profile.iloc[0].to_numpy(), "Contribution": phi[0]})
    return table, {"base": base, "log_odds": float(model.decision_function(z)[0]),
                   "p_calibrated": p, "alert_level": alert_level(p, cut1, cut2)}


def bars(table):
    """The items fixed by the rule, one by one, and the others added up."""
    fixed = table["Column"].str.split("_").str[0].isin(RANGES)
    shown = table[fixed].copy()
    side = shown["Column"].map(FAVOURABLE).fillna("max").map({"max": "highest", "min": "lowest"})
    shown["Label"] = shown["Content"].str.split(";").str[0] + "\n(" + side + " answer)"
    shown = shown.sort_values("Contribution", ascending=False)[["Label", "Contribution"]]
    rest = {"Label": f"The other {(~fixed).sum()} items, added up\n(median answers)",
            "Contribution": table.loc[~fixed, "Contribution"].sum()}
    return pd.concat([shown, pd.DataFrame([rest])], ignore_index=True)


def draw(table):
    t = bars(table)[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    for colour, sign, label in ((LOWERS, -1, "Lowers the estimate"),
                                (RAISES, 1, "Raises the estimate")):
        part = t[np.sign(t["Contribution"]) == sign]
        ax.barh(part.index, part["Contribution"], height=0.55, color=colour, label=label)
    ax.axvline(0, color=MUTED, lw=0.8)
    for i, v in t["Contribution"].items():
        ax.annotate(f"{v:+.2f}".replace("-", "\u2212"), (v, i), xytext=(4 if v > 0 else -4, 0),
                    textcoords="offset points", va="center", ha="left" if v > 0 else "right",
                    fontsize=8, color=INK)
    ax.set_yticks(t.index, t["Label"], fontsize=8, color=INK)
    ax.set_xlabel("Contribution to the log-odds of elevated ideation", fontsize=8.5, color=INK)
    ax.tick_params(axis="x", labelsize=8, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.16)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    fig.legend(loc="outside upper right", ncols=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.savefig(f"{FIGURE}.png", dpi=300)
    plt.close(fig)


def main():
    C.verify()
    X, y, siq, clusters = C.load_cohort()
    Xtr, _, ytr, *_ = C.split(X, y, siq, clusters)
    cuts = pd.read_csv(F.OUT_TIERS).set_index("Scoring").loc["Exact model"].iloc[0]
    table, result = explain(Xtr, ytr.astype(int).to_numpy(), cuts["Cut tier 1"], cuts["Cut tier 2"])
    run = Run("M3", "Worked example with a fictitious profile", SCRIPT, C.RANDOM_STATE, INPUTS,
              "Decisions D9 and D17. The profile is invented; it is not evidence of performance.")
    table.to_csv(OUT, index=False)
    draw(table)
    run.output(OUT, "Answers and contributions of the fictitious profile")
    run.output(f"{FIGURE}.png", "Figure for the manuscript")
    for key, value in result.items():
        run.finding(key, round(value, 4) if isinstance(value, float) else value)
    run.close()
    print(table.round(3).to_string(index=False), "\n", result)


if __name__ == "__main__":
    main()
