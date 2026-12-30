"""
Generates the supplementary material of the manuscript from the audited artefacts.

S1  Exclusion protocol: every variable removed from the predictor matrix, with its rationale.
S2  Complete inventory of the 35 active predictors, with beta, OR [95% CI], significance
    and bootstrap selection frequency.
S4  Subset size, cross-validated inside training; S5 calibration; S6 alert levels of the
    108-variable model; S7 coding of "don't know" in the question that was left out.
S8  Weights and points of each answer; S9 level and probability of each total.
S10 and S11  Hold-out comparison with existing scales; S12 to S17 validation by school; S18 reliability; S19 origin of the list.

English renderings of the item content are kept in this file so that any
revision of the wording is versioned alongside the code that produces the table.

Usage (from the repository root):  python src/make_supplementary.py
"""

import os

import numpy as np
import pandas as pd
from _audit import Run

# Writes into the manuscript tree when it is present, which is how it is run by the
# authors; a clone of this repository alone has no ../paper, so it falls back to results/.
PAPER = "../paper/psych-assessment"
OUT = f"{PAPER}/supplementary.tex" if os.path.isdir(PAPER) else "results/supplementary.tex"

# ------------------------------------------------------------ English renderings
EN = {
    "PHQ8_Item_1": "Feeling down, depressed, irritable or hopeless",
    "PHQ8_Item_2": "Little interest or pleasure in doing things",
    "PHQ8_Item_5": "Poor appetite, weight loss, or overeating",
    "PHQ8_Item_6": "Feeling bad about oneself; feeling like a failure or having let others down",
    "PHQ8_Item_8": "Psychomotor retardation or agitation noticeable to others",
    "GAD7_Item_2": "Not being able to stop or control worrying",
    "CAPE15_Item_2": "Feeling that some people are not what they seem to be",
    "CAPE15_Item_3": "Feeling as if one is being persecuted in some way",
    "CAPE15_Item_5": "Feeling that people look at one oddly because of one's appearance",
    "CAPE15_Item_8": "Feeling as if one's thoughts were not one's own",
    "CAPE15_Item_9": "Thoughts so intense that others might overhear them",
    "CAPE15_Item_10": "Thoughts echoing or repeating in one's mind",
    "CAPE15_Item_11": "Feeling under the control of an external force or power",
    "CAPE15_Item_12": "Feeling that a double has replaced a family member, friend or acquaintance",
    "CAPE15_Item_15": "Seeing objects, people or animals that others cannot see",
    "SPSIR_Item_5": "Belief that one's problems can be solved",
    "SPSIR_Item_6": "Waiting for problems to resolve themselves before acting",
    "BHS_Item_2": "Might as well give up, since nothing can be improved on one's own",
    "BHS_Item_3": "When things go badly, it helps to know they cannot stay that way forever",
    "BHS_Item_6": "Expecting to obtain what one cares about in the future",
    "BHS_Item_7": "The future appears dark",
    "BHS_Item_9": "Unable to make things change, with no reason to believe one ever will",
    "BHS_Item_11": "Everything ahead looks more unpleasant than pleasant",
    "BHS_Item_14": "Things do not work out the way one would want",
    "BHS_Item_16": "Never getting what one wants, so wanting anything is pointless",
    "BHS_Item_18": "The future seems vague and uncertain",
    "ERQ_Item_3": "Thinking about something else in order to feel less bad",
    "ERQ_Item_8": "Controlling emotions about things by changing how one thinks about them",
    "CBTSQ_Item_4": "Motivating oneself by doing things",
    "CBTSQ_Item_7": "Communicating one's needs effectively",
    "CBTSQ_Item_14": "Noticing negative thought patterns as they occur",
    "BIO_Patient_Prior_Treatment": "Personal history of psychiatric or psychological treatment",
    "BIO_Family_Prior_Treatment": "Family history of psychiatric or psychological treatment",
    "BIO_Family_Attempt": "Family history of suicide attempt",
    "BIO_Family_Death": "Death by suicide in the family (no, yes, don't know)",
}
INSTRUMENT = {"PHQ8": "PHQ-8", "GAD7": "GAD-7", "CAPE15": "CAPE-P15", "SPSIR": "SPSI-R",
              "BHS": "BHS", "ERQ": "ERQ-CA", "CBTSQ": "CBT-SQ", "BIO": "Contextual"}

# Fixes two labels that the source file left as raw column names.
# The third entry corrects an item number: the results file labels the column
# "cape-p15_1_2" as CAPE-P15 item 1 because its name carries a typo, but the column
# holds item 2. Applied before the joins, so the tables downstream use the right number.
RELABEL = {"cape-p15_15_0": "CAPE15_Item_15", "cbt_14_0": "CBTSQ_Item_14",
           "CAPE15_Item_1": "CAPE15_Item_2"}
# Label -> raw column map, needed to join with selection stability.
RAW = {"PHQ8_Item_%d" % i: "phq9_%d_0" % i for i in range(1, 9)}
RAW |= {"GAD7_Item_%d" % i: "gad7_%d_0" % i for i in range(1, 8)}
RAW |= {"CAPE15_Item_%d" % i: "cape-p15_%d_0" % i for i in range(1, 16)}
RAW |= {"SPSIR_Item_%d" % i: "rps_%d_0" % i for i in range(1, 26)}
RAW |= {"BHS_Item_%d" % i: "beck_%d_0" % i for i in range(1, 21)}
RAW |= {"ERQ_Item_%d" % i: "erq_%d_0" % i for i in range(1, 11)}
RAW |= {"CBTSQ_Item_%d" % i: "cbt_%d_0" % i for i in range(1, 17)}
# The source file names CAPE-P15 item 2 "cape-p15_1_2" and item 13 "cape-pe15_13_0";
# both are typos in the column header, not in the data. An earlier version read the
# first digit of "cape-p15_1_2" as the item number and labelled it item 1, which is the
# item about hints and double meanings. The column holds item 2, about people not being
# what they seem, so it is labelled accordingly here.
RAW |= {"CAPE15_Item_2": "cape-p15_1_2", "CAPE15_Item_13": "cape-pe15_13_0",
        "CBTSQ_Item_14": "cbt_14_0",
        "BIO_Patient_Prior_Treatment": "tto_previo",
        "BIO_Family_Prior_Treatment": "tto_familiar_previo",
        "BIO_Family_Attempt": "sui_familia", "BIO_Family_Death": "suicidio_familiar"}

# ----------------------------------------------------------------- S1 source data
SIQ_ITEMS = [
    "I thought it would be better if I were not alive",
    "I thought about killing myself",
    "I thought about how I would kill myself",
    "I thought about when I would kill myself",
    "I thought about people dying",
    "I thought about death",
    "I thought about what to write in a suicide note",
    "I thought about writing a will",
    "I thought about telling people I plan to kill myself",
    "I thought about how people would feel if I killed myself",
    "I wished I were dead",
    "I thought that killing myself would solve my problems",
    "I thought others would be happier if I were dead",
    "I wished I had never been born",
    "I thought no one cared whether I lived or died",
]
AGGREGATES = [
    ("phq9\\_total\\_0", "PHQ-8 total score (items 1--8)", "Aggregate of constituent items"),
    ("gad7\\_total\\_0", "GAD-7 total score", "Aggregate of constituent items"),
    ("cape-p15\\_total\\_0", "CAPE-P15 total score", "Aggregate of constituent items"),
    ("rps\\_total\\_0", "SPSI-R total score", "Aggregate of constituent items"),
    ("beck\\_total\\_0", "BHS total score", "Aggregate of constituent items"),
    ("cape-p15\\_pi\\_0", "CAPE-P15 paranoid ideation subscale", "Aggregate of constituent items"),
    ("cape-p15\\_be\\_0", "CAPE-P15 bizarre experiences subscale", "Aggregate of constituent items"),
    ("cape-p15\\_pa\\_0", "CAPE-P15 perceptual anomalies subscale", "Aggregate of constituent items"),
    ("cbt\\_ac\\_0", "CBT-SQ behavioural activation subscale", "Aggregate of constituent items"),
    ("cbt\\_rc\\_0", "CBT-SQ cognitive restructuring subscale", "Aggregate of constituent items"),
    ("erc\\_rc\\_0", "ERQ-CA cognitive reappraisal subscale", "Aggregate of constituent items"),
    ("er\\_es\\_0", "ERQ-CA expressive suppression subscale", "Aggregate of constituent items"),
]
ADMIN = [
    ("id", "Participant identifier", "Administrative; no clinical content"),
    ("fecha\\_0", "Assessment date", "Administrative; no clinical content"),
    ("curso", "Class group", "Administrative; no clinical content"),
    ("establecimiento", "School identifier",
     "Excluded from the predictor matrix; retained solely as the grouping variable for leave-one-school-out validation"),
    ("grupo", "Trial allocation arm",
     "Excluded to prevent the model from encoding trial design rather than clinical state"),
    ("gad7\\_8\\_0", "Eighth GAD-7 column",
     "Not part of the validated seven-item GAD-7 scoring; excluded"),
]


def esc(s):
    return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def _n(v, d=3):
    t = f"{v:.{d}f}"
    return f"$-{t[1:]}$" if t.startswith("-") else t


def _section(title, intro, spec, header, rows, note="", fit=False):
    """`fit` shrinks a wide table to the width of the page."""
    text = "\n".join([rf"\newpage\section*{{{title}}}", intro,
                      rf"\begin{{center}}\footnotesize\setlength{{\tabcolsep}}{{3pt}}\begin{{tabular}}{{@{{}}{spec}@{{}}}}\toprule",
                      header + r" \\ \midrule", *[r + r" \\" for r in rows],
                      r"\bottomrule\end{tabular}\end{center}", note])
    if fit:
        text = text.replace(r"\begin{tabular}", r"\resizebox{\linewidth}{!}{\begin{tabular}")
        text = text.replace(r"\end{tabular}", r"\end{tabular}}")
    return text


def _ci(row, value="Estimate", d=3):
    return f"{_n(row[value], d)} [{_n(row['CI95 low'], d)}, {_n(row['CI95 high'], d)}]"


def size_table():
    t = pd.read_csv("results/S4_size_cross_validation.csv")
    rows = []
    for _, r in t.iloc[[*range(1, len(t)), 0]].iterrows():
        delta = "---" if r["Items"] == "20" else (
            f"{_n(r['Minus 20 items'], 4)} [{_n(r['CI95 low'], 4)}, {_n(r['CI95 high'], 4)}]")
        rows.append(f"{r['Items']} & {r['AUC']:.3f} & {r['PR AUC']:.3f} & {delta} & "
                    f"{100*r['Folds with six dimensions']:.0f} & "
                    f"{100*r['Folds with both history items']:.0f}")
    return _section("Supplementary Table S4: Number of items, cross-validated within training",
                    r"Ten-fold cross-validation repeated 10 times within the training partition; items were "
                    r"ranked anew in every fold and the hold-out was not used. Difference in AUC with "
                    r"respect to 20 items, with 95\% confidence interval corrected for overlapping folds. This analysis "
                    r"preceded the decision to leave out the question on death by suicide in the family, which was still "
                    r"a candidate; it is one of the two history items.",
                    "lccccc", r"\textbf{Items} & \textbf{AUC} & \textbf{PR AUC} & \textbf{Difference [95\% CI]}"
                    r" & \textbf{Six dimensions (\% folds)} & \textbf{Both history items (\% folds)}", rows,
                    r"\noindent\footnotesize In a few folds the model retained fewer variables than the size "
                    r"requested (26 to 30 items: " + ", ".join(
                        str(v) for v in t.set_index("Items").loc[["26", "27", "28", "29", "30"],
                                                                 "Folds with fewer items"]) +
                    r" of 100 folds); all retained variables were then used. \normalsize")


def calibration_table():
    full = pd.read_csv("results/P1E7_calibration_advanced.csv")
    index = pd.read_csv("results/S6_final_form_calibration.csv").set_index("Metric")
    rows = []
    for name, old, new, d in [("Calibration intercept", "Intercept (calibration-in-the-large)", "Intercept", 3),
                              ("Calibration slope", "Calibration slope", "Slope", 3),
                              ("Integrated calibration index", "ICI", "ICI", 3),
                              ("Brier score", "Brier", "Brier", 4)]:
        cells = [_n(full.loc[i, old], d) for i in (0, 1)] + [_ci(index.loc[new], d=d)]
        rows.append(" & ".join([name, *cells]))
    return _section("Supplementary Table S5: Calibration metrics",
                    r"Hold-out calibration of the 108-variable model, before and after isotonic regression, "
                    r"and of the index after it. The intercept is estimated jointly with the slope; 0 and 1, "
                    r"respectively, denote perfect calibration. Brackets: 95\% bootstrap confidence interval.",
                    "lccc", r"& \textbf{108, uncalibrated} & \textbf{108, isotonic} & \textbf{Index, isotonic}", rows)


LEVELS = {"1": "High", "2": "Intermediate", "3": "Low"}


def full_model_tiers():
    t = pd.read_csv("results/P1E10_triage_thresholds.csv")
    rows = []
    for _, r in t.iterrows():
        last = "--- & ---" if pd.isna(r["Cumulative recall"]) else (
            f"{r['Cumulative recall']:.3f} & {r['Cumulative NNS']:.2f}")
        rows.append(f"{LEVELS[r['Tier'][5]] + r['Tier'][r['Tier'].index(' ('):]} & {r['n']} & {r['True cases']} & {r['Tier precision']:.3f} & {last}")
    return _section("Supplementary Table S6: Alert levels of the 108-variable model",
                    r"Same criteria and procedure as for the index; $N=462$, 88 with elevated ideation.",
                    "lccccc", r"\textbf{Level} & \textbf{$n$} & \textbf{Cases} & \textbf{Precision} & "
                    r"\textbf{Cumulative recall} & \textbf{NNS}", rows)


def scoring_methods():
    """How the model became a table of points; the examples are read from the results."""
    t = pd.read_csv("results/S6_scoring_table.csv").set_index("Column")
    cuts = pd.read_csv("results/S6_scoring_totals.csv").groupby("Level")["Points"].min()
    risk, adaptive = t.loc["phq9_6_0"], t.loc["rps_5_0"]
    ratio = lambda r: f"{_n(r['Coefficient']).strip('$')}/{r['SD']:.3f} = {_n(r['Log-odds per unit']).strip('$')}"
    return "\n".join([
        r"\newpage\section*{Supplementary Methods: From the model to the scoring table}",
        r"The table was built in the training partition, in four steps.",
        r"\begin{enumerate}",
        r"\item \textbf{Weight per unit of the answer.} The model uses standardised answers. The weight of item $j$, "
        r"$\beta_j$, was divided by the standard deviation of that item, $s_j$.",
        r"\item \textbf{Whole points.} The result was rounded, with one point equal to 0.1 log-odds: "
        r"\[p_j = \operatorname{round}\left(\frac{\beta_j/s_j}{0.1}\right).\]",
        r"\item \textbf{Answer that scores 0.} The answer associated with least ideation scores 0, and every unit away "
        r"from it adds $|p_j|$ points. Items worded in the adaptive direction are therefore scored in reverse. The "
        r"total is the sum of the 20 items.",
        r"\item \textbf{Cut-points.} A logistic regression of elevated ideation on the total gives the probability of "
        r"each total. The criteria were those of the exact model: 80\% of cases in the high level and 90\% of cases "
        r"identified. To avoid setting the cut-points in the adolescents used to build the table, the table and the "
        r"regression were built again in each of five training folds and applied to those left out. Each cut-point was "
        r"then converted to points as the lowest total whose probability reaches it in the final table: "
        rf"{cuts[2]} for the intermediate level and {cuts[1]} for the high level.",
        r"\end{enumerate}",
        rf"\textit{{Examples.}} Self-devaluation (PHQ-8, 6): ${ratio(risk)}$, which gives {abs(int(risk['Points per unit']))} "
        rf"points per unit; answers from 0 to 3 score between 0 and {3 * abs(int(risk['Points per unit']))}. Belief that problems "
        rf"can be solved (SPSI-R, 5): ${ratio(adaptive)}$; the highest answer, 4, scores 0 and each unit below it adds "
        rf"{abs(int(adaptive['Points per unit']))} points.",
        "",
        r"\textit{Correction.} The rule of step 4 replaced an earlier one, which pooled totals from tables with different "
        r"scales. It was corrected after the first cut-points had been examined, and the result was reported as obtained."])


def scoring_table():
    t = pd.read_csv("results/S6_scoring_table.csv")
    label = {raw: name for name, raw in RAW.items()}
    rows = []
    for i, r in t.iterrows():
        name, points = label[r["Column"]], int(r["Points per unit"])
        prefix = name.split("_")[0]
        source = "History" if prefix == "BIO" else f"{INSTRUMENT[prefix]}, {name.rsplit('_', 1)[1]}"
        top = round((r["Highest answer"] - r["Lowest answer"]) * abs(points))
        rows.append(f"{i + 1} & {source} & {esc(EN[name])} & {r['Lowest answer']:.0f}--{r['Highest answer']:.0f} & "
                    f"{_n(r['Mean'])} & {_n(r['SD'])} & {_n(r['Coefficient'])} & {r['Zero-point answer']:.0f} & "
                    f"{abs(points)} & 0--{top}")
    return _section("Supplementary Table S8: Weights of the index and preliminary scoring table",
                    r"\textbf{For research only. The scoring table is an approximation and must not be used to make "
                    r"decisions about an adolescent.} The 20 questions have not been administered on their own, and "
                    r"the table has not been tested in a new sample. \textit{Exact model:} standardise each answer with the mean and "
                    r"SD of the training partition, multiply by the weight and add the intercept, "
                    rf"{_n(t['Intercept'].iloc[0])}. The result, in log-odds, is then calibrated with isotonic regression (code in the "
                    r"public repository). \textit{Points:} count how many units the answer is from the answer that "
                    r"scores 0, multiply by the points per unit, and add up the 20 results. One point is about 0.1 log-odds.",
                    "rlp{5.6cm}ccccccc", r"& \textbf{Source, item} & \textbf{Content} & \textbf{Codes} & "
                    r"\textbf{Mean} & \textbf{SD} & \textbf{Weight} & \textbf{Scores 0} & \textbf{Per unit} & "
                    r"\textbf{Points}", rows,
                    r"\noindent\footnotesize Example: in item 3, answers go from 0 to 4 and 4 scores 0; an answer of 1 is three units "
                    r"away and scores $3\times3=9$ points. Previous treatment: 0 never, 1 past, 2 current. \normalsize", fit=True)


def totals_table():
    t = pd.read_csv("results/S6_scoring_totals.csv")
    logit = np.log(t["Probability"] / (1 - t["Probability"]))
    slope = logit.iloc[1] - logit.iloc[0]
    if not np.allclose(logit, logit.iloc[0] + slope * t["Points"]):
        raise ValueError("The totals do not follow a logistic curve.")
    first = t.groupby("Level")["Points"].min()
    shown = t[(t["Points"] % 10 == 0) | t["Points"].isin([first[1], first[1] - 1, first[2], first[2] - 1])
              | (t["Points"] == t["Points"].max())]
    rows = [f"{r['Points']:.0f} & {LEVELS[str(int(r['Level']))]} & "
            + ("$<0.001$" if r["Probability"] < .001 else "$>0.999$" if r["Probability"] > .999 else f"{r['Probability']:.3f}")
            for _, r in shown.iterrows()]
    tiers = pd.read_csv("results/S6_final_form_triage_tiers.csv")
    m = tiers[tiers["Scoring"] == "Points"].set_index("Metric")
    s = pd.read_csv("results/S7_performance.csv").set_index(["Alternative", "Metric"]).loc["Form (20 items), points"]
    return _section("Supplementary Table S9: Level and estimated probability of each total",
                    r"\textbf{Preliminary, for research only.} Selected totals; the high level starts at "
                    rf"{first[1]} points and the intermediate level at {first[2]}, out of {t['Points'].max()}. "
                    rf"Probability = $1/(1+\exp({-logit.iloc[0]:.3f}-{slope:.4f}\times\text{{points}}))$.",
                    "rlc", r"\textbf{Points} & \textbf{Level} & \textbf{Probability}", rows,
                    r"\noindent\footnotesize In the hold-out, the points identified "
                    rf"{_ci(m.loc['Tiers 1+2 recall'])} of cases and referred {_ci(m.loc['Tiers 1+2 share flagged'])}; "
                    rf"in the high level, {_ci(m.loc['Tier 1 precision'])} were cases. In schools left out, where the "
                    rf"table and its cut-points were built again each time, the AUC was {_ci(s.loc['AUC'])}, sensitivity "
                    rf"{_ci(s.loc['Sensitivity'])} and the proportion referred {_ci(s.loc['Share referred'])}. That result "
                    r"supports the procedure, not these two cut-points in particular. \normalsize")


def holdout_table():
    p = pd.read_csv("results/S6_comparison_performance.csv")
    rows = []
    for name, g in p.groupby("Alternative", sort=False):
        m = g.set_index("Metric")
        rows.append(" & ".join([_index(name), str(g["Questions"].iloc[0]),
                                *[_ci(m.loc[k]) for k in ("AUC", "PR AUC", "Sensitivity", "Specificity", "Share flagged")]]))
    return _section("Supplementary Table S10: The index and existing scales in the hold-out",
                    r"$N=462$, 88 with elevated ideation. Sensitivity, specificity and proportion referred at the "
                    r"cut-point at which each alternative reached a sensitivity of 0.90 in training.",
                    "p{2.6cm}cccccc", r"\textbf{Alternative} & \textbf{Items} & \textbf{AUC} & \textbf{PR AUC} & "
                    r"\textbf{Sensitivity} & \textbf{Specificity} & \textbf{Referred}", rows, fit=True)


def _index(name):
    return (name.replace("Short form (20 items)", "Index").replace("Form (20 items), points", "Index, points")
            .replace("Form (20 items)", "Index").replace("Form (15 items)", "15-item version"))


def differences_table():
    d = pd.read_csv("results/S6_comparison_differences.csv").replace("Share flagged", "Proportion referred")
    rows, last = [], None
    for _, r in d.iterrows():
        name = r["Short form minus"]
        rows.append(f"{name if name != last else ''} & {r['Role'] if name != last else ''} & {r['Metric']} & "
                    f"{_n(r['Difference'], 3)} & [{_n(r['CI95 low'], 3)}, {_n(r['CI95 high'], 3)}]")
        last = name
    return _section("Supplementary Table S11: Differences between the index and existing scales in the hold-out",
                    r"Index minus alternative, with paired bootstrap 95\% confidence "
                    r"intervals (2,000 resamples). Intervals are not adjusted for multiple comparisons.",
                    "lllcc", r"\textbf{Alternative} & \textbf{Contrast} & \textbf{Metric} & "
                    r"\textbf{Difference} & \textbf{95\% CI}", rows)


SCHOOL_METRICS = ["AUC", "PR AUC", "Calibration intercept", "Calibration slope", "Observed/expected", "Brier", "ICI",
                  "Sensitivity", "Specificity", "PPV", "NPV", "Share referred",
                  "Specificity at sensitivity 0.85", "Specificity at sensitivity 0.90", "Specificity at sensitivity 0.95",
                  "Sensitivity referring 20%", "Sensitivity referring 30%", "Sensitivity referring 40%",
                  "Net benefit at 0.10", "Net benefit at 0.15", "Net benefit at 0.20", "Net benefit at 0.30"]
SHORT = {"Form (20 items)": "Index", "Form (20 items), points": "Index, points", "Form (15 items)": "15 items",
         "PHQ-8 + GAD-7, items": "P+G, items", "PHQ-8 + GAD-7 + BHS, totals": "P+G+B, totals",
         "PHQ-8 + GAD-7, totals": "P+G, totals", "BHS, total": "BHS, total", "Seven scales, totals": "Seven, totals"}


def school_performance_table():
    p = pd.read_csv("results/S7_performance.csv").set_index(["Metric", "Alternative"])
    cell = lambda r: "n.d.$^{a}$" if r["status"] == "error" else _n(r["Estimate"])
    rows = [" & ".join([esc(m), *[cell(p.loc[(m, a)]) for a in SHORT]]) for m in SCHOOL_METRICS]
    return _section("Supplementary Table S12: Performance in schools left out of the development",
                    r"$N=1{,}539$ adolescents from 21 schools, 293 with elevated ideation. For each school, every alternative was "
                    r"developed again with the other 20. P = PHQ-8; G = GAD-7; B = BHS; ICI = integrated calibration index. "
                    r"Net benefit is given at four threshold probabilities.",
                    "l" + "c" * len(SHORT), " & ".join(["", *[rf"\textbf{{{v}}}" for v in SHORT.values()]]), rows,
                    r"\noindent\footnotesize $^{a}$ Not defined: many adolescents share a probability of 0 and not all of them "
                    r"are free of elevated ideation. \normalsize", fit=True)


def school_differences_table():
    d = pd.read_csv("results/S7_differences.csv").set_index(["Metric", "Form minus"])
    names = [a for a in SHORT if a not in ("Form (20 items)", "Form (20 items), points", "PHQ-8 + GAD-7, totals")]
    metrics = [m for m in SCHOOL_METRICS if m != "ICI"]
    rows = [" & ".join([esc(m), *[_ci(d.loc[(m, a)], "Difference") for a in names]]) for m in metrics]
    return _section("Supplementary Table S13: Differences in schools left out of the development",
                    r"Index minus alternative, with paired 95\% confidence intervals from 2,000 resamples of schools. "
                    r"The primary contrast was the specificity at a sensitivity of 0.90, against P+G items and P+G+B totals. "
                    r"Intervals are not adjusted for multiple comparisons.",
                    "l" + "c" * len(names), " & ".join(["", *[rf"\textbf{{{SHORT[a]}}}" for a in names]]), rows, fit=True)


def overlap_table():
    t = pd.read_csv("results/S7_overlap.csv")
    rows = [" & ".join([r["Compared with"], esc(r["Rule"]), r["Group"],
                        *[str(r[k]) for k in ("Both", "Only the form", "Only the other", "Neither")]])
            for _, r in t.iterrows()]
    return _section("Supplementary Table S14: Adolescents referred by the index and by existing scales",
                    r"Schools left out of the development. Exploratory analysis.", "lllcccc",
                    r"\textbf{Compared with} & \textbf{Rule} & \textbf{Group} & \textbf{Both} & "
                    r"\textbf{Only index} & \textbf{Only scales} & \textbf{Neither}", rows)


def dimensions_table():
    t = pd.read_csv("results/S7_dimensions.csv").set_index(["Metric", "Form minus"])
    share = "Sensitivity referring 30%"
    rows = [f"{name.replace('Without ', '')} & {_ci(t.loc[('AUC', name)], 'Difference', 4)} & "
            f"{_ci(t.loc[(share, name)], 'Difference')}" for name in t.loc["AUC"].index]
    return _section("Supplementary Table S15: Contribution of each dimension",
                    r"Index minus the index refitted without the items of a dimension, in schools left out of the "
                    r"development. A positive difference means that the dimension improved performance. Exploratory analysis, "
                    r"without adjustment for multiple comparisons.", "lcc",
                    r"\textbf{Dimension removed} & \textbf{AUC} & \textbf{Sensitivity, 30\% referred}", rows)


def age_table():
    t = pd.read_csv("results/S7_subgroups.csv").set_index(["Metric", "Group"])
    groups = ["Up to 15 years", "16 years or more", "16 years or more minus Up to 15 years"]
    names = ["AUC", "PR AUC", "Sensitivity", "Specificity", "PPV", "NPV", "Share referred",
             "Calibration intercept", "Calibration slope", "Observed/expected", "Brier"]
    rows = [" & ".join([m, *[_ci(t.loc[(m, g)]) for g in groups]]) for m in names]
    n = [f"{int(t.loc[('AUC', g), 'n'])} adolescents, {int(t.loc[('AUC', g), 'Cases'])} with elevated ideation"
         for g in groups[:2]]
    return _section("Supplementary Table S16: Performance of the index by age",
                    rf"Schools left out of the development. Up to 15 years: {n[0]}; 16 years or more: {n[1]}. Exploratory analysis.",
                    "lccc", r"\textbf{Metric} & \textbf{Up to 15 years} & \textbf{16 years or more} & \textbf{Difference}", rows)


def fold_items_table():
    t = pd.read_csv("results/S7_items.csv")
    label = {raw: name for name, raw in RAW.items()}
    s = pd.read_csv("results/S7_stability.csv").set_index("Items")
    never = [c for c in pd.read_csv("results/S6_final_form_items.csv")["Column"] if c not in set(t["Column"])]

    def shown(column):
        name = label[column]
        prefix = name.split("_")[0]
        return CONTEXT[name] if prefix == "BIO" else f"{INSTRUMENT[prefix]}, {name.rsplit('_', 1)[1]}"

    rows = []
    for _, r in t.iterrows():
        rows.append(f"{shown(r['Column'])} & {r['Schools left out']} & {'Yes' if r['In the final form'] else 'No'}")
    rows += [f"{shown(c)} & 0 & Yes" for c in never]
    half = -(-len(rows) // 2)
    rows += [" & & "] * (2 * half - len(rows))
    return _section("Supplementary Table S17: Items chosen when the development was repeated",
                    r"Number of the 21 repetitions, each without one school, in which each item was among the 20 chosen. Items "
                    r"of the final index that were never chosen are shown with 0; other items never chosen are omitted. On average "
                    rf"{s.loc[20, 'Mean items shared with the final form']:.1f} of the 20 items coincided with the final index, and the "
                    rf"six dimensions were present in {100*s.loc[20, 'Folds with six dimensions']:.0f}\% of the repetitions. With 15 items, "
                    rf"{s.loc[15, 'Mean items shared with the final form']:.1f} of 15 coincided and the six dimensions were present in "
                    rf"{100*s.loc[15, 'Folds with six dimensions']:.0f}\%.",
                    "lcc@{\\qquad}lcc", " & ".join([r"\textbf{Item} & \textbf{Times} & \textbf{In the index}"] * 2),
                    [f"{a} & {b}" for a, b in zip(rows[:half], rows[half:])])


def reliability_table():
    t = pd.read_csv("results/S8_scale_reliability.csv")
    cell = lambda r, m: f"{r[m]:.3f} [{r[f'{m} CI95 low']:.3f}, {r[f'{m} CI95 high']:.3f}]"
    rows = [f"{r['Scale']} & {r['Items']} & {cell(r, 'Alpha')} & {cell(r, 'Omega')}" for _, r in t.iterrows()]
    return _section("Supplementary Table S18: Reliability of the scales in this sample",
                    r"$N=1{,}539$. Cronbach's alpha and McDonald's omega from a one-factor model, with 95\% confidence intervals "
                    r"from 2,000 resamples of schools. The SPSI-R is not included because its scoring key is being confirmed.",
                    "lccc", r"\textbf{Scale} & \textbf{Items} & \textbf{Alpha [95\% CI]} & \textbf{Omega [95\% CI]}", rows)


def list_origin_table():
    t = pd.read_csv("results/S9_final_list_origin.csv")
    rows = [f"{r['Participants']} & {r['C']:.4f} & {r['Shared with the usual items']} & {r['Shared with the final list']}"
            for _, r in t.iterrows()]
    return _section("Supplementary Table S19: Items chosen according to the sample and the regularisation",
                    r"Number of the 20 items shared with the 20 variables chosen in more than half of the repetitions by school, and "
                    r"with the final index. The first row is the final index. In each sample, the second value of $C$ was chosen in "
                    r"folds by school. The repetitions by school use almost the whole sample, so some similarity with it is expected.",
                    "lccc", r"\textbf{Participants} & \textbf{$C$} & \textbf{Shared with the repetitions} & "
                    r"\textbf{Shared with the index}", rows)


CONTEXT = {"BIO_Patient_Prior_Treatment": "Previous treatment", "BIO_Family_Prior_Treatment": "Family treatment",
           "BIO_Family_Attempt": "Suicide attempt in the family"}


def unknown_answer_table():
    answers = pd.read_csv("results/S5_family_death_answers.csv").set_index("Answer")
    coding = pd.read_csv("results/S5_family_death_coding.csv")
    selection = pd.read_csv("results/S5_selection_with_indicators.csv")
    names = {"As published": "One code: no 0, yes 1, don't know 2",
             "Separate indicators": "One indicator each for yes and don't know",
             "Without the question": "Question left out (19 items)"}
    coef = lambda v: "---" if pd.isna(v) else _n(v, 3)
    rows = []
    for _, r in coding.iterrows():
        betas = " & ".join(coef(r[f"Coefficient, {k}"]) for k in ("single code", "yes", "don't know"))
        diff = "---" if r["Coding"] == "As published" else (
            f"{_n(r['Minus published'], 4)} [{_n(r['CI95 low'], 4)}, {_n(r['CI95 high'], 4)}]")
        rows.append(f"{names[r['Coding']]} & {r['AUC']:.4f} & {diff} & {betas}")
    share = "; ".join(f"{a.lower()}, {r['High risk']:.0f} of {r['n']:,.0f} ({100*r['Share']:.1f}\\%)"
                      for a, r in answers.iterrows())
    kept = int(selection.notna().all(axis=1).sum())
    return _section("Supplementary Table S7: Coding of the question on death by suicide in the family",
                    r"An earlier version of the index, which included this question, fitted under three codings of this question. Ten-fold cross-validation repeated "
                    r"10 times within the training partition; the hold-out was not used. The 20 items were chosen on "
                    r"the whole training partition, so the AUC values are optimistic and only their differences are "
                    r"of interest. Confidence intervals are corrected for overlapping folds.",
                    "p{4.4cm}ccccc", r"\textbf{Coding} & \textbf{AUC} & \textbf{Difference [95\% CI]} & "
                    r"\textbf{$\beta$, one code} & \textbf{$\beta$, yes} & \textbf{$\beta$, don't know}", rows,
                    rf"\noindent\footnotesize Adolescents with elevated ideation by answer, whole sample: {share}. When the three "
                    rf"questions on family history entered the 108-variable model as separate indicators, {kept} of the "
                    r"20 items of that version were selected again. \normalsize")


def build():
    orr = pd.read_csv("results/selected_features_with_odds_ratios.csv")
    orr["Variable"] = orr["Variable"].replace(RELABEL)
    stab = pd.read_csv("results/P1E4_selection_stability.csv").set_index("Variable")

    L = []
    A = L.append
    A(r"\documentclass[11pt,a4paper]{article}")
    A(r"\usepackage[margin=2.2cm]{geometry}")
    A(r"\usepackage{booktabs}\usepackage{longtable}\usepackage{array}\usepackage{amsmath}\usepackage{amsbsy}\usepackage{graphicx}")
    A(r"\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}")
    A(r"\renewcommand{\arraystretch}{1.12}")
    A(r"\title{Supplementary Material\\[4pt]\large A brief multidimensional screening index for elevated suicidal ideation"
      r" in adolescents: initial development and internal validation}")
    A(r"\author{}\date{}")   # masked review
    A(r"\begin{document}\maketitle")

    # ---------------------------------------------------------------- Tabla S1
    A(r"\section*{Supplementary Table S1: Variable exclusion protocol}")
    A(r"Every variable removed from the predictor matrix, with the rationale for its removal. "
      r"Block A enforces the strictly indirect design; Block B removes derived scores that would "
      r"reintroduce collinearity with their constituent items; Block C removes administrative "
      r"fields. The analytical matrix retained after this protocol contains \textbf{108 atomic "
      r"features} (99 psychometric items and 9 contextual indicators).")
    A(r"\begin{longtable}{@{}p{3.1cm}p{7.4cm}p{5.6cm}@{}}")
    A(r"\toprule \textbf{Variable} & \textbf{Content} & \textbf{Rationale for exclusion} \\ \midrule")
    A(r"\endfirsthead \toprule \textbf{Variable} & \textbf{Content} & \textbf{Rationale} \\ \midrule \endhead")
    A(r"\multicolumn{3}{@{}l}{\textbf{Block A. Direct markers of suicidal ideation}} \\[2pt]")
    for i, txt in enumerate(SIQ_ITEMS, 1):
        A(f"\\texttt{{siq\\_{i}\\_0}} & ``{esc(txt)}'' & Direct suicidality item; constitutes the outcome \\\\")
    A(r"\texttt{siq\_total\_0} & SIQ-JR total score & Defines the outcome ($\ge 31$); never a predictor \\")
    A(r"\texttt{(not collected)} & PHQ-9 Item 9 (thoughts of being better off dead or of self-harm) & "
      r"Never administered: the battery applied the eight-item PHQ-8, which omits this item by "
      r"design \\[3pt]")
    A(r"\multicolumn{3}{@{}l}{\textbf{Block B. Aggregate and subscale scores}} \\[2pt]")
    for v, c, r_ in AGGREGATES:
        A(f"\\texttt{{{v}}} & {c} & {r_}; retained at item level instead \\\\")
    A(r"\\[3pt]\multicolumn{3}{@{}l}{\textbf{Block C. Administrative and design variables}} \\[2pt]")
    for v, c, r_ in ADMIN:
        A(f"\\texttt{{{v}}} & {c} & {r_} \\\\")
    A(r"\bottomrule \end{longtable}")
    A(r"\noindent\footnotesize \textbf{Notes.} The administered CBT-SQ omits items 13 and 15 of the "
      r"original 16-item instrument; the remaining 14 items were renumbered to preserve "
      r"correspondence with the source instrument, so administered items 13 and 14 are reported "
      r"here as original items 14 and 16. The depression module applied was the PHQ-8; the "
      r"\texttt{phq9} column prefix in the source data reflects local naming convention rather "
      r"than administration of the ninth item. \normalsize")

    # ---------------------------------------------------------------- Tabla S2
    A(r"\newpage\section*{Supplementary Table S2: Complete inventory of active predictors}")
    A(r"All 35 predictors retained by the $L_1$ penalty, ranked by absolute standardized "
      r"coefficient. Odds ratios and 95\% confidence intervals derive from a 1{,}000-iteration "
      r"non-parametric bootstrap over the selected feature space. \textbf{Selection frequency} is "
      r"the proportion of 1{,}000 independent bootstrap refits of the complete pipeline in which "
      r"the feature received a non-zero coefficient; sign consistency was 100\% for every feature "
      r"with a frequency above 0.50. Features below the 0.50 threshold are reported for "
      r"completeness but should not be interpreted as reproducible findings.")
    A(r"\footnotesize\setlength{\tabcolsep}{3pt}\begin{longtable}{@{}p{4.2cm}p{3.9cm}rlcrl@{}}")
    hdr = (r"\toprule \textbf{Variable} & \textbf{Item content} & $\boldsymbol{\beta}$ & "
           r"\textbf{OR [95\% CI]} & $\boldsymbol{p<.05}$ & \textbf{Sel.\ freq.} & \textbf{Source} \\ \midrule")
    A(hdr + r" \endfirsthead " + hdr + r" \endhead")
    miss = []
    for _, r_ in orr.iterrows():
        v = r_["Variable"]
        raw = RAW.get(v)
        f = stab.loc[raw, "Selection frequency"] if raw in stab.index else None
        if f is None:
            miss.append(v)
        content = EN.get(v)
        if content is None:
            miss.append(v + " (sin traduccion)")
            content = str(r_["Description"])[:70]
        star = "" if (f is not None and f >= 0.50) else r"$^{\dagger}$"
        A(f"{{\\scriptsize\\texttt{{{esc(v)}}}}}{star} & {esc(content)} & {r_['Coefficient']:.3f} & "
          f"{r_['Odds_Ratio']:.2f} [{r_['OR_CI_95_low']:.2f}--{r_['OR_CI_95_high']:.2f}] & "
          f"{'Yes' if r_['Significativo_95']=='Sí' else 'No'} & "
          f"{f:.3f} & {INSTRUMENT[v.split('_')[0]]} \\\\")
    A(r"\bottomrule \end{longtable}")
    A(r"\noindent\footnotesize $^{\dagger}$ Selected in fewer than 50\% of bootstrap resamples. "
      r"\normalsize")

    # ------------------------------------------------- Tables and figures S3-S6
    A(r"\newpage\section*{Supplementary Table S3: Cross-validation on the training partition}")
    A(r"Five-fold stratified cross-validation, reported for completeness alongside the three "
      r"validation procedures in the main text. Values are mean $\pm$ SD across folds.")
    A(r"\begin{center}\small\begin{tabular}{@{}lccc@{}}\toprule")
    A(r"\textbf{Model} & \textbf{Recall} & \textbf{$F_2$-Score} & \textbf{PR AUC} \\ \midrule")
    for _, r_ in pd.read_csv("results/M1_cross_validation.csv").iterrows():
        name = r_["Model"]
        if name == "Logistic Regression":
            name = r"\textbf{Logistic Regression ($L_1$)}"
        A(f"{name} & " + " & ".join(f"${r_[f'{m} Mean']:.3f} \\pm {r_[f'{m} Std']:.3f}$"
                                    for m in ("Recall", "F2", "PR AUC")) + r" \\")
    A(r"\bottomrule\end{tabular}\end{center}")

    A(r"\newpage\section*{Supplementary Figure S1: Robustness to label noise}")
    A(r"\begin{center}\includegraphics[width=\linewidth]{resources/label_noise_robustness.pdf}\end{center}")
    A(r"Positive training labels were flipped to negative at increasing rates under two mechanisms, "
      r"with 100 replicates per level; evaluation was always against the uncorrupted hold-out. The "
      r"shaded band marks the 39\% inconsistency rate reported for retrospective self-report. "
      r"Discrimination (left) is invariant; the operating point (right) degrades by less than four percent.")

    A(r"\section*{Supplementary Figure S2: Reliability diagrams}")
    A(r"\begin{center}\includegraphics[width=\linewidth]{resources/calibration_comparison_all_models.pdf}\end{center}")
    A(r"Uncalibrated (top row) versus isotonic-calibrated (bottom row) risk distributions across the "
      r"three primary supervised classifiers. The dashed diagonal denotes perfect calibration. "
      r"The panels labelled SVM (RBF) show the support vector machine with sigmoid kernel used in the "
      r"main text; the label in the image names another kernel. Numerical calibration metrics are reported in the main text.")


    A(size_table())
    A(calibration_table())
    A(full_model_tiers())
    for table in (unknown_answer_table, scoring_methods, scoring_table, totals_table, holdout_table, differences_table,
                  school_performance_table, school_differences_table, overlap_table, dimensions_table,
                  age_table, fold_items_table, reliability_table, list_origin_table):
        A(table())

    A(r"\section*{Supplementary Figure S3: Leave-one-school-out validation of the 108-variable model}")
    A(r"\begin{center}\includegraphics[width=0.85\linewidth]{resources/loso_validation_by_school.pdf}\end{center}")
    A(r"Cross-validation across 21 schools within the training partition. Each point is the AUC obtained on a "
      r"school entirely excluded from training; point size is proportional to the number of "
      r"participants in that school. The size-weighted mean (0.910) closely matches the "
      r"individual-level hold-out estimate (0.915).")

    A(r"\newpage\section*{Supplementary Figure S4: Clinical decision curve analysis}")
    A(r"\begin{center}\includegraphics[width=0.9\linewidth]{resources/decision_curve_analysis.pdf}\end{center}")
    A(r"Net benefit of the 108-variable model on the hold-out set. The calibrated item-level model dominates both default "
      r"strategies across the full range of clinically plausible thresholds. Screening on distal "
      r"risk factors alone provides essentially no net benefit relative to treating all.")

    A(r"\end{document}")

    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return miss, len(orr)


if __name__ == "__main__":
    r = Run("SUPPL", "Generation of the supplementary tables",
            "src/make_supplementary.py", 42,
            ["results/selected_features_with_odds_ratios.csv",
             "results/P1E4_selection_stability.csv", "results/P1E7_calibration_advanced.csv",
             "results/P1E10_triage_thresholds.csv", "results/S6_final_form_calibration.csv",
             "results/S6_scoring_table.csv", "results/S6_scoring_totals.csv", "results/S6_final_form_triage_tiers.csv",
             "results/S6_comparison_performance.csv", "results/S6_comparison_differences.csv",
             *[f"results/S7_{n}.csv" for n in ("performance", "differences", "overlap", "dimensions",
                                               "subgroups", "items", "stability")],
             "results/S4_size_cross_validation.csv",
             "results/M1_cross_validation.csv", "results/S5_family_death_answers.csv",
             "results/S5_family_death_coding.csv", "results/S5_selection_with_indicators.csv",
             "src/questionnaire.py"],
            "S1 documents the exclusion protocol; S2 the complete inventory of 35 predictors "
            "with bootstrap selection frequency added.")
    miss, n = build()
    print(f"Wrote {OUT} with {n} predictors in S2.")
    print("Variables without a join or rendering:", miss or "none ✓")
    r.finding("n_predictores_S2", n)
    r.finding("variables_sin_cruce", miss or "none")
    r.output(OUT, "Supplementary tables")
    r.close()
